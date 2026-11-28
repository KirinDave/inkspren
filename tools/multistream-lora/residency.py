"""Placement policy shared by packed weights, saved activations and optional head state."""

from contextlib import nullcontext

import torch


class _Lease:
    def __init__(self, owner, size):
        self.owner, self.size = owner, size

    def close(self):
        self.owner.head_bytes -= self.size
        self.size = 0

    def __del__(self):
        self.close()


class _Saved:
    def __init__(self, owner, tensor, size):
        self.owner = owner
        self.home = tensor.device
        # Synchronous pageable transfer: don't pin the whole training graph or
        # reuse a host slab before its copies and consumers finish.
        self.value = tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)
        self.size = size
        owner.saved_bytes += size
        owner.saved_d2h += size
        owner.saved_peak = max(owner.saved_peak, owner.saved_bytes)

    def __del__(self):
        self.owner.saved_bytes -= getattr(self, "size", 0)


class Residency:
    """An advisory target on the live Torch allocator, not an allocation quota.

    The Store registers one packed eviction owner. Everything except optional
    cached weights/head state is attempted even above target. One retry can only
    replay a gradient attempt, never the optimizer or a persistent write.
    """

    def __init__(self, device, device_budget_bytes, *, saved_host_bytes=0):
        self.device = torch.device(device)
        self.budget = device_budget_bytes
        self.host_cap = saved_host_bytes
        self._packed_bytes = self._trim = None
        self._recycle = None
        self.degraded = False
        self.head_bytes = self.head_peak = self.head_misses = 0
        self.saved_bytes = self.saved_peak = self.saved_d2h = self.saved_h2d = 0
        self.saved_full_bytes = self.retry_count = self.required_peak = 0

    def bind_store(self, trim, recycle, packed_bytes):
        assert self._trim is None
        self._trim, self._recycle, self._packed_bytes = trim, recycle, packed_bytes

    def unbind_store(self):
        self._trim = self._recycle = self._packed_bytes = None

    def _live(self):
        return torch.cuda.memory_allocated(self.device)

    def _trim_to_fit(self, extra, *, optional=False):
        live = self._live()
        over = live + extra - self.budget
        if optional and over > (self._packed_bytes() if self._packed_bytes else 0):
            return False
        if over > 0 and self._trim is not None:
            self._trim(over)
            live = self._live()
        return live + extra <= self.budget

    def keep_packed(self, size, *, allow_trim=True):
        if self.degraded:
            return False
        if not allow_trim:
            return self._live() + size <= self.budget
        return self._trim_to_fit(size, optional=True)

    def prepare_required(self, size):
        if size:
            self.required_peak = max(self.required_peak, size)
            self._trim_to_fit(size)

    def try_retain(self, size):
        """Claim a head payload; caller immediately allocates on this device.

        A lease records category occupancy, not a second charge: the already
        materialized claims are included in ``memory_allocated``.
        """
        if self.degraded or not self._trim_to_fit(size, optional=True):
            self.head_misses += 1
            return None
        self.head_bytes += size
        self.head_peak = max(self.head_peak, self.head_bytes)
        return _Lease(self, size)

    def _pack(self, tensor):
        value = tensor.detach()
        if tensor.device != self.device or not tensor.numel():
            return value
        if not self.degraded and self._live() < self.budget:
            return value
        size = tensor.numel() * tensor.element_size()
        if size > self.host_cap - self.saved_bytes:
            self.saved_full_bytes += size
            return value
        return _Saved(self, value, size)

    def _unpack(self, saved):
        if not isinstance(saved, _Saved):
            return saved
        self.prepare_required(saved.size)
        value = saved.value.to(saved.home)
        self.saved_h2d += saved.size
        return value

    def _reaction(self):
        # No OOM exception traceback or graph is retained into this callback.
        torch.cuda.synchronize(self.device)
        self.degraded = True
        self.retry_count += 1
        if self._recycle is not None:
            self._recycle()
        torch.cuda.empty_cache()

    def run_attempt(self, optimizer, compute_grad):
        """Forward/backward only; ``compute_grad`` must not mutate persistent state.

        Report successful work outside this call. Return only detached results,
        avoid retain_graph, and call optimizer.step separately on success.
        """
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state(self.device)
        for attempt in range(2):
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
                if self.host_cap
                else nullcontext()
            )
            try:
                with context:
                    return compute_grad()
            except torch.OutOfMemoryError:
                if attempt or self.degraded:
                    optimizer.zero_grad(set_to_none=True)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(gpu_rng, self.device)
                    raise
            optimizer.zero_grad(set_to_none=True)
            self._reaction()
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng, self.device)

    def counters(self):
        return {
            "device_budget_bytes": self.budget,
            "resident_head_bytes": self.head_bytes,
            "resident_head_peak_bytes": self.head_peak,
            "head_policy_misses": self.head_misses,
            "saved_host_bytes": self.saved_bytes,
            "saved_host_peak_bytes": self.saved_peak,
            "saved_d2h_bytes": self.saved_d2h,
            "saved_h2d_bytes": self.saved_h2d,
            "saved_host_full_bytes": self.saved_full_bytes,
            "required_request_peak_bytes": self.required_peak,
            "resource_retries": self.retry_count,
        }
