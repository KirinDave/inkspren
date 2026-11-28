"""Device-resident routing for training against frozen packed expert banks."""

from dataclasses import dataclass

import torch

TILE = 16


@dataclass(frozen=True)
class GroupedRoutes:
    assignment: torch.Tensor
    inverse: torch.Tensor
    experts: torch.Tensor
    bounds: torch.Tensor
    tiles: torch.Tensor
    rows: int
    slots: int
    expert_count: int

    @classmethod
    def build(cls, ids, expert_count):
        """Group discrete top-k IDs; all buffer shapes depend only on input geometry.

        Each tile is `[expert, first, count]` over grouped jobs. Unused descriptors
        are empty; the dispatcher never needs to read back the occupied count.
        IDs are already in bounds by construction of the router selection.
        """
        rows, slots = ids.shape
        count = ids.numel()
        experts, assignment = ids.detach().reshape(-1).sort(stable=True)
        inverse = torch.empty_like(assignment).scatter_(
            0, assignment, torch.arange(count, device=ids.device)
        )
        bounds = torch.searchsorted(
            experts, torch.arange(expert_count + 1, device=ids.device)
        )
        tile_ends = ((bounds.diff() + TILE - 1) // TILE).cumsum(0)
        capacity = (count + (TILE - 1) * min(count, expert_count)) // TILE
        tile_id = torch.arange(capacity, device=ids.device)
        expert = torch.searchsorted(tile_ends, tile_id, right=True)
        # Sentinel maps to an empty range at the end of the grouped input.
        start_tile = torch.cat((tile_ends.new_zeros(1), tile_ends))[expert]
        first = bounds[expert] + (tile_id - start_tile) * TILE
        end = bounds[(expert + 1).clamp(max=expert_count)]
        first = first.minimum(end)
        tiles = torch.stack((expert, first, (end - first).clamp(max=TILE)), dim=1)
        return cls(
            assignment,
            inverse,
            experts,
            bounds,
            tiles.to(torch.int32),
            rows,
            slots,
            expert_count,
        )

    def groups(self, x):
        return _GroupRows.apply(x, self)

    def restore(self, grouped):
        return grouped.index_select(0, self.inverse).reshape(
            self.rows, self.slots, grouped.shape[-1]
        )


def ordered_sum(slots):
    result = slots[:, 0]
    for i in range(1, slots.shape[1]):
        result = result + slots[:, i]
    return result


class _GroupRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, routes):
        ctx.routes = routes
        return x.index_select(0, routes.assignment // routes.slots)

    @staticmethod
    def backward(ctx, grouped):
        return ordered_sum(ctx.routes.restore(grouped)), None


class _FrozenExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, store, name, routes):
        ctx.store, ctx.name, ctx.routes = store, name, routes
        return store.project_expert_tiles(x, name, routes, adjoint=False)

    @staticmethod
    def backward(ctx, grad):
        return (
            ctx.store.project_expert_tiles(grad, ctx.name, ctx.routes, adjoint=True),
            None,
            None,
            None,
        )


def _select_scales(scales, experts):
    selected = scales.index_select(0, experts)
    return selected.unsqueeze(-1) if selected.ndim == 1 else selected


def routed_projections(
    store,
    prefix,
    x,
    ids,
    coeff,
    expert_count,
    gu_scale,
    down_scale,
    activate,
    observe_mixture=None,
):
    routes = GroupedRoutes.build(ids, expert_count)
    gu = _FrozenExperts.apply(
        routes.groups(x), store, f"{prefix}_gate_up_exps.weight", routes
    )
    if gu_scale is not None:
        gu = gu * _select_scales(gu_scale, routes.experts)
    v = _FrozenExperts.apply(activate(gu), store, f"{prefix}_down_exps.weight", routes)
    if down_scale is not None:
        v = v * _select_scales(down_scale, routes.experts)
    restored = routes.restore(v)
    if observe_mixture is not None:
        observe_mixture(ids, coeff, restored.detach())
    return ordered_sum(restored * coeff[..., None])
