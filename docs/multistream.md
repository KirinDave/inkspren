# Native multistream

```sh
inkspren multistream --model PATH.gguf --base --ticks events.jsonl --max-ticks 128
inkspren multistream --model PATH.gguf --adapter PATH.imsa
```

Each JSON line advances one tick. The default input slots are user, peer and tool result. Supply a token ID, text, or `null`. Text queues on its channel and drains one token per tick; add framing and end-of-message tokens explicitly when the adapter expects them. `{"inputs":[null,null,null]}` advances the model with no external input. `"interrupt":true` discards pending input queues before accepting the new tick; it does not erase model state or rewrite produced output. A terminal without `--ticks` accepts text, JSON lines and `/idle`, `/interrupt`, `/reset`, `/config`, `/quit`.

```jsonl
{"inputs":["hello",null,null]}
{"inputs":[null,"peer text",null]}
{"inputs":[null,null,null],"interrupt":true}
```

Standard output is JSONL: actual input IDs, active rows and their convolution positions and shared key indices, plus sampled IDs and decoded deltas for `thinking`, `user_output`, `agent_msg_output`, and `tool_calls`. The last is an inert record. There is no server, peer automation or tool execution.

This uses one recurrent traversal per tick, native Fast quantised projections and experts, and LoopCD Hidden. All output channels advance even on silence; silent or missing input does not advance that channel. The shared FP16 KV contains only non-silent rows. At each visit a row sees the prior eligible keys and its own fresh FP32 K/V, not a sibling's new value. A concurrent tool result first becomes visible to other channels on the next tick. Sliding attention uses distance in ticks, not the number of intervening tokens. `--max-kv` limits the total non-silent keys; there is no spill in this mode.

`--base` uses no learned deltas. All outputs start with silence feedback and share the same untrained base embedding/head policy; identical or incoherent outputs are possible. A structurally valid IMSA0001 sidecar enables channel embeddings, per-pass LoRA, structural weights, special-token deltas and optional output heads. No compatible trained sidecar ships here. Match the sidecar to the base GGUF and its tokenizer. Native framing warms the adapter preamble and resets by replaying it. Native Fast and Hidden use different rounding/reduction from upstream Metal: this is a port of the tick and adapter semantics, not a bitwise Metal guarantee.

## Channel layout

Existing IMSA0001 archives without `channels` use the original three inputs and four outputs. New layouts declare `channels` as an ordered array of objects with `name` and `direction` (`input` or `output`) in the IMSA header. To try a different layout without weights, use `--base --layout PATH` with the same array as a standalone JSON file:

```json
[
  {"name":"listen","direction":"input"},
  {"name":"think","direction":"output"},
  {"name":"speak","direction":"output"},
  {"name":"relay","direction":"output"}
]
```

Use at least one input and one output, with at most 32 channels. Names are distinct, 1–32 ASCII characters, beginning with a letter and otherwise using letters, digits, `_` or `-`. Names label channels; they do not train or reroute the model. Tick inputs and outputs are separate arrays, each ordered as in the schema. An active row's `channel` is its index in the full schema. `/config` reports the schema; interactive bare text and a native adapter preamble use the first declared input.

Both channel embedding tensors have the full channel axis. The gated output head uses only the output axis, in declared output order. An interleaved schema therefore uses different indices for the output embedding and the output head. Shapes are checked against the declared layout and the model when binding. LoRA passes are independent of the channel axes.

`--scheduling adaptive` (default) chooses projection paths for throughput. Expert buckets can change per-row rounding as sibling routes change. `--scheduling strict` keeps projection arithmetic independent of active siblings, at a possible throughput cost. Both policies retain channel-local convolution and prior-tick-only shared attention. `/config` reports the effective policy.
