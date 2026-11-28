# Seven-channel multistream on ROCm

```sh
inkling multistream --model PATH.gguf --base --ticks events.jsonl --max-ticks 128
inkling multistream --model PATH.gguf --adapter PATH.imsa
```

Each JSON line advances one tick. The three input slots are user, peer and tool result. Supply a token ID, text, or `null`. Text queues on its channel and drains one token per tick; add framing and end-of-message tokens explicitly when the adapter expects them. `{"inputs":[null,null,null]}` advances the model with no external input. `"interrupt":true` discards pending input queues before accepting the new tick; it does not erase model state or rewrite produced output. A terminal without `--ticks` accepts text, JSON lines and `/idle`, `/interrupt`, `/reset`, `/config`, `/quit`.

```jsonl
{"inputs":["hello",null,null]}
{"inputs":[null,"peer text",null]}
{"inputs":[null,null,null],"interrupt":true}
```

Standard output is JSONL: actual input IDs, active rows and their convolution positions and shared key indices, plus sampled IDs and decoded deltas for `thinking`, `user_msg_output`, `agent_msg_output`, and `tool_calls`. The last is an inert record. There is no server, peer automation or tool execution.

This uses one recurrent traversal per tick, native Fast quantised projections and experts, and LoopCD Hidden. All four output channels advance even on silence; silent or missing input does not advance that channel. The shared FP16 KV contains only non-silent rows. At each visit a row sees the prior eligible keys and its own fresh FP32 K/V, not a sibling's new value. A concurrent tool result first becomes visible to other channels on the next tick. Sliding attention uses distance in ticks, not the number of intervening tokens. `--max-kv` limits the total non-silent keys; there is no spill in this mode.

`--base` uses no learned deltas. All four outputs start with silence feedback and share the same untrained base embedding/head policy; identical or incoherent outputs are possible. A structurally valid IMSA0001 sidecar enables channel embeddings, per-pass LoRA, structural weights, special-token deltas and optional output heads. No compatible trained sidecar ships here. Match the sidecar to the base GGUF and its tokenizer. Native framing warms the adapter preamble and resets by replaying it. Native Fast and Hidden use different rounding/reduction from upstream Metal: this is a port of the tick and adapter semantics, not a bitwise Metal guarantee.
