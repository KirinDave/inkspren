# Example policies

This directory contains two example policies you can use to test `inkspren policy`:

- `shopkeeper.json` reserves two lanterns, keeps that reservation intact across an interruption, and handles both approved and rejected receipts.
- `lift.json` accepts floor destination requests while giving emergency stops top priority. Here, `target` tracks the last requested floor rather than a sensor reading of where the elevator car currently is.

From the repository root, run either policy on the CPU reference interpreter or on the native Linux GPU backend:

```sh
inkspren policy --policy examples/policies/lift.json --reference \
  < examples/policies/lift.input.jsonl

inkspren policy --policy examples/policies/lift.json -m "$MODEL" \
  < examples/policies/lift.input.jsonl
```

Feed each policy its matching `.input.jsonl` file. Every input line must provide the complete current `state`, a typed `observation`, and a `prompt`. Each output line returns an `action` and the next `state`; your caller is responsible for saving that state and carrying out the action, because `inkspren policy` is stateless between lines and performs no side effects itself. To check your output against the `.expected.jsonl` files, compare by parsed JSON value rather than object key order. (The `.expected.jsonl` files are for verification only, not runtime inputs.)

A few notes on how policy evaluation works:

- Rules are evaluated top to bottom, and the first matching `when` map wins. The final rule uses an empty `when` map as a catch-all default.
- An output value can be a literal or a reference like `{"copy":"obs.destination"}`, which copies from the rule's inputs (never from its own outputs).
- Any state field omitted from a rule's output keeps its previous value.
- In `--reference` mode, prompt text isn't used for rule matching. In native GPU mode, the model head must produce a valid categorical result—a failure returns an error instead of silently falling back to the reference interpreter.
