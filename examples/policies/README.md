# Example policies

- `shopkeeper.json` reserves two lanterns, preserves the reservation through an interruption, and handles approved and rejected receipts.
- `lift.json` takes a destination request, but an emergency stop takes priority. `target` is the last requested floor, not a sensor reading of the car’s position.

From the repository root, run the CPU reference or the native Linux GPU backend:

```sh
inkspren policy --policy examples/policies/lift.json --reference \
  < examples/policies/lift.input.jsonl

inkspren policy --policy examples/policies/lift.json -m "$MODEL" \
  < examples/policies/lift.input.jsonl
```

Use the matching `.input.jsonl` for either policy. Each line supplies the complete current `state`, a typed `observation`, and a `prompt`. Each response contains `action` and next `state`; the caller persists that state and applies any action. The command does not carry state between input lines or perform effects. Compare these examples to `.expected.jsonl` by JSON value, not object key order. The expected files are not runtime inputs.

Rules use the first matching `when` map. The final rule has an empty `when` as the default. An output can be a literal or `{"copy":"obs.destination"}`; copied values come from the input to the rule, not its outputs. Omitted state fields retain their values. In the reference mode, prompt text does not participate in rule matching. Native mode requires a valid categorical result from the model head; failure is an error, not an automatic reference fallback.
