# Inference Fabric coding contract

Start with relevant source/tests and README setup. Read applicable docs/COMPATIBILITY.md sections for boundary changes; BENCHMARKS.md and REPRODUCIBILITY.md for benchmark/reproduction or performance claims. Own safe scoped reuse/coalescing and continuity, not backend-native execution/KV caches. Preserve model/backend identity and private scope isolation. Keep conservative fallback; similarity alone is not evidence of response equivalence. Preserve experimental flags and distinguish observed metrics from hypotheses.

Use the existing tests and reproduction procedure; compare like workloads, backend cache modes and correctness controls. Record exact runs and negative outcomes; do not advertise benchmark gains as universal. Use synthetic/private-scope fixtures and no real user data.

## Shared agent-assisted development

Follow the [Superior MI agent-assisted engineering standard](https://github.com/Superior-MI-Labs/.github/blob/main/docs/architecture/AGENT-CODING.md) for coding tasks, within this repository's existing owner, scope and release gates.

- Start from live branch/revision, applicable instructions and relevant source/tests; check ongoing PRs. Clarify the outcome and acceptance evidence; isolate independent changes and keep one owner per responsibility.
- Reproduce or characterize behavior first when feasible; make a focused patch, then run the existing applicable checks. For UI changes, inspect actual local/fixture behavior. Never weaken tests or invent verification.
- Review the exact diff; report revision, checks and actual outcomes, limitations and remaining gates. No new privileges, paid usage, external effects or release authority are granted by these instructions.
