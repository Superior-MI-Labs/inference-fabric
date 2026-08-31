# Benchmarks

Inference Fabric benchmarks are designed to separate safe whole-computation reuse from backend-native prefix caching and from unsafe semantic guessing.

## Public headline: Turn 17 mixed workload

Backend prompt caching was isolated for this run so that call elimination could be attributed to Fabric.

| Metric | Direct | Fabric | Result |
|---|---:|---:|---:|
| Backend calls | 100 | 76 | 24 avoided |
| Backend-observed work | 198,317.2 ms | 165,253.0 ms | 16.7% saved |
| Summed request time | 761,366.7 ms | 660,106.0 ms | 13.3% saved |
| Decode tokens | 5,338 | 4,068 | 23.8% avoided |
| Correctness gate | PASS | PASS | no failures |

The workload contained exactly **24 deliberately safe reuse opportunities**, and Fabric avoided exactly **24 backend executions**.

![Mixed calls](docs/figures/01_mixed_backend_calls_by_category.png)

### Traffic categories

| Category | Requests | Direct calls | Fabric calls | Notes |
|---|---:|---:|---:|---|
| Novel | 35 | 35 | 35 | no direct reuse |
| Exact repeat | 20 | 20 | 8 | 12 exact hits |
| Paraphrase | 15 | 15 | 15 | 6 near candidates, 0 direct bypass |
| Conversation | 10 | 10 | 10 | context-sensitive traffic left to model |
| Continuity | 5 | 5 | 5 | scoped external context exercised |
| Duplicate burst | 15 | 15 | 3 | 12 in-flight requests coalesced |

### Exact-repeat latency

- direct median: **8,713.2 ms**
- Fabric category median: **7.69 ms**
- exact cache-hit median: **6.96 ms**
- relative category median speedup: **~1,133x**
- cross-arm parity: **100%**

![Exact speedup](docs/figures/02_exact_repeat_speedup.png)

### Duplicate burst

- logical requests: 15
- unique computations: 3
- direct executions: 15
- Fabric executions: 3
- coalesced followers: 12
- backend-observed work saved: **79.9%**
- direct median request time: 5,142.4 ms
- Fabric median request time: 1,892.5 ms

![Burst](docs/figures/04_duplicate_burst_collapse.png)

## Duplicate-heavy exact-reuse stress test

This is intentionally a high-reuse workload and should not be represented as normal traffic.

- 400 requests per arm
- 8 unique requests
- direct backend calls: 400
- Fabric backend calls: 8
- calls avoided: 392
- backend-observed work saved: **98.1%**
- direct median: 5,298.8 ms
- Fabric median: 6.3 ms
- parity: 100%

![Stress](docs/figures/05_exact_reuse_stress.png)

## Concurrent stampede stress test

- 32 requests per arm
- 1 unique request
- direct backend calls: 32
- Fabric backend calls: 1
- calls avoided: 31
- coalesced requests: 15
- backend-observed work saved: **97.2%**
- parity: 100%

## Negative and neutral findings

### Novel traffic

The isolated mixed run measured novel traffic slower in the Fabric arm. Median total was 8,488.1 ms Fabric versus 7,037.6 ms direct, and backend-observed work was also higher. Fabric's measured lookup/context prework was only a few milliseconds, so the present non-interleaved benchmark cannot attribute the full difference to Fabric. Run ordering, server state, queue state, thermal behavior, or backend variance remain plausible.

**Required follow-up:** randomized/interleaved A/B cold-request testing.

### Continuity

Continuity passed its expectations and scope checks but increased prompt work from 287 prompt tokens direct to 973 through Fabric in the five-request category. This test validates continuity behavior, not a net quality benefit.

**Required follow-up:** quality-vs-context-cost evaluation and tighter context budgets.

### Paraphrase retrieval

Six of fifteen paraphrase requests produced near candidates, but no paraphrase directly bypassed the model. This preserves correctness at the cost of leaving semantic reuse unrealized.

**Required follow-up:** optional embeddings or stronger retrieval evaluated against false-reuse risk.

## Raw reports

- [Turn 17 mixed isolated](benchmarks/turn17-mixed-isolated/report.json)
- [Exact stress](benchmarks/exact-stress/report.json)
- [Concurrent stampede](benchmarks/concurrent-stampede/report.json)

## Interpretation rule

A wrong reuse is worse than a miss. Benchmarks should therefore report correctness and workload composition alongside speed or call reduction. A high hit rate on a duplicate-heavy test must never be presented as an expected hit rate for arbitrary production traffic.
