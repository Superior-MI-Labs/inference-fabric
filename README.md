# Superior MI Labs - Inference Fabric

**Inference Fabric** is a model-agnostic inference reuse and continuity layer that sits in front of an existing language-model server. It avoids whole redundant model executions when reuse is demonstrably safe, collapses identical work already in flight, preserves scoped project continuity, and leaves backend-native KV/prefix caching to the inference engine.

> Research preview by **Emerson Francis Dowell**, founder of Superior MI.

![Turn 17 mixed results](docs/figures/00_hero_mixed_results.png)

![Architecture](docs/figures/08_architecture_overview.png)

## Headline result

In the Turn 17 isolated mixed-workload benchmark against **Qwen3.6-35B-A3B-TQ3_4S**, Fabric captured **24 of 24 deliberately safe reuse opportunities**, reduced backend model executions from **100 to 76**, reduced backend-observed work by **16.7%**, and passed the correctness gate.

![Mixed savings](docs/figures/03_mixed_workload_savings.png)

This was not a duplicate-only benchmark. The 100-request workload contained:

- 35 novel requests
- 20 exact-repeat requests
- 15 paraphrases
- 10 multi-turn conversation requests
- 5 continuity/privacy probes
- 15 duplicate-burst requests

See [BENCHMARKS.md](BENCHMARKS.md) for methodology, caveats, raw results, and the duplicate-heavy stress tests.

## Exact reuse

Within the mixed workload, exact-repeat traffic measured **8,713.2 ms median direct vs 7.69 ms through Fabric**, approximately **1,133x lower median latency** for the category. The median exact cache hit itself was 6.96 ms. Cross-arm parity remained 100%.

![Exact speedup](docs/figures/02_exact_repeat_speedup.png)

## Concurrent duplicate collapse

A 15-request burst representing three unique computations required 15 direct backend executions but only three through Fabric. Twelve duplicate requests coalesced behind in-flight work and backend-observed work fell by 79.9%.

![Burst collapse](docs/figures/04_duplicate_burst_collapse.png)

## Conservative by default

Fabric does **not** treat a related sentence as permission to return an old answer.

- deterministic exact reuse: ON
- concurrent single-flight: ON
- near/typo candidate discovery: ON
- direct semantic/paraphrase bypass: OFF
- answer-basis prompt injection: OFF by default, experimental
- backend-native prompt/KV cache: backend-owned
- private user/project scopes: isolated

In the mixed benchmark, paraphrase retrieval found related candidates but bypassed the model **zero times**. Novel and conversational traffic also produced zero direct-response reuse.

![Correctness](docs/figures/07_correctness_and_safe_reuse.png)

## Why another layer if llama.cpp, vLLM, and SGLang already cache prefixes?

Prefix/KV caching and Inference Fabric solve different layers of repeated work.

A backend prefix cache can avoid recomputing a shared prompt prefix, but the model still performs the remaining prefill and generation. Fabric can avoid the **entire model invocation** when a completed computation is safely reusable, or collapse multiple identical simultaneous misses into one actual inference.

The intended stack is complementary:

```text
Application
    |
Inference Fabric
    |  whole-response reuse, single-flight, continuity
    v
Model server
    |  native KV / prefix caching, batching, decoding
    v
Model
```

## Model and backend portability

The integration boundary is the **server capability**, not a hardcoded model name.

The current lab backend is a TQ3/llama.cpp-compatible server, but the core is designed so that:

1. unknown OpenAI-shaped servers can use a conservative generic adapter;
2. recognized backends can expose richer capabilities such as slots, native cache observations, or timing counters;
3. exact reuse identity remains model/backend aware so a response from one model is not silently replayed as if another model produced it.

See [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md).

## Quick start

Requirements:

- Python 3.11+
- SQLite through Python
- an already-running compatible inference server

Install:

```bash
chmod +x install.sh
./install.sh
```

Auto-discover a local server:

```bash
~/Projects/InferenceFabric/fabric connect --auto
```

Or point Fabric at one explicitly:

```bash
~/Projects/InferenceFabric/fabric connect http://127.0.0.1:8080
```

Start the gateway:

```bash
~/Projects/InferenceFabric/fabric serve
```

Then point OpenAI-shaped clients at:

```text
http://127.0.0.1:9000/v1
```

instead of the model server directly.

## Response visibility

Fabric exposes reuse state in HTTP response headers:

```text
X-Inference-Fabric-Cache: MISS | HIT | COALESCED
X-Inference-Fabric-Request-Id: <current request>
X-Inference-Fabric-Source-Computation: <source computation on reuse>
X-Inference-Fabric-Source-Created: <original computation time on reuse>
```

Cached responses receive fresh transport IDs/timestamps, and stale backend timing fields are not replayed as if a new model execution occurred.

## Reproduce the mixed benchmark

```bash
~/Projects/InferenceFabric/fabric bench mixed \
  --mode quick \
  --backend-cache isolated \
  --workers 4 \
  --burst-workers 8
```

Then measure the combined stack with backend-native prompt caching:

```bash
~/Projects/InferenceFabric/fabric bench mixed \
  --mode quick \
  --backend-cache native \
  --workers 4 \
  --burst-workers 8
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Technical report

The full August 2026 technical report includes architecture, methodology, raw findings, limitations, related systems, portability design, and the author/project context.

- [Technical report PDF](docs/paper/Superior_MI_Labs_Inference_Fabric_Technical_Report_August_2026.pdf)
- [Technical report DOCX](docs/paper/Superior_MI_Labs_Inference_Fabric_Technical_Report_August_2026.docx)

## Project status

This is a research preview, not a claim that every workload becomes 24%, 80%, or 98% cheaper. Savings depend on reuse density and request semantics. The repository intentionally includes neutral and negative findings so results can be evaluated rather than marketed in isolation.

Current priorities:

- native-cache mixed benchmark
- randomized/interleaved cold-request A/B methodology
- multi-slot serving tests
- additional model families and sizes
- continuity quality/cost evaluation
- optional semantic retrieval with explicit false-reuse evaluation

## Superior MI

Superior MI is a planned Michigan-rooted effort organized around three long-term branches: **Superior MI Labs** for research and software, **Superior MI Compute** for local inference and infrastructure, and **Superior MI Foundation** for public-interest technology, education, access, community work, and environmental stewardship.

Inference Fabric is a Superior MI Labs project.

## Support the work

This project is currently being developed independently without institutional funding. See [SUPPORT.md](SUPPORT.md) for the founder's note and ways collaboration, equipment, compute, workspace, funding, business help, or paid technical work could materially help.

Contact: **EmersonDowell@gmail.com**

## License

Release-candidate default: **Apache License 2.0**. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
