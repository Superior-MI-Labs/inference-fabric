# Changelog

## 0.17.0.dev0 - Research Preview

- added release-grade mixed workload benchmark;
- 100-request quick profile with novel, exact, paraphrase, conversation, continuity, and burst traffic;
- per-category correctness and reuse reporting;
- continuity/privacy canary checks;
- interrupt-safe benchmark outputs and progress reporting;
- capability-driven backend adapter architecture;
- generic OpenAI-shaped fallback adapter;
- safer cache-hit response envelope semantics;
- explicit MISS/HIT/COALESCED headers;
- answer-basis injection disabled by default after live measurement;
- exact-reuse and single-flight stress validation on Qwen3.6-35B-A3B-TQ3_4S.
