# Reproducibility

## Verified lab backend

The current public benchmark data was collected against:

- Qwen3.6-35B-A3B-TQ3_4S GGUF
- TQ3 / llama.cpp-compatible `llama-server`
- context length: 8192
- inference slots: 1
- flash attention: enabled

The benchmark reports contain the exact model path and measured backend timing/token counters.

## Connect

```bash
fabric connect --auto
```

or:

```bash
fabric connect http://127.0.0.1:PORT --backend-hint tq3
```

Verify:

```bash
fabric backend inspect
fabric status
```

## Mixed benchmark, Fabric contribution isolated

```bash
fabric bench mixed \
  --mode quick \
  --backend-cache isolated \
  --workers 4 \
  --burst-workers 8
```

Quick mode uses 100 requests per arm and fixed seed 17.

## Combined Fabric + native backend cache

```bash
fabric bench mixed \
  --mode quick \
  --backend-cache native \
  --workers 4 \
  --burst-workers 8
```

Do not combine the isolated and native-cache experiments into one claim. They answer different questions.

## Stress tests

Exact duplicate-heavy:

```bash
fabric bench ab \
  --profile exact \
  --users 10 \
  --repeats 5 \
  --workers 1 \
  --max-tokens 128
```

Concurrent stampede:

```bash
fabric bench ab \
  --profile concurrent \
  --users 16 \
  --repeats 2 \
  --workers 16 \
  --max-tokens 128
```

## Methodology caution

The current direct and Fabric arms are not fully randomized/interleaved. This matters for cold-request timing because GPU/server state can drift across a long run. Do not infer a precise cold-path overhead from the current novel category. A randomized/interleaved benchmark is planned.

## Raw data

The repository includes the JSON reports used for the public tables. Static figures are derived from those reports.
