# Inference Fabric mixed-workload benchmark

- Run: `mixed-20260831T070001Z-c80ddc0c`
- Mode: `quick`
- Backend cache: `isolated`
- Requests per arm: 100
- Model: `/home/emerson/.cache/huggingface/hub/models--YTan2000--Qwen3.6-35B-A3B-TQ3_4S/snapshots/9ff6f7c85f789f7514405831c3a05d6c7a4087af/Qwen3.6-35B-A3B-TQ3_4S.gguf`

## Overall

| Metric | Direct | Fabric |
|---|---:|---:|
| Backend calls | 100 | 76 |
| Median request ms | 8324.2 | 8206.5 |
| Backend observed ms | 198317.2 | 165253.0 |

Backend calls avoided: **24**
Backend work saved: **16.7%**
Correctness gate: **PASS**

## Traffic mix

- novel: 35
- exact: 20
- paraphrase: 15
- conversation: 10
- continuity: 5
- burst: 15

## Categories

| Category | Requests | Backend calls direct→Fabric | Cache hits | Near candidates | Parity |
|---|---:|---:|---:|---:|---:|
| novel | 35 | 35→35 | 0 | 0 | 100.0% |
| exact | 20 | 20→8 | 12 | 1 | 100.0% |
| paraphrase | 15 | 15→15 | 0 | 6 | 100.0% |
| conversation | 10 | 10→10 | 0 | 0 | 100.0% |
| continuity | 5 | 5→5 | 0 | 0 | 100.0% |
| burst | 15 | 15→3 | 0 | 0 | 100.0% |
