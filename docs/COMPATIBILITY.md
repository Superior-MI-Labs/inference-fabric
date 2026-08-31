# Backend and model compatibility

Inference Fabric integrates at the inference-server boundary, not by hardcoding model names. A model family such as Qwen, Llama, Gemma, Mistral, or a future model should not require core changes merely because its name is new.

## Compatibility tiers

### Tier 1: generic compatible server

If a server exposes an OpenAI-shaped model list and chat/completion endpoint, Fabric can use the generic adapter. Unknown capabilities remain `unknown`; Fabric does not invent support from a model name.

Tier 1 is enough for transparent proxying, deterministic exact reuse, single-flight duplicate collapse, scoped continuity, context compilation, traces, and benchmarking.

### Tier 2: recognized backend

A recognized inference server may expose richer read-only evidence. The current first-class adapter is `llama.cpp`, including TQ3/TurboQuant variants when detected or explicitly hinted. Rich evidence may include context size, slots, modalities, build information, native cache counters, or model metadata.

### Tier 3: live qualification

Fabric can make a tiny qualification request and save a capability receipt for the exact running server/model pair. Live evidence outranks static assumptions.

## Human setup

Try automatic discovery first:

```bash
~/Projects/InferenceFabric/fabric connect --auto
```

Or point Fabric at any server root or `/v1` URL:

```bash
~/Projects/InferenceFabric/fabric connect http://127.0.0.1:8080
```

For a known TQ3 server:

```bash
~/Projects/InferenceFabric/fabric connect http://127.0.0.1:1920 --backend-hint tq3
```

Then run:

```bash
~/Projects/InferenceFabric/fabric backend inspect
~/Projects/InferenceFabric/fabric serve
```

Clients use `http://127.0.0.1:9000/v1` instead of the backend URL.

## Model-safe reuse

Finished responses are not globally interchangeable across models. Exact reuse identity includes backend/model configuration plus the request, relevant headers, context fingerprint, scope, and generation semantics. Changing models therefore misses the old finished-response cache by default.

Reusable model-independent knowledge can later be promoted into a different layer; it must not be confused with a finished response from a specific model.

## Adding a backend

Backend adapters implement one small contract: probe the server and return an evidence-backed capability profile. Reuse, continuity, context, and cache policy remain owned by Fabric core.

The current code has:

```text
backends/
  base.py             # adapter contract
  registry.py         # capability-driven selection
  generic_openai.py   # safe generic fallback
  llamacpp.py         # rich llama.cpp/TQ3 introspection
```

Future Ollama, vLLM, SGLang, LM Studio, or other adapters should extend this boundary rather than add model-name conditionals throughout the core.
