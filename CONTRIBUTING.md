# Contributing

Inference Fabric values small, testable changes over parallel subsystems or hidden shims.

## Design rules

- preserve one source of truth for each responsibility;
- fix root causes before adding compatibility patches;
- do not mix backend KV ownership with Fabric response reuse;
- do not allow near/semantic matches to bypass the model without explicit correctness evidence;
- preserve scope/privacy boundaries;
- keep backend integrations capability-driven;
- add characterization/regression tests with behavioral changes;
- measure before adding another model, service, database, or cache.

## Test

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Pull requests

Please describe:

1. the behavior being changed;
2. why the existing owner/component should own the change;
3. tests added or updated;
4. performance or compatibility impact;
5. any new state, dependency, or invalidation rule.
