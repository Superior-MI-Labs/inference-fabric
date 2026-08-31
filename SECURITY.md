# Security Policy

Inference Fabric may sit between private application traffic and a language-model server. Treat privacy boundaries as correctness boundaries.

## Sensitive areas

- cross-user or cross-tenant cache reuse;
- scope identity and invalidation;
- persistence of prompts/responses;
- backend authentication forwarding;
- cache collision or incorrect model identity;
- continuity leakage between users/projects;
- timing side channels in shared deployments.

Private user scope is the default. Global/shared reuse should only be enabled for content that is intentionally shareable.

## Reporting

For a private security report, contact **EmersonDowell@gmail.com** with subject `Inference Fabric Security`.

Do not include private user prompts, credentials, API keys, or sensitive model outputs in public issues.
