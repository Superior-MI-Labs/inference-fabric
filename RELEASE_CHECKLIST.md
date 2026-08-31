# Public Release Checklist

## Before push

- [ ] Run full 122-test suite.
- [ ] Run `fabric doctor`.
- [ ] Confirm no personal prompts, API keys, secrets, local-only paths, or transient benchmark state are committed outside intentional raw reports.
- [ ] Confirm benchmark figures match committed JSON reports.
- [ ] Decide final repository owner/name.
- [ ] Confirm Apache-2.0 is the desired license.
- [ ] Run native-cache mixed workload and add results if available.
- [ ] Run randomized/interleaved cold A/B benchmark when implemented.
- [ ] Review SUPPORT.md wording before public publication.

## Suggested first tag

Keep the current code version during the research preview, or promote to a clean alpha tag after the remaining benchmark gates.

Suggested public tag once promoted:

```text
v0.1.0-alpha
```

## GitHub CLI publish skeleton

```bash
gh auth status

git init
git add .
git commit -m "Public research preview: Inference Fabric"
git branch -M main

gh repo create inference-fabric --public --source=. --remote=origin --push
```

If publishing under an organization, use `ORG/inference-fabric` in `gh repo create`.
