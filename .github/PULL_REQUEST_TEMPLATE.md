## Summary

<!-- Describe the problem solved, root cause, and key changes. -->

## Related Issues / PRs

- Closes #

## Verification Checklist

- [ ] `just check` / `pwsh -File scripts/ci_local.ps1` passed locally
- [ ] `uv run --directory engine python ../tools/check_drift.py` passed (OpenAPI + Orval + version parity)
- [ ] Zero Pandas/NumPy added to `fused_engine` and zero runtime network calls introduced
- [ ] Relevant documentation updated (`README.md`, `CHANGELOG.md`, `docs/manual/`, `ARCHITECTURE.md`)
