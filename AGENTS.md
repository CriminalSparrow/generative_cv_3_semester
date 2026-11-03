# Project working agreements

- Preserve measured results and keep plans separate from completed runs.
- Run generator/training computations locally on MPS; no silent CPU fallback.
- Follow PEP8, 79 columns, type/document interfaces where useful.
- Include a README.md in every project-owned subdirectory.
- Keep private/ ignored and never add datasets, weights or environment to Git.
- From repo root: `.venv/bin/ruff check src scripts tests`,
  `.venv/bin/ruff format --check src scripts tests`, `.venv/bin/pytest -q`.
- After changing report content, rebuild and visually inspect all PDF pages.
- Never fabricate metrics; report the actual sample size and device.
