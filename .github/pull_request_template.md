## What changed

<!-- One or two sentences: what this does and why. Link the issue if there is one. -->

## How I verified it

<!-- The exact commands you ran and what they printed, for example:

    swiftc Sources/MemoryBudget.swift Tests/MemoryBudgetTests.swift -o /tmp/mlx-memory-budget-tests && /tmp/mlx-memory-budget-tests
    PYTHONPATH=Backend ~/.mlx-stack/mlx-stack-venv/bin/python -m unittest discover -s Backend/tests -v

For a visible change: a screenshot of the window before and after. -->

## Checklist

- [ ] Both test suites pass (`swiftc` suites in `Tests/`, backend suite in `Backend/tests/`).
- [ ] User-visible changes have a line in `CHANGELOG.md`.
- [ ] No API keys, tokens, private paths or personal data in the diff, the screenshots or the logs.
- [ ] Agent configurations are still generated copies with backups, never edited in place.
