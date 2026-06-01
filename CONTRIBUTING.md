# Contributing

Thanks for helping improve this project.

## How to contribute

1. Open an issue before starting a large change so the experiment scope can be discussed.
2. Keep changes reproducible: include the command, random seeds, scenario profile, and output directory for new results.
3. Do not commit private data, secrets, generated build folders, or large raw experiment outputs.
4. Add or update tests when changing optimization logic, experiment runners, data adapters, or figure scripts.
5. Run the relevant checks before opening a pull request.

## Development checks

```bash
python -m pytest
python scripts/make_all_figures.py
```

For expensive experiments, include the exact command and a short summary of the expected output instead of committing large generated artifacts.

## Pull request expectations

Pull requests should include:

- What changed and why
- Which experiment or paper claim is affected
- The validation command and seed configuration
- Any limitations, failures, or follow-up work

Maintainers may ask for smaller patches, extra reproducibility evidence, or clearer separation between source files and generated outputs.
