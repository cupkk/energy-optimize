# Open Source Maintenance

This document summarizes the public maintenance model for `energy-optimize`.

## Project scope

`energy-optimize` is reproducible research code for online risk-aware distributed EV charging scheduling. It compares offline optimization with a Lyapunov-ADMM online method and includes experiment runners, multi-seed statistics, sensitivity sweeps, public-data checks, tests, figure generation, and a paper draft.

The repository is intended to be useful for:

- researchers studying online EV charging control under capacity and uncertainty constraints
- developers reproducing Lyapunov-ADMM baselines and ablations
- maintainers connecting experiment outputs to paper figures and claims

## Maintainer responsibilities

The primary maintainer is responsible for:

- reviewing changes to optimization logic, experiment runners, public-data adapters, and figure generation
- triaging issues about reproducibility, seed settings, scenario profiles, and paper-artifact consistency
- keeping private data, secrets, and large generated outputs out of version control
- documenting commands, seeds, summary CSVs, and known limitations for new results
- cutting releases when the public baseline, paper artifacts, or reproducibility workflow changes materially

## Current maintenance priorities

1. Keep experiment commands and paper-facing artifacts reproducible.
2. Expand tests around optimization invariants, input validation, and output summaries.
3. Clarify which files are source, processed public results, generated outputs, and paper artifacts.
4. Track paper-claim changes alongside the code or data change that produced them.
5. Add small issues for robustness, documentation, and public-data validation tasks.

## API-credit use boundary

If external AI/API credits are used, they should support repository maintenance: test generation, code-review assistance, experiment-log summarization, paper/code consistency checks, and documentation. They should not fabricate numerical results or replace local experiment execution.
