# search-agentic-sdg

Two cooperating agents that (1) analyse a dataset and (2) turn the analysis into a runnable
synthetic-data generator service.

- **Explorer** (`src/search/creator/explorer.py`) inspects a database through read-only tools,
  identifies the actors of the data model, asks (or auto-answers) domain questions and returns
  an `ExplorerResult`.
- **SDG Creator** (`src/search/creator/sdg_creator.py`) plans, writes, reviews and
  Docker-validates a FastAPI generator package.

Developed as part of [SEARCH](https://ihi-search.eu/), an Innovative Health Initiative (IHI) project.

## Requirements

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/) (or plain `pip`)
- Docker (optional; used to validate the generated generator packages — set `NO_DOCKER=1` to skip)
- Access to an OpenAI-compatible (LiteLLM) endpoint

## Installation

```bash
uv sync --extra dev            # or: pip install -e ".[dev]"
uv sync --extra baselines      # optional: SDV and GReaT for the baseline comparison
```

## Configuration

```bash
export SDG_API_BASE=https://your-litellm-endpoint   # required: no default, it decides where data is sent
export OPENAI_API_KEY=...                           # API key for the endpoint
export SDG_MODEL=openai/gpt-4o                      # optional: generator model (LiteLLM model string)
```

The API key is read from `$OPENAI_API_KEY` (or the variable named by `--api-key-env`) and sent to
the endpoint, so use an endpoint that accepts that key.

Instead of exporting the variables, copy [.env.template](.env.template) to `.env` and fill in your
values — both the CLI and the experiment scripts pick it up automatically (shell variables always
take precedence).

## Datasets

The experiments use five relational datasets, which are **not** bundled with this repository —
see [datasets/README.md](datasets/README.md) for where to obtain each one and how to build the
SQLite databases the tools expect. In short:

| ID | Dataset | Source |
|----|---------|--------|
| D1 | MIMIC-III (credentialed) | PhysioNet |
| D1-obf | D1 with anonymised table/column names | built from D1 (`scripts/rename_tables_and_cols.py`) |
| D2 | Synthea synthetic EHR | synthea.org |
| D3 | Brazilian e-commerce (Olist) | Kaggle |
| D4 | Wine Quality (two tables) | UCI Machine Learning Repository |

Each dataset's location can be overridden with the `SDG_WINE_DB`, `SDG_MIMIC_DB`,
`SDG_MIMIC_OBF_DB`, `SDG_SYNTHEA_DB` and `SDG_D3_DB` environment variables (see
`experiments/datasets.json`).

## Tests

```bash
uv run pytest                  # offline: scripted LLM, no network, Docker tests skip when no daemon is available
```

## Development

Pre-commit hooks (ruff lint + format, whitespace and file hygiene checks):

```bash
uv run pre-commit install      # once per clone
uv run pre-commit run --all-files
```

## Usage

Run the Explorer on a database:

```bash
uv run python -m search.creator.cli \
    --database datasets/wine.db \
    --description "Portuguese wine samples with physicochemical measurements and quality scores" \
    --model "$SDG_MODEL" --api-base "$SDG_API_BASE"
```

## Experiments

The experiment code is in `src/search/experiments/`. There is one script per experiment class
(all source `scripts/lib/common.sh`, resume on re-run, and fan their variants out over `$JOBS`
parallel workers):

```bash
export SDG_API_BASE=https://your-litellm-endpoint   # required: no default, it decides where data is sent
export OPENAI_API_KEY=...

scripts/preflight.sh          # checks uv, endpoint, key, Docker, datasets; --grid prints the cell grid
scripts/pilot.sh              # 6-cell D4 smoke run before anything expensive
scripts/e1_understanding.sh   # E1: Explorer vs single-shot baselines        (D4, D1, D1-obf)
scripts/e2_construction.sh    # E2: construction funnel and repair ablations (10 seeds)
scripts/e3_quality.sh         # E3: fidelity/utility/privacy vs SDV, GReaT, ...
scripts/e4_ablations.sh       # E4: component ablations + question budget k
scripts/e5_generality.sh      # E5: model-profile sweep on D4 (experiments/profiles.json)
scripts/e6_protection.sh      # E6: canary audit
scripts/campaign.sh           # everything above, in order, then the report
scripts/report.sh             # rebuild results/report.md (no LLM calls)
```

Useful environment variables (see the header of `scripts/lib/common.sh`): `SDG_MODEL`, `SEEDS`,
`DATASETS`, `JOBS`, `N_RECORDS`, `ANSWERS`, `OUTPUT`, `NO_DOCKER=1`, `ALLOW_MIMIC=1`.
Every worker writes its own `results/results.parts/*.jsonl`; the report merges them and
de-duplicates by cell. Cells shared between experiments (e.g. `full`) are computed once: a record
is reused only if its experiment tags cover what a later script needs. Do not run two experiment
scripts concurrently.

The underlying CLI can also be driven directly:

```bash
uv run python -m search.experiments.run run --dry-run                       # list the grid and which datasets are available
uv run python -m search.experiments.run run -e E1,E2,E3,E4,E6 --seeds 5 -o results
uv run python -m search.experiments.run run -d D4 -e E3 --seeds 2 --max-cells 4   # small pilot
uv run python -m search.experiments.run report --results results              # file, directory or glob
```

Results are appended to `results/results.jsonl` (finished cells are skipped on re-runs) and
summarised in `results/report.md`.

## Repository layout

```
src/search/creator/      Explorer and SDG Creator agents
src/search/sdg/          the generated-generator runtime (agents, prompts, data model)
src/search/experiments/  experiment harness, metrics, baselines, reporting, CLI
scripts/                 experiment drivers and dataset utilities
experiments/             dataset registry, model profiles, reference annotations
tests/                   offline test suite (scripted LLM, no network)
datasets/                dataset provenance and build instructions
```

## Acknowledgements

This project is partly supported by the Innovative Health Initiative Joint Undertaking (IHI JU)
under grant agreement No. 101172997 — [SEARCH](https://ihi-search.eu/).
Views and opinions expressed are however those of the author(s) only and do not necessarily
reflect those of the European Union or the IHI JU. Neither the European Union nor the IHI JU can
be held responsible for them.

Built with [LangChain](https://github.com/langchain-ai/langchain) for LLM orchestration and
[READI](https://github.com/IBM/readi-privacy) for semantic type detection.

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Disclaimer

This is research code. For production use, additional testing and optimization may be required.
