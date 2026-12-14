# Water leak detection

This repository contains a standalone classical graph-optimization benchmark, a hydraulic leak simulation and sensor-ranking workflow, and an optional standalone WNTR benchmark. It does not contain the private recursive graph-placement implementation.

## Pipeline overview

```mermaid
flowchart LR
    G["Weighted graph and sensor budget"] -.-> A["Pipeline A: graph-based placement (private; not included)"]
    A -.-> P["Candidate sensor placement (conceptual output)"]
    I["Bundled ZJ model and simulation settings"] --> N6["Pipeline B: Notebook 6 simulates leaks"]
    N6 --> T["Pressure-drop fact table"]
    T --> N7["Notebook 7 ranks sensors"]
    N7 --> R["Ranked sensor shortlist"]
    P -.-> F["A + B integration (planned; not included)"]
    R -.-> F
```

Solid arrows show the runnable hydraulic workflow. Dashed arrows show private or planned work. The [notebook workflow guide](docs/NOTEBOOK_WORKFLOW.md) explains what each notebook reads and produces, including the original notebooks that are not shipped. The [Pipeline A placeholder](notebooks/PIPELINE_A.md) and [integration placeholder](docs/PLANNED_INTEGRATION.md) explain the release boundary. The classical solver benchmark is separate and does not reproduce Pipeline A.

## Set up the environment

Use Python **3.10.8** and Poetry. From this folder, run `poetry install`. If Poetry needs help finding the interpreter, run `poetry env use <path-to-python-3.10.8>` first.

## Run the standalone solver benchmark

```powershell
poetry run python scripts/benchmark_solvers.py --skip-wdn --solvers SciPy --sizes 20 --instances 1 --workers 1
```

It generates small graphs in memory and solves maximum weighted independent set (MWIS): choose non-adjacent nodes with the greatest total weight, subject to a size limit. No network data is needed for this command. Results are written under `data/03_output/`. The optional `solvers` Poetry group enables the direct HiGHS and Gurobi interfaces; Gurobi requires its own license. A run that loads a real network uses only the bundled Hanoi model.

## Run the hydraulic notebooks

The included example is ZJ. The sanitized model is `data/02_preprocessed/01_sanitized/ZJ.inp`, and notebook 7 can start from the bundled `data/03_output/simulation/ZJ/fact_table_wide.parquet`. See the [ZJ data note](data/02_preprocessed/01_sanitized/README.md). Hanoi is a smaller smoke input for notebook 6 and for `wntr_sim`; it is not a second ranking example. No other network is included.

1. Run `poetry run jupyter lab` from the repository root and use its Python kernel.
2. To regenerate the fact table, open [notebook 6](notebooks/6__leak_simulation_campaign.ipynb). It reads `config/simulation_ZJ.yaml` and writes `data/03_output/simulation/ZJ/fact_table_wide.parquet`.
3. Open [notebook 7](notebooks/7__mi_mrmr_sensor_ranking.ipynb). It defaults to `WDN_NAME = "ZJ"` and reads that wide table. Start with an empty ranking-output directory when regenerating the shortlist.

The output is a **ranked shortlist**, not an implementation of the private placement optimizer.

## Standalone WNTR benchmark

This profile uses the same Poetry environment and the bundled Hanoi model named in `wntr_sim/config.yaml`. Run its numbered scripts from `wntr_sim/`, starting with `poetry run python scripts/01_build_cache.py`. The scripts generate their own caches, placements, and results. Do not commit those generated folders.

See [LICENSE](LICENSE) for the software license. The bundled ZJ and Hanoi models are research inputs with their own attribution; see the data notes. The MIT notice covers the software in this repository.
