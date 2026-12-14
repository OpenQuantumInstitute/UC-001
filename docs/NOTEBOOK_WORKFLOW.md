# Notebook workflow: inputs, outputs, and availability

The project explored two approaches to sensor placement. **Pipeline A** uses a weighted graph to propose where sensors could be placed. **Pipeline B** simulates hydraulic leaks and ranks locations by how informative their pressure readings are. These are complementary approaches, not consecutive steps in one runnable workflow. Their proposed integration is [not included](PLANNED_INTEGRATION.md).

## Pipeline A — graph-based placement (private notebooks)

The names below identify the original notebooks. They are **not shipped or runnable** in this repository. Inputs and outputs are described by their role; the recursive and coarsening implementation, internal artifact formats, and intermediate files are not included.

### Main workflow

1. **`0__wdn_preprocessing.ipynb` — prepare the network.** Reads an EPANET model and preprocessing settings. Produces a cleaned hydraulic model and a weighted graph for graph-based placement.
2. **`1__graph_clustering.ipynb` — divide the graph into groups.** Reads the prepared graph and produces grouped graph inputs for the next stage.
3. **`2__graph_overlap.ipynb` — identify connections at group boundaries.** Reads the groups and the associated graph. Produces subgraph inputs with boundary information so later stages can account for connections across groups.
4. **Merge and reduce.** The original work had two notebook tracks for this part. The names distinguish the tracks; they are not a single combined run:
   - **`3__quantum_mwis_merge.ipynb`** reads prepared subgraphs and produces a merged placement graph using a quantum optimization route. **`4__graph_coarsening.ipynb`** reads that merged graph and produces a smaller graph representation for the next pass.
   - **`4__graph_merge.ipynb`** reads prepared subgraphs and produces a merged graph using a classical route. **`5__graph_coarsening.ipynb`** reads that merged graph and produces a smaller representation for the next pass in this track.

The intended end result of the private workflow is a candidate placement on the original network under a sensor budget. An intermediate reduced graph is not itself a sensor placement.

### Quantum runs and classical comparisons

These are experiment or comparison notebooks, not additional steps required by Pipeline B.

- **`3__quantum_mis.ipynb`** reads prepared network subgraphs and produces candidate independent sets: groups of nodes with no graph edge between selected nodes.
- **`x3__quantum_mwis_batch.ipynb`** reads prepared network subgraphs with weights and produces batches of candidate weighted selections. It consumes subgraph inputs, not the output of the coarsening notebook.
- **`3b__quantum_mis_batch.ipynb`** and **`x3__quantum_mis_batch.ipynb`** read synthetic graph fixtures and write benchmark results from batches of quantum runs.
- **`b1__MWIS_milp_solver.ipynb`** reads synthetic weighted graphs and writes classical solver benchmarks. **`b3__qubo_solver.ipynb`** reads synthetic weighted graphs and writes benchmarks from a quadratic binary optimization formulation.
- **`b2__k-MWIS_with_cost.ipynb`** reads a prepared or reduced network graph and writes a candidate placement for the deployment-cost baseline.
- **`b0__benchmark_comparison.ipynb`** reads saved solver result tables and produces comparison plots; it does not solve the instances itself.

### Walkthroughs and validation

- **`00__pipeline_overview.ipynb`** starts from a prepared network graph and illustrates the end-to-end stages. **`final_algorithm.ipynb`** demonstrates running the full workflow and inspecting its candidate placement.
- **`benchmark_quantum_pipeline_walkthrough.ipynb`** uses synthetic graphs or network models to demonstrate quantum and classical comparison runs and their results.
- **`implementation_comparison.ipynb`** starts from representative network and synthetic graph inputs and compares the two graph backends. **`graph_register_mapping.ipynb`** starts from prepared subgraphs and explores how their nodes can be represented as atom positions.

The public [standalone classical solver benchmark](../README.md#run-the-standalone-solver-benchmark) is a separate example. It does not import these notebooks or reproduce the private workflow.

## Pipeline B — hydraulic leak simulation and sensor ranking (included)

1. **[Notebook 6 — leak simulation campaign](../notebooks/6__leak_simulation_campaign.ipynb).** Reads an EPANET model and a YAML configuration. Runs a no-leak baseline and simulated leaks, then summarizes how the pressure changes at candidate sensor locations. Writes `fact_table_wide.parquet` for notebook 7, a long-format table for inspection, and a configuration snapshot.
2. **[Notebook 7 — sensor ranking](../notebooks/7__mi_mrmr_sensor_ranking.ipynb).** Reads notebook 6's wide table and uses the matching EPANET model for network maps. It measures **relevance** (how useful a sensor is for distinguishing leak locations) and **redundancy** (how much sensors repeat one another's information). It writes a ranked CSV shortlist and an analysis bundle. This is a ranking, not a graph-constrained deployment.

Both notebooks use ZJ. The sanitized model and the wide fact table are included, so notebook 7 can start immediately. [ZJ data notes](../data/02_preprocessed/01_sanitized/README.md) record the source. Hanoi is a smoke input for notebook 6 and for `wntr_sim`, not a second ranking example.
