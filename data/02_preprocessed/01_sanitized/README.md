# Sanitized EPANET input for the hydraulic notebooks

This directory contains one model: `ZJ.inp`. Notebook 6 reads it through `config/simulation_ZJ.yaml`. Notebook 7 uses the same file for maps when `WDN_NAME` is `ZJ`.

The matching wide fact table is already at `data/03_output/simulation/ZJ/fact_table_wide.parquet`, so notebook 7 can run before notebook 6 is repeated. Notebook 6 can overwrite that table. The long fact table, the configuration snapshot, and sensor-ranking caches are not included. Graph-placement intermediates are not included either.

## ZJ source

ZJ is [system 43 in the University of Kentucky/ASCE water-distribution research database](https://www.uky.edu/WDST/SystemPages/43System_Page_ZJNetwork.html). The [database index](https://www.uky.edu/WDST/database.html) credits Graeme Dandy as the contributor. That identifies the benchmark. The upstream EPANET file and this sanitized copy are distinct, so an upstream listing does not by itself set the redistribution terms for this file or prove that simulation results match.

Hanoi, used by the smoke config and by `wntr_sim`, lives under `data/01_source/wdn_data/Hanoi/` and is not a sanitized ranking example.
