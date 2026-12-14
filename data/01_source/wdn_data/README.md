# Raw EPANET input

This tree contains one model: `Hanoi/Hanoi.inp`.

- `config/simulation_Hanoi.yaml` uses it for a short notebook 6 smoke run. Notebook 7 is the ZJ ranking example and does not use this file.
- `wntr_sim/config.yaml` uses the same path.
- The standalone graph benchmark can run on generated graphs with `--skip-wdn`. If it loads a real network, the only bundled file it looks for is `Hanoi/Hanoi.inp`.

The ZJ hydraulic example uses the sanitized model in `data/02_preprocessed/01_sanitized/ZJ.inp`, not a raw file in this directory.
