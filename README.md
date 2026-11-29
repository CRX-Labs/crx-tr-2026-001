# CRX-TR-2026-001 | AI Shadow Profiler

**v1.0 — author-approved release, 28 November 2026**. Independent technical report from CRX Labs; not peer reviewed. No human physiological data are used. See `RELEASE-GATE.md` for authorization and outstanding public deployment steps. Original code: Apache-2.0; manuscript, original figures and synthetic data: CC BY 4.0, subject to applicable third-party rights. See `LICENSE.md`.

## Build the report
Use LuaLaTeX (TeX Live 2025 or compatible), with Libertinus fonts and the packages in `main.tex`. Run `latexmk -lualatex -interaction=nonstopmode -halt-on-error main.tex`. On Overleaf, select LuaLaTeX and `main.tex`. Vector figures are supplied; no Python is needed to compile.

## Reproduce experiments
Use Python 3.13.5 in an isolated environment. From the package root:

```sh
python -m pip install -r original-benchmark/requirements-lock.txt
cd original-benchmark
python -m unittest -v test_benchmark
python benchmark.py
cd ..
python verify_replay.py
python analyze.py
```

`verify_replay.py` compares the seven regenerated CSVs against `data/`; exits nonzero if a difference is detected. `analyze.py` regenerates figures and exact risk from archived data. Fresh test/replay logs are supplied under `data/`. Cross-platform byte equality is not guaranteed.

## Cite
Shreyansh Srivastava. *AI Shadow Profiler: Accuracy, Calibration and Robustness of Classifiers on Synthetic Psychophysiological Feature Proxies*. CRX Labs, technical report CRX-TR-2026-001, v1.0, 2026. Citation metadata is supplied in `CITATION.cff`; no DOI is assigned.

Do not use this synthetic benchmark for medical, hiring, surveillance or individual profiling decisions.
