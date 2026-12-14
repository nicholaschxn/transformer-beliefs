# Belief Geometry of Nonergodic Composition 

*TTIC 31170 (Autumn 2026)*


Python code for training transformers on hidden Markov processes and on nonergodic compositions of several processes, and for testing whether the residual stream linearly represents the Bayesian belief state. It reproduces the 4-layer setup of *The Geometry of Nonergodic Composition* (Ray, Riechers & Shai, 2026) and extends it with the constrained-belief analyses (stage-by-stage probes, 1-layer models with exact enumeration, and the attention decomposition); paper linked <a href="https://nicholaschxn.github.io/assets/pdfs/hmm-paper.pdf" target="_blank">here</a>.


## Codebase Structure

### Folders
- `src/beliefgeom`: source code for this repository.
- `scripts`: command-line entry points.
- `notebooks`: a self-contained notebook that runs every analysis on Colab.
- `tests`: unit tests.

### Code
- `src/beliefgeom/processes.py`: component HMMs (Mess3, Wing, a 4-state grammar, Even), the process registry, and `Nonergodic`, which composes components and computes exact full and constrained beliefs
- `src/beliefgeom/models.py`: model and training configs, the 4-layer and 1-layer `HookedTransformer`s
- `src/beliefgeom/data.py`: `EvalSet`, the held-out sequences with their exact beliefs and probe split
- `src/beliefgeom/training.py`: training loop, learning-rate schedule, KL to the Bayes-optimal predictor
- `src/beliefgeom/runs.py`: saving and loading runs
- `src/beliefgeom/probes.py`: activations and linear probes
- `src/beliefgeom/plotting.py`: simplex and per-component cone figures
- `src/beliefgeom/shallow.py`: exact enumeration and attention decomposition for 1-layer models
- `scripts/train.py`: train the 4-layer model on a registry process and save the run
- `scripts/probe.py`: held-out probe R² per layer for a saved run
- `scripts/sync_notebook.py`: copy `src/` into the notebook's library cells

## Usage

Open `notebooks/belief_geometry.ipynb` in Colab (GPU runtime), set `PROCESS`, then run all.

To use the package directly, run `pip install -e ".[dev]"` from the repository folder, then

```bash
python scripts/train.py --process mess3_mix --out runs     # ~80 min on a T4; --quick for a smoke test
python scripts/probe.py runs/mess3_mix_seed0_<date-time>.pt
pytest
```

Processes: `mess3`, `mess3_mix`, `wing_a`, `wing_b`, `wing_c`, `wing_mix`, `grammar`, `even`, `even_mix`. Add new ones to `REGISTRY` in `processes.py`.

The notebook's library cells are generated from `src/beliefgeom/`. After changing a module, run `python scripts/sync_notebook.py` so the two stay identical.

