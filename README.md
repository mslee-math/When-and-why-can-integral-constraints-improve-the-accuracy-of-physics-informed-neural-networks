# When and why can integral constraints improve the accuracy of physics-informed neural networks?

Numerical experiments accompanying the manuscript by Myeong-Su Lee. Each example trains two PINNs from identical initial weights. **Standard** minimizes the PDE and data losses defined in Section 4. **Augmented** adds the integral penalty from the corresponding example. All runs start from the specified seed and generate their training points locally.

## Installation

The paper used Python 3.12.12, PyTorch 2.11.0 with CUDA 13.0, NumPy 2.4.2, double precision and one NVIDIA RTX A6000 per run. From the repository root on a Linux system with a compatible NVIDIA driver, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

The CUDA build for CPython 3.12 is listed in the [PyTorch CUDA 13.0 wheel index](https://download.pytorch.org/whl/cu130/torch/).

## Run a paired experiment

Select one physical GPU with `CUDA_VISIBLE_DEVICES`. Inside that process, PyTorch addresses the selected GPU as `cuda:0`. Each command below runs Standard and then Augmented at the full paper budget.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m examples.neumann.run --epsilon 0.01 --seed 11
python -m examples.helmholtz.run --epsilon 0.01 --seed 11
python -m examples.burgers.run --epsilon 0.1 --seed 11
python -m examples.reaction_diffusion.run --time 16 --seed 11
```

Use `--method standard` or `--method augmented` for a single method. Set `--output PATH` to choose the output directory. The default is `runs/`. Each method writes to its own subdirectory, for example `runs/neumann/0.01/seed_11/standard/`. To repeat a completed or interrupted run, select a fresh output path.

## Paper settings

| Section | Parameter values | Hidden layers × width | Adam updates | L-BFGS budget | PDE and integral training rules |
|---|---|---|---:|---:|---|
| 4.1 Nonlinear Neumann | ε = 1, 0.1, 0.01, 0.001 | 4 × 64 | 10,000 | ≤ 10,000 | 512 Sobol points and 128 Gauss–Legendre nodes |
| 4.2 Helmholtz | ε = 1, 0.1, 0.01, 0.001 | 3 × 48 | 0 | 2,000 calls | 96 Gauss–Legendre nodes for both |
| 4.3 Stationary Burgers | ε = 1, 0.1, 0.01 | 4 × 64 | 50,000 | ≤ 10,000 | 8 Gauss–Legendre nodes on each of 1,024 subintervals for both |
| 4.4 Reaction–diffusion | T = 4, 8, 16 | 4 × 64 | 200,000 | ≤ 10,000 | 1,024 Sobol points and initially 128 × 32 Gauss–Legendre nodes in time and space |

The paired seeds are 11, 29, 47, 71 and 89. All networks use tanh. The two Neumann endpoint derivatives enter the Section 4.1 boundary loss with equal weight. The other networks satisfy the boundary conditions by construction. Section 4.3 uses a **unit coefficient** on the squared Burgers integral defect at every viscosity. The reaction–diffusion initial condition uses 64 Gauss–Legendre nodes. Its input time coordinate is normalized by $T$, and the residual includes the factor $1/T$ on the corresponding time derivative.

Neumann, Burgers and reaction–diffusion use cosine learning-rate schedules starting at `1e-3` and ending at `1e-4`, `1e-5` and `1e-8`, respectively. Sobol batches change after every 100 Adam updates. L-BFGS uses a fixed batch, and each of these three examples stops at the budget or a parameter-gradient infinity norm of `1e-10`. Helmholtz uses all 2,000 L-BFGS calls.

Run the complete five-seed matrix for one example, or all 140 trainings sequentially, with

```bash
python run_paper.py --example burgers --output runs/burgers_matrix
python run_paper.py --example all --output runs/full_matrix
```

## Read and compare results

`result.json` gives the final relative $L^2$ error (`relative_l2`), the independently evaluated loss for the trained method (`loss`), and optimizer counts. `history.jsonl` records intermediate diagnostics. The three spatial examples also save the final solution profile. Helmholtz logs every ten calls plus calls 0, 1 and 2. Figure 3 displayed calls 0, 2, 10 and multiples of 50 for seeds 11, 29 and 47, and the full recorded series for seeds 71 and 89. The two metrics in [paper_results.csv](paper_results.csv) are the archived endpoints used for the relative-error and final-loss columns of Tables 1–4. Each table row summarizes the five paired seeds using the arithmetic mean and sample standard deviation.

```bash
python compare_results.py --output runs
```

This compares every completed method under the specified output directory with the archived result for that exact parameter and seed. The output puts the new and original errors and losses side by side. See [the single-seed reproduction check](REPRODUCIBILITY.md) for the paired examples tested with the public code.

## Source layout

- [common/](common/) contains shared argument handling, output paths, the cosine schedule, and the network initialization and Sobol sampling shared by the Neumann and reaction–diffusion examples.
- [examples/neumann/](examples/neumann/), [examples/helmholtz/](examples/helmholtz/), [examples/burgers/](examples/burgers/) and [examples/reaction_diffusion/](examples/reaction_diffusion/) contain the PDE, loss, optimizer loop and independent evaluation for each example.
- [run_paper.py](run_paper.py) enumerates the published settings. [compare_results.py](compare_results.py) reads the final outputs and matches the original run identities.
