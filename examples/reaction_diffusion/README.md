# Reaction–diffusion

Run from the repository root. The paper uses terminal times 4, 8 and 16 and seeds 11, 29, 47, 71 and 89. The default `--method both` runs the two losses sequentially from identical initial weights and residual samples.

```sh
python -m examples.reaction_diffusion.run --time 16 --seed 11 --device cuda:0 --output runs
```

The network takes $2t/T-1$ and $\cos(\pi x)$ as inputs. Four hidden layers of width 64 use tanh and Xavier uniform initialization. The Neumann condition holds by construction. Both methods penalize the physical PDE residual and the initial error. Augmented also penalizes the squared difference between the spatial mean and $1+\tfrac12\sin(t)$, averaged over time.

- Adam takes 200,000 updates with the cosine learning rate decreasing from $10^{-3}$ to $10^{-8}$. The 1,024 Sobol residual points change every 100 updates. The initial data use a 64-point Gauss–Legendre rule.
- L-BFGS uses the next fixed Sobol batch, a history of 50, a strong-Wolfe line search and up to 10,000 accepted updates. The gradient infinity-norm tolerance is $10^{-10}$.
- The training mean starts with 128 time and 32 space Gauss–Legendre points. At the scheduled evaluations the code compares the mean penalty and its parameter gradient with the next finer rule. If refinement is needed during L-BFGS, it resets the optimizer history.
- Final errors and losses use 256 Gauss–Legendre points per unit interval in physical time and 128 in space, checked against a coarser rule. The squared space-time norm uses the time average $dt/T$. Relative error uses the exact solution norm.
- `result.json` gives the final relative error, absolute error and each loss component. `history.jsonl` contains the independently evaluated loss and error at each reported update, with the composite quadrature at the final point. `progress.jsonl` records the live global-rule evaluations. `weights.pt` contains the final model state.

The seed hashes in `seeds.json` verify the archived initial weights, the full residual stream and the fixed L-BFGS batch. The recorded initialization environment used Python 3.12.12, NumPy 2.4.2 and PyTorch 2.11.0+cu130.

