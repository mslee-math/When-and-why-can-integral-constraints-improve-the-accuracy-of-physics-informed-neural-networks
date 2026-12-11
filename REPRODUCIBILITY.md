# Reproduction check

Seven fresh trainings completed on one NVIDIA RTX A6000, using seed 11 and the public entry points. The environment used Python 3.12.12, PyTorch 2.11.0+cu130, NumPy 2.4.2 and CUDA 13.0. Each completed method ran with the optimizer budget specified in the README.

The two error columns give final relative $L^2$ errors. The two loss columns use the independent evaluation of the method's own loss. The original columns refer to the same seed used in the paper. Tables 1–4 summarize five seeds.

| Example | Parameter | Method | New error | Original error | New loss | Original loss |
|---|---:|---|---:|---:|---:|---:|
| Nonlinear Neumann | ε = 0.01 | Standard | 1.93686e-02 | 7.00918e-03 | 2.14032e-06 | 1.02902e-06 |
| Nonlinear Neumann | ε = 0.01 | Augmented | 1.64240e-06 | 1.74473e-06 | 2.26649e-06 | 2.34014e-06 |
| Helmholtz | ε = 0.01 | Standard | 3.65035e-02 | 3.65035e-02 | 1.61953e-06 | 1.61953e-06 |
| Helmholtz | ε = 0.01 | Augmented | 1.75451e-05 | 1.75451e-05 | 1.17322e-06 | 1.17322e-06 |
| Stationary Burgers | ε = 0.1 | Standard | 1.26216e-02 | 1.26216e-02 | 4.47338e-09 | 4.47338e-09 |
| Stationary Burgers | ε = 0.1 | Augmented | 5.55710e-07 | 5.55710e-07 | 9.80987e-10 | 9.80987e-10 |
| Reaction–diffusion | T = 16 | Standard | 4.23251e-02 | 4.25572e-02 | 4.76740e-08 | 4.76956e-08 |

The Helmholtz and Burgers pairs reproduced all four archived values for each example at the recorded precision. For Neumann, the Standard error was 2.76 times the archived error for this seed. The Augmented error was about 6% lower than its archived value. Both comparisons showed a substantially smaller error with Augmented. At T = 16, the new reaction–diffusion Standard error was 0.55% lower than its archived value. The reaction–diffusion Augmented run was stopped during Adam, so its endpoint is unverified in this check.

The [comparison CSV](verification/seed_11.csv) gives unrounded endpoints and optimizer counts for all seven completed runs.

## Initial weights and training points

For all four examples and all five paper seeds, the regenerated weights and point sets matched the archived inputs in 95 SHA-256 comparisons. These checks include the entire Sobol stream and the fixed L-BFGS batch where applicable.
