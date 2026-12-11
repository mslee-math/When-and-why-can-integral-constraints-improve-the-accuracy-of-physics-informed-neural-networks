# Integral constraints in physics-informed neural networks

This repository contains the code to reproduce the four numerical experiments in Myeong-Su Lee's paper [When and why can integral constraints improve the accuracy of physics-informed neural networks?](https://arxiv.org/abs/2611.25515).

## Environment

The experiments used Linux, Python 3.12.12, PyTorch 2.11.0 with CUDA 13.0, NumPy 2.4.2 and one NVIDIA RTX A6000 GPU. From the repository root, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Run the experiments

To reproduce all four experiments with the parameters and seeds used in the paper, run

```bash
python run_paper.py --example all --output runs/paper
```

To run a single example, choose one of the commands below. Each trains both the Standard and Augmented models and saves the results under `runs/`.

```bash
python -m examples.neumann.run --epsilon 0.01 --seed 11
python -m examples.helmholtz.run --epsilon 0.01 --seed 11
python -m examples.burgers.run --epsilon 0.1 --seed 11
python -m examples.reaction_diffusion.run --time 16 --seed 11
```

