"""Paired Sobol batches used by the Neumann and reaction–diffusion examples."""

import torch


def sobol_batches(seed, dimension, batches, points):
    """Draw on CPU; the last block is reserved for L-BFGS."""
    engine = torch.quasirandom.SobolEngine(dimension, scramble=True, seed=seed + 100003)
    return engine.draw(batches * points, dtype=torch.float64).reshape(batches, points, dimension)
