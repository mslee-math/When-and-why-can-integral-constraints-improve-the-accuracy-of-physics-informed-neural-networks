"""Tanh network used by the Neumann and reaction–diffusion examples."""

from torch import nn


def uniform_tanh_network(inputs, width, hidden_layers):
    """Initialize each linear layer before constructing the next one.

    This order reproduces the seeded weights of the two Sobol-based examples.
    """
    sizes = [inputs] + [width] * hidden_layers + [1]
    modules = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        layer = nn.Linear(n_in, n_out)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        modules.append(layer)
        if i < len(sizes) - 2:
            modules.append(nn.Tanh())
    return nn.Sequential(*modules)
