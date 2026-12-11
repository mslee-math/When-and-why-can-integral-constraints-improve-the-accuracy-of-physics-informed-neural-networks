"""Nonlinear Neumann problem and the quadrature used in Section 4.1."""
import math

import numpy as np
import torch
from torch import nn

from common.networks import uniform_tanh_network


class TrialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = uniform_tanh_network(1, 64, 4)

    def forward(self, x):
        return 1 + 2 * torch.tanh(self.net(2 * x - 1))


def derivative(value, x):
    return torch.autograd.grad(value, x, torch.ones_like(value), create_graph=True)[0]


def gauss(order, device):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = torch.tensor((nodes[:, None] + 1) / 2, device=device)
    w = torch.tensor(weights[:, None] / 2, device=device)
    return x, w


def residual_fields(model, x, epsilon):
    x = x.detach().clone().requires_grad_(True)
    v = model(x)
    vx = derivative(v, x)
    vxx = derivative(vx, x)
    u = 1 + torch.cos(math.pi * x)
    source = math.pi**2 * torch.cos(math.pi * x) + epsilon * (u + u**3)
    return -vxx + epsilon * (v + v**3) - source, v, vx


def boundary_loss(model, device):
    x = torch.tensor([[0.0], [1.0]], device=device, requires_grad=True)
    vx = derivative(model(x), x)
    return torch.mean(vx * vx)


def training_loss(model, x, moment_rule, epsilon, augmented):
    residual, _, _ = residual_fields(model, x, epsilon)
    pde = torch.mean(residual * residual)
    bc = boundary_loss(model, x.device)
    if augmented:
        qx, qw = moment_rule
        v = model(qx)
        integral = (torch.sum(qw * (v + v**3)) - 3.5)**2
    else:
        integral = pde.new_zeros(())
    return pde + bc + float(augmented) * integral


def evaluate(model, rule, epsilon, augmented):
    x, w = rule
    r, v, vx = residual_fields(model, x, epsilon)
    error = v - (1 + torch.cos(math.pi * x))
    derivative_error = vx - (-math.pi * torch.sin(math.pi * x))
    l2_squared = torch.sum(w * error * error)
    h1_squared = l2_squared + torch.sum(w * derivative_error * derivative_error)
    pde = torch.sum(w * r * r)
    integral_defect = torch.sum(w * (v + v**3)) - 3.5
    bc = boundary_loss(model, x.device)
    standard = pde + bc
    integral = integral_defect * integral_defect
    return dict(
        relative_l2=math.sqrt(float(l2_squared.detach()) / 1.5),
        error_h1=math.sqrt(float(h1_squared.detach())),
        eval_pde=float(pde.detach()), eval_bc=float(bc.detach()),
        eval_integral=float(integral.detach()),
        loss=float((standard + integral if augmented else standard).detach()),
    )
