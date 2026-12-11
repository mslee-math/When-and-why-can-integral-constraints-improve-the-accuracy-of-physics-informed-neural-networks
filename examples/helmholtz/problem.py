"""Dirichlet Helmholtz equation with an integral condition on the second sine mode."""
from __future__ import annotations

import math
import numpy as np
import torch

NAME = "helmholtz"
INPUT_DIM = 1
DEFAULT_RULE_CONFIG = {
    "residual_order": 96,
    "moment_order": 96,
    "evaluation_points": 2049,
}


def input_transform(x):
    return 2.0 * x - 1.0


def boundary_factor(x):
    return x[:, :1] * (1.0 - x[:, :1])


def source(x, parameter):
    del parameter
    return -3.0 * math.pi**2 * torch.sin(math.pi * x[:, :1]) + (
        5.0 * math.pi**2 / 4.0
    ) * torch.sin(3.0 * math.pi * x[:, :1])


def exact_solution(x, parameter):
    eps = float(parameter)
    a = -3.0 * math.pi**2 / (eps - 3.0 * math.pi**2)
    b = (5.0 * math.pi**2 / 4.0) / (eps + 5.0 * math.pi**2)
    return a * torch.sin(math.pi * x[:, :1]) + b * torch.sin(3.0 * math.pi * x[:, :1])


def _gauss(order, device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return (
        torch.as_tensor((nodes + 1.0)[:, None] / 2.0, device=device, dtype=dtype),
        torch.as_tensor(weights[:, None] / 2.0, device=device, dtype=dtype),
    )


def build_rules(device, dtype, config=None, level="train"):
    cfg = dict(DEFAULT_RULE_CONFIG)
    cfg.update(config or {})
    if level not in ("train", "fine", "refined"):
        raise ValueError(f"Unknown quadrature level {level}")
    factor = 1 if level == "train" else 2
    x, w = _gauss(factor * int(cfg["residual_order"]), device, dtype)
    xm, wm = _gauss(factor * int(cfg["moment_order"]), device, dtype)
    return {"x": x, "w": w, "moment_x": xm, "moment_w": wm, "config": cfg, "level": level}


def residual(model, x, parameter, create_graph=True):
    xx = x.detach().clone().requires_grad_(True)
    u = model(xx)
    ux = torch.autograd.grad(u.sum(), xx, create_graph=True)[0]
    uxx = torch.autograd.grad(ux.sum(), xx, create_graph=create_graph)[0]
    return -uxx - (4.0 * math.pi**2 - float(parameter)) * u - source(xx, parameter)


def loss_terms(model, parameter, rules, need_constraint=True):
    r = residual(model, rules["x"], parameter, create_graph=True)
    terms = {"pde": torch.sum(rules["w"] * r.square())}
    if need_constraint:
        x = rules["moment_x"]
        phi = math.sqrt(2.0) * torch.sin(2.0 * math.pi * x)
        # The moment target is exactly zero by fixed-source orthogonality.
        # No exact interior solution value enters either training loss.
        moment = torch.sum(rules["moment_w"] * model(x) * phi)
        terms["integral"] = moment.square()
    return terms


def evaluate(model, parameter, device, dtype, config=None):
    cfg = dict(DEFAULT_RULE_CONFIG)
    cfg.update(config or {})
    x = torch.linspace(0.0, 1.0, int(cfg["evaluation_points"]), device=device, dtype=dtype).reshape(-1, 1)
    xx = x.detach().clone().requires_grad_(True)
    pred = model(xx)
    truth = exact_solution(xx, parameter)
    err = pred - truth
    grad_err = torch.autograd.grad(err.sum(), xx, create_graph=False)[0]
    trap = lambda z: torch.trapezoid(z.reshape(-1), x.reshape(-1))
    with torch.no_grad():
        e2 = trap(err.detach().square())
        u2 = trap(truth.detach().square())
        mode = trap(err.detach() * math.sqrt(2.0) * torch.sin(2.0 * math.pi * x))
        mean_error = trap(err.detach())
        h1 = trap(grad_err.detach().square())
    r = residual(model, x, parameter, create_graph=False)
    pde = trap(r.detach().square())
    return {
        "error_l2_squared": float(e2),
        "exact_l2_squared": float(u2),
        "relative_l2": float(torch.sqrt(e2 / u2)),
        "error_h1_seminorm_squared": float(h1),
        "resonant_error": float(mode),
        "resonant_error_squared": float(mode.square()),
        "nonresonant_error_l2_squared": float(torch.clamp(e2 - mode.square(), min=0.0)),
        "mean_error": float(mean_error),
        "pde_eval": float(pde),
        "integral_eval": float(mode.square()),
        "evaluation_points": int(cfg["evaluation_points"]),
    }


def field_snapshot(model, parameter, device, dtype, config=None):
    cfg = dict(DEFAULT_RULE_CONFIG)
    cfg.update(config or {})
    x = torch.linspace(0.0, 1.0, int(cfg["evaluation_points"]), device=device, dtype=dtype).reshape(-1, 1)
    with torch.no_grad():
        pred = model(x)
        truth = exact_solution(x, parameter)
    return {"x": x.cpu().numpy(), "prediction": pred.cpu().numpy(), "exact": truth.cpu().numpy(), "error": (pred-truth).cpu().numpy()}
