"""Trial function, quadrature rules and error measurements for Section 4.3."""
from __future__ import annotations
import hashlib
import math
import random
import numpy as np
import torch
from torch import nn



def setup(threads=2):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class TrialNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        width = 1
        for _ in range(4):
            layers.extend((nn.Linear(width, 64), nn.Tanh()))
            width = 64
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.uniform_(layer.bias, -.1, .1)

    def forward(self, x):
        return -x + (1 - x.square()) * self.net(x)


def make_model(seed, device="cpu"):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    # CPU construction ensures identical seed states on every GPU and epsilon.
    return TrialNet().double().to(device)


def tensor_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def rule(panels, order, device="cpu", stagger=False):
    """Composite Gauss-Legendre: positive weights summing to TWO.

    The staggered rule has half-width end panels and shifted internal breaks,
    so a shock placed on a training-panel boundary is not checked on that grid.
    """
    z, w = np.polynomial.legendre.leggauss(int(order))
    if stagger:
        edges = np.r_[-1., -1. + (np.arange(int(panels)) + .5) * 2 / panels, 1.]
    else:
        edges = np.linspace(-1., 1., int(panels) + 1)
    mid = .5 * (edges[1:] + edges[:-1])
    half = .5 * (edges[1:] - edges[:-1])
    x = (mid[:, None] + half[:, None] * z).reshape(-1, 1)
    weight = (half[:, None] * w).reshape(-1, 1)
    return (torch.tensor(x, device=device), torch.tensor(weight, device=device))


def rules_for(device):
    """Use the same composite rule at each viscosity and for both methods."""
    p, o = 1024, 8
    return dict(train=rule(p, o, device),
                refined=rule(2 * p, o, device, stagger=True),
                evaluate=rule(p, 2 * o, device),
                independent=rule(2 * p, 2 * o, device, stagger=True))


def rule_hash(rule_pair):
    return tensor_hash({"x": rule_pair[0], "w": rule_pair[1]})


def field(model, x):
    x = x.detach().requires_grad_(True)
    value = model(x)
    dx = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
    dxx = torch.autograd.grad(dx.sum(), x, create_graph=True)[0]
    return value, dx, dxx


def components(model, epsilon, quadrature):
    x, w = quadrature
    value, dx, dxx = field(model, x)
    residual = -epsilon * dxx + value * dx
    pde = (w * residual.square()).sum()
    integral = (w * value).sum()
    penalty = integral.square()
    return dict(pde=pde, integral=integral, penalty=penalty)


def loss(model, epsilon, method, quadrature):
    values = components(model, epsilon, quadrature)
    values["loss"] = values["pde"] + (values["penalty"] if method == "augmented" else 0)
    return values


def vector_grad(scalar, model):
    grads = torch.autograd.grad(scalar, tuple(model.parameters()), allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(model.parameters(), grads)]).detach()


def scalar_grad(model, epsilon, quadrature, component):
    values = components(model, epsilon, quadrature)
    scalar = values["pde"] + values["penalty"] if component == "augmented" else values[component]
    value = float(scalar.detach())
    gradient = vector_grad(scalar, model)
    return value, gradient


def compare(a, b, atol, rtol):
    if torch.is_tensor(a):
        error = float(torch.linalg.vector_norm(a - b))
        scale = max(float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b)))
    else:
        error, scale = abs(a - b), max(abs(a), abs(b))
    limit = atol + rtol * scale
    return dict(passed=math.isfinite(error) and math.isfinite(scale) and error <= limit,
                absolute_difference=error, scale=scale, threshold=limit,
                compared_values=([float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b))]
                                 if torch.is_tensor(a) else [a,b]))


def quadrature_qa(model, epsilon, rules):
    """Check values and all-parameter gradients of BOTH arms on every candidate.

    Integral gradients are checked before squaring, avoiding a false pass at a
    nearly zero mean. PDE and the unit-weight penalty are also checked separately.
    """
    result = {}
    for component in ("pde", "integral", "penalty", "augmented"):
        a, ga = scalar_grad(model, epsilon, rules["train"], component)
        b, gb = scalar_grad(model, epsilon, rules["refined"], component)
        result[component] = dict(value=compare(a, b, 1e-12, 1e-3),
                                 gradient=compare(ga, gb, 1e-12, 1e-3))
    return dict(passed=all(v["value"]["passed"] and v["gradient"]["passed"] for v in result.values()),
                checks=result, train_rule_hash=rule_hash(rules["train"]),
                refined_rule_hash=rule_hash(rules["refined"]))


def exact_amplitude(epsilon):
    """Unique A>0 solving A*tanh(A/(2 epsilon))=1, bracketed safely."""
    lo, hi = 1., max(2., 2. * math.sqrt(epsilon))
    while hi * math.tanh(hi / (2 * epsilon)) < 1.:
        hi *= 2
    for _ in range(100):
        mid = .5 * (lo + hi)
        if mid * math.tanh(mid / (2 * epsilon)) < 1.:
            lo = mid
        else:
            hi = mid
    return .5 * (lo + hi)


def exact(x, epsilon):
    a = exact_amplitude(epsilon)
    value = -a * torch.tanh(a * x / (2 * epsilon))
    derivative = -(a * a / (2 * epsilon)) * (1 - torch.tanh(a * x / (2 * epsilon)).square())
    return value, derivative


def metric_on_rule(model, epsilon, quadrature, chunk=2048):
    x, w = quadrature
    totals = dict(l2_squared=0., truth_l2_squared=0., h1_seminorm_squared=0., pde=0.,
                  integral=0., prediction_squared=0.)
    minimum, maximum, maximum_dx = math.inf, -math.inf, -math.inf
    for start in range(0, len(x), chunk):
        xx, ww = x[start:start+chunk], w[start:start+chunk]
        prediction, dx, dxx = field(model, xx)
        target, target_dx = exact(xx, epsilon)
        residual = -epsilon * dxx + prediction * dx
        items = dict(l2_squared=(prediction-target).square(), truth_l2_squared=target.square(),
                     h1_seminorm_squared=(dx-target_dx).square(), pde=residual.square(),
                     integral=prediction, prediction_squared=prediction.square())
        for key, value in items.items():
            totals[key] += float((ww * value).sum().detach())
        minimum=min(minimum,float(prediction.min().detach()))
        maximum=max(maximum,float(prediction.max().detach()))
        maximum_dx=max(maximum_dx,float(dx.max().detach()))
    totals["mean_error_squared"] = totals["integral"] ** 2 / 2
    totals["mean_zero_error_squared"] = max(0., totals["l2_squared"]-totals["mean_error_squared"])
    totals["penalty"] = totals["integral"] ** 2
    totals["standard_loss"] = totals["pde"]
    totals["augmented_loss"] = totals["pde"] + totals["penalty"]
    totals["relative_l2"] = math.sqrt(totals["l2_squared"] / totals["truth_l2_squared"])
    totals["h1_squared"] = totals["l2_squared"] + totals["h1_seminorm_squared"]
    endpoints=torch.tensor([[-1.],[1.]],device=x.device)
    totals["boundary_max_error"]=float((model(endpoints).flatten()-torch.tensor([1.,-1.],device=x.device)).abs().max().detach())
    totals.update(prediction_min=minimum,prediction_max=maximum,max_positive_derivative=max(0.,maximum_dx))
    return totals


def evaluate(model, epsilon, method, rules, independent=True):
    metrics = metric_on_rule(model, epsilon, rules["evaluate"])
    audit = {}
    if independent:
        reference = metric_on_rule(model, epsilon, rules["independent"])
        # The derivative error is diagnostic only; include it in numerical QA.
        for key in ("l2_squared", "truth_l2_squared", "h1_seminorm_squared", "pde", "integral", "penalty"):
            audit[key] = compare(metrics[key], reference[key], 1e-12, 1e-3)
    metrics["own_loss"] = metrics["standard_loss" if method == "standard" else "augmented_loss"]
    metrics["evaluation_qa"] = dict(passed=all(row["passed"] for row in audit.values()), checks=audit)
    return metrics
