"""Train the nonlinear Neumann PINNs in Section 4.1."""
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from common.cli import methods, parse_args, run_directory
from common.sampling import sobol_batches
from common.training import cosine_lr
from .problem import TrialNet, derivative, evaluate, gauss, training_loss


def checked_metrics(model, rules, epsilon, augmented):
    coarse, fine = [evaluate(model, rule, epsilon, augmented) for rule in rules]
    for key in ("eval_pde", "eval_integral", "error_h1"):
        reference = abs(fine[key])
        tolerance = 1e-3 * reference if reference >= 1e-12 else 1e-12
        if abs(coarse[key] - fine[key]) > tolerance:
            raise ValueError(f"Independent quadrature did not resolve {key}: {coarse[key]}, {fine[key]}")
    return coarse


def train(epsilon, seed, method, output, device):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = TrialNet().to(device)
    # The original initial derivative check restored weights from a flat vector.
    params = list(model.parameters())
    torch.nn.utils.vector_to_parameters(parameters_to_vector(params).detach().clone(), params)
    batches = sobol_batches(seed, 1, 101, 512).to(device)
    moment_rule = gauss(128, device)
    eval_rules = [gauss(order, device) for order in (512, 1024)]
    augmented = method == "augmented"
    adam_steps = 10000
    lbfgs_cap = 10000
    gradient_tolerance = 1e-10
    closure_count = 0

    def backward(points, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, points, moment_rule, epsilon, augmented)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("Nonfinite Neumann training objective or gradient")
        return loss

    def gradients():
        return torch.cat([p.grad.reshape(-1) for p in params]).detach()

    with (output / "history.jsonl").open("w", encoding="utf-8") as history:
        def record(phase, adam_updates, lbfgs_updates):
            metrics = checked_metrics(model, eval_rules, epsilon, augmented)
            row = dict(phase=phase, adam_updates=adam_updates, lbfgs_updates=lbfgs_updates,
                       lbfgs_closures=closure_count, **metrics)
            history.write(json.dumps(row, allow_nan=False) + "\n")
            history.flush()
            return row

        record("initial", 0, 0)
        adam = torch.optim.Adam(params, lr=1e-3, weight_decay=0)
        for k in range(adam_steps):
            adam.param_groups[0]["lr"] = cosine_lr(k, adam_steps, 1e-3, 1e-4)
            backward(batches[k // 100], adam)
            adam.step()
            if k + 1 in (100, 300, 1000, 2000, 3000, 5000, 10000):
                record("adam", k + 1, 0)

        record("lbfgs_entry", adam_steps, 0)
        optimizer = torch.optim.LBFGS(
            params, lr=1.0, max_iter=1, max_eval=30, history_size=50,
            tolerance_grad=gradient_tolerance, tolerance_change=0.0, line_search_fn="strong_wolfe",
        )
        fixed = batches[-1]

        def closure():
            nonlocal closure_count
            closure_count += 1
            return backward(fixed, optimizer)

        lbfgs_updates = 0
        stop = "iteration_cap"
        for _ in range(lbfgs_cap):
            before_loss = float(backward(fixed, optimizer).detach())
            before_gradient = gradients()
            if float(before_gradient.abs().max()) <= gradient_tolerance:
                stop = "gradient_tolerance"
                break
            before_weights = parameters_to_vector(params).detach()
            optimizer.step(closure)
            after_loss = float(backward(fixed, optimizer).detach())
            after_gradient = gradients()
            state = optimizer.state[params[0]]
            direction, step = state["d"], float(state["t"])
            slope_before = float(torch.dot(before_gradient, direction))
            slope_after = float(torch.dot(after_gradient, direction))
            slack = 1e-13 * max(1.0, abs(before_loss), abs(after_loss))
            armijo = after_loss <= before_loss + 1e-4 * step * slope_before + slack
            curvature = abs(slope_after) <= 0.9 * abs(slope_before) + slack
            if step <= 0 or torch.equal(before_weights, parameters_to_vector(params).detach()):
                raise RuntimeError("L-BFGS returned a zero step above gradient tolerance")
            if slope_before >= 0 or not (armijo and curvature):
                raise RuntimeError("L-BFGS step failed the strong Wolfe check")
            lbfgs_updates += 1
            if lbfgs_updates in (25, 50, 100, 200, 500, lbfgs_cap):
                record("lbfgs", adam_steps, lbfgs_updates)
        row = record("final", adam_steps, lbfgs_updates)

    x = torch.linspace(0.0, 1.0, 1001, device=device).reshape(-1, 1).requires_grad_(True)
    prediction = model(x)
    fields = dict(x=x, prediction=prediction, derivative=derivative(prediction, x),
                  exact=1 + torch.cos(math.pi * x))
    np.savez_compressed(output / "profile.npz", **{k: v.detach().cpu().numpy() for k, v in fields.items()})
    torch.save(model.state_dict(), output / "model.pt")
    result = dict(example="neumann", epsilon=epsilon, seed=seed, method=method, stop=stop, **row)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    args = parse_args(__doc__, "epsilon", (1.0, 0.1, 0.01, 0.001))
    for method in methods(args.method):
        output = run_directory(args.output, "neumann", args.epsilon, args.seed, method)
        train(args.epsilon, args.seed, method, output, args.device)


if __name__ == "__main__":
    main()
