"""Reproduce the stationary Burgers results in Section 4.3."""

import json
import os
from pathlib import Path

# Set before importing torch or creating a CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.cli import methods, parse_args, run_directory
from common.training import cosine_lr
from . import equation

ADAM_UPDATES = 50_000
LBFGS_UPDATES = 10_000
GRADIENT_TOLERANCE = 1e-10


def backward(model, optimizer, epsilon, method, nodes):
    optimizer.zero_grad(set_to_none=True)
    objective = equation.loss(model, epsilon, method, nodes)["loss"]
    objective.backward()
    return objective


def lbfgs_update(model, optimizer, epsilon, method, nodes):
    """Make one native step, checking the gradient and strong Wolfe conditions."""
    params = list(model.parameters())

    def closure():
        return backward(model, optimizer, epsilon, method, nodes)

    def gradient():
        return torch.cat([param.grad.reshape(-1) for param in params]).detach()

    before = float(closure().detach())
    initial_grad = gradient()
    if float(initial_grad.abs().max()) <= GRADIENT_TOLERANCE:
        return False
    previous = torch.nn.utils.parameters_to_vector(params).detach()
    state = optimizer.state[params[0]]
    count = state.get("n_iter", 0)
    optimizer.step(closure)
    after = float(closure().detach())
    step = float(state["t"])
    slope_before = float(torch.dot(initial_grad, state["d"]))
    slope_after = float(torch.dot(gradient(), state["d"]))
    slack = 1e-13 * max(1., abs(before), abs(after))
    sufficient_decrease = after <= before + 1e-4 * step * slope_before + slack
    curvature = abs(slope_after) <= 0.9 * abs(slope_before) + slack
    delta = torch.nn.utils.parameters_to_vector(params).detach() - previous
    if (state["n_iter"] != count + 1 or step <= 0. or not bool(delta.abs().max() > 0.)
            or slope_before >= 0. or not sufficient_decrease or not curvature):
        raise RuntimeError("L-BFGS step failed the recorded strong Wolfe checks")
    return True


def run(epsilon, seed, method, device, directory):
    model = equation.make_model(seed, device)
    rules = equation.rules_for(device)
    expected = json.loads(Path(__file__).with_name("paper_inputs.json").read_text())
    initial_hash = equation.tensor_hash(model.state_dict())
    nodes_hash = equation.rule_hash(rules["train"])
    configuration = dict(epsilon=epsilon, seed=seed, method=method, device=str(device),
                         dtype="float64", hidden_widths=[64] * 4, panels=1024, order=8,
                         adam_updates=ADAM_UPDATES, lbfgs_cap=LBFGS_UPDATES,
                         initial_model_hash=initial_hash, training_rule_hash=nodes_hash,
                         paper_initial_hash=expected["initial_model_hashes"].get(str(seed)),
                         paper_training_rule_hash=expected["train_rule_hash"])
    (directory / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")

    def check_training_rule():
        checks = equation.quadrature_qa(model, epsilon, rules)
        if not checks["passed"]:
            raise RuntimeError(f"Training quadrature or gradient check failed: {checks}")

    def record(label, adam_count, lbfgs_count):
        check_training_rule()
        metrics = equation.evaluate(model, epsilon, method, rules)
        if not metrics["evaluation_qa"]["passed"]:
            raise RuntimeError(f"Independent quadrature check failed: {metrics['evaluation_qa']}")
        row = dict(checkpoint=label, adam_steps=adam_count, lbfgs_steps=lbfgs_count, **metrics)
        with (directory / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{method} {label}  loss={row['own_loss']:.6e}  rel_L2={row['relative_l2']:.6e}",
              flush=True)
        return metrics

    adam = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(.9, .999),
                            eps=1e-8, weight_decay=0.)
    record("initial", 0, 0)
    for index in range(ADAM_UPDATES):
        adam.param_groups[0]["lr"] = cosine_lr(index, ADAM_UPDATES, 1e-3, 1e-5)
        loss = backward(model, adam, epsilon, method, rules["train"])
        adam.step()
        if index + 1 in (100, 200):
            check_training_rule()
            print(f"{method} Adam {index + 1}  loss={float(loss.detach()):.6e}", flush=True)
        if (index + 1) % 1000 == 0:
            record(f"adam_{index + 1}", index + 1, 0)

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1, max_eval=30,
                              history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=GRADIENT_TOLERANCE, tolerance_change=0.)
    record("lbfgs_entry", ADAM_UPDATES, 0)
    accepted = 0
    stop = "iteration_cap"
    while accepted < LBFGS_UPDATES:
        if not lbfgs_update(model, lbfgs, epsilon, method, rules["train"]):
            stop = "gradient_tolerance"
            break
        accepted += 1
        if accepted in (25, 50, 100, 200, 500) or accepted % 1000 == 0:
            record(f"lbfgs_{accepted}", ADAM_UPDATES, accepted)

    metrics = record("endpoint", ADAM_UPDATES, accepted)
    xx = torch.linspace(-1., 1., 16385, device=device).reshape(-1, 1)
    with torch.no_grad():
        prediction = torch.cat([model(block).cpu() for block in xx.split(2048)])
        truth = equation.exact(xx, epsilon)[0].cpu()
    np.savez_compressed(directory / "profile.npz", x=xx.cpu().numpy(),
                        prediction=prediction.numpy(), exact=truth.numpy())
    torch.save(model.state_dict(), directory / "model.pt")
    result = dict(epsilon=epsilon, seed=seed, method=method, adam_steps=ADAM_UPDATES,
                  lbfgs_steps=accepted, stop_reason=stop, loss=metrics["own_loss"], **metrics)
    (directory / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    args = parse_args(__doc__, "--epsilon", [1., 0.1, 0.01])
    equation.setup(threads=2)
    torch.set_num_interop_threads(1)
    for method in methods(args.method):
        directory = run_directory(args.output, "burgers", args.epsilon, args.seed, method)
        run(args.epsilon, args.seed, method, args.device, directory)


if __name__ == "__main__":
    main()

