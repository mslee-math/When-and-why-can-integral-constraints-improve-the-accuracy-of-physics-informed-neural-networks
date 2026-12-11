"""Train the PINNs in Section 4.2 using the paper's 2,000 L-BFGS calls."""
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from common.cli import methods, parse_args, run_directory
from . import problem
from .quadrature import evaluation_refinement_qa, quadrature_qa


class TrialNet(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = (1, 48, 48, 48, 1)
        layers = []
        for i, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(inputs, outputs))
            if i < len(sizes) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        # The archived initialization creates all layers before resetting their weights.
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return problem.boundary_factor(x) * self.net(problem.input_transform(x))


def train(epsilon, seed, method, output, device):
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = TrialNet().to(device)
    rules = problem.build_rules(device, torch.float64)
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=1, max_eval=25, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe",
    )
    augmented = method == "augmented"
    closure_count = 0

    def closure():
        nonlocal closure_count
        optimizer.zero_grad(set_to_none=True)
        terms = problem.loss_terms(model, epsilon, rules, augmented)
        loss = terms["pde"] + (terms["integral"] if augmented else 0.0)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite Helmholtz training objective or gradient")
        closure_count += 1
        return loss

    with (output / "history.jsonl").open("w", encoding="utf-8") as history:
        for call in range(2001):
            if call:
                optimizer.step(closure)
            if call in (0, 2, 10) or call % 50 == 0:
                qa = quadrature_qa(model, problem, epsilon, device, torch.float64)
                if not qa["passed"]:
                    raise ValueError(f"Quadrature refinement failed at call {call}: {qa}")
            if call in (0, 500, 1000, 2000):
                qa = evaluation_refinement_qa(model, problem, epsilon, device, torch.float64)
                if not qa["passed"]:
                    raise ValueError(f"Evaluation refinement failed at call {call}: {qa}")
            if call in (0, 1, 2) or call % 10 == 0:
                metrics = problem.evaluate(model, epsilon, device, torch.float64)
                metrics["loss"] = metrics["pde_eval"] + (metrics["integral_eval"] if augmented else 0.0)
                row = dict(lbfgs_calls=call, closure_count=closure_count, **metrics)
                history.write(json.dumps(row, allow_nan=False) + "\n")
                history.flush()

    np.savez_compressed(output / "profile.npz", **problem.field_snapshot(model, epsilon, device, torch.float64))
    torch.save(model.state_dict(), output / "model.pt")
    result = dict(example="helmholtz", epsilon=epsilon, seed=seed, method=method,
                  adam_updates=0, **row)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    args = parse_args(__doc__, "epsilon", (1.0, 0.1, 0.01, 0.001))
    for method in methods(args.method):
        output = run_directory(args.output, "helmholtz", args.epsilon, args.seed, method)
        train(args.epsilon, args.seed, method, output, args.device)


if __name__ == "__main__":
    main()
