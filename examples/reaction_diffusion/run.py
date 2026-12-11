"""Run the reaction–diffusion experiment in Section 4.4 from its seeded weights."""

import hashlib
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.cli import methods, parse_args, run_directory
from common.sampling import sobol_batches
from common.training import cosine_lr
from . import integration, lbfgs, physics


SETTINGS = {
    "width": 64, "hidden_layers": 4,
    "adam_steps": 200_000, "lr_start": 1e-3, "lr_end": 1e-8,
    "lbfgs_iterations": 10_000, "lbfgs_history": 50, "lbfgs_gradient_tolerance": 1e-10,
    "residual_points": 1024, "resample_every": 100, "ic_order": 64,
    "moment_time_order": 128, "moment_space_order": 32, "eval_time_batch": 8,
}


def array_hash(arrays):
    digest = hashlib.sha256()
    for key, array in sorted(arrays.items()):
        data = np.ascontiguousarray(array)
        digest.update(key.encode())
        digest.update(str(data.shape).encode())
        digest.update(str(data.dtype).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def initialize(cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.device(cfg["device"]).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = physics.build_model(cfg)
    batches = cfg["adam_steps"] // cfg["resample_every"] + 1
    points = sobol_batches(seed, 2, batches, cfg["residual_points"])
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    identity = {
        "initial_weights_hash": array_hash(weights),
        "residual_stream_hash": array_hash({"residual_blocks": points.numpy()}),
        "lbfgs_fixed_points_hash": array_hash({"residual_points": points[-1].numpy()}),
    }
    expected = json.loads(Path(__file__).with_name("seeds.json").read_text())[str(seed)]
    if identity != expected:
        raise RuntimeError(f"Seeded weights or Sobol stream differ from the paper for seed {seed}: {identity}")
    return model, points.to(cfg["device"]), identity


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(cfg, directory):
    model, points, identity = initialize(cfg)
    write_json(directory / "config.json", {**cfg, **identity})
    adam = torch.optim.Adam(model.parameters(), lr=cfg["lr_start"], weight_decay=0)
    optimizer = None
    rule_index = 0
    rules = physics.training_rules(cfg)
    stats = {
        "lbfgs_accepted_updates": 0, "lbfgs_iterations": 0, "lbfgs_outer_calls": 0,
        "lbfgs_closure_evaluations": 0, "lbfgs_objective_evaluations": 0,
    }

    history = []

    def check_mean_rule():
        nonlocal rules, rule_index, optimizer
        next_index, _ = integration.moment_check(model, cfg, rule_index)
        if next_index == rule_index:
            return False
        rule_index = next_index
        nt, nx = integration.MOMENT_RULES[rule_index]
        rules = physics.training_rules({**cfg, "moment_time_order": nt, "moment_space_order": nx})
        if optimizer is not None:
            optimizer = lbfgs.new_lbfgs(model, cfg)
        return True

    def record(phase, step):
        check_mean_rule()
        value, rule = integration.history_evaluation(model, cfg)
        update = step if phase == "adam" else cfg["adam_steps"] + step
        row = {
            "phase": phase, "step": step, "updates": update,
            "loss": value["arm_eval_loss"], "relative_l2": value["relative_error_l2"],
            "error": value["error_l2"], "evaluation_rule": rule,
            "mean_training_rule": integration.MOMENT_RULES[rule_index] if cfg["arm"] == "I" else None,
        }
        if history and history[-1]["updates"] == update:
            history[-1] = row
        else:
            history.append(row)
        with (directory / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f'{cfg["method"]} T={cfg["terminal_time"]:g}, {phase} {step}: '
              f'loss={row["loss"]:.6g}, relative L2={row["relative_l2"]:.6g}', flush=True)

    record("adam", 0)
    for k in range(cfg["adam_steps"]):
        rate = cosine_lr(k, cfg["adam_steps"], cfg["lr_start"], cfg["lr_end"])
        for group in adam.param_groups:
            group["lr"] = rate
        adam.zero_grad(set_to_none=True)
        parts = physics.components(model, points[k // cfg["resample_every"]], rules,
                                   cfg["epsilon"], cfg["arm"] == "I")
        loss = physics.combine(parts, cfg["arm"])
        loss.backward()
        adam.step()
        if (k + 1) % 1000 == 0:
            record("adam", k + 1)

    optimizer = lbfgs.new_lbfgs(model, cfg)
    record("lbfgs", 0)
    reason = "iteration_cap"
    while stats["lbfgs_accepted_updates"] < cfg["lbfgs_iterations"]:
        row = lbfgs.lbfgs_update(model, optimizer, cfg, points[-1], rules, stats)
        if row["stop_reason"] == "gradient_tolerance":
            if check_mean_rule():
                continue
            reason = "gradient_tolerance"
            break
        if not row["accepted"]:
            raise RuntimeError(f'L-BFGS step failed: {row["stop_reason"]}')
        step = stats["lbfgs_accepted_updates"]
        if step in (25, 50, 100, 200, 500) or step % 1000 == 0:
            record("lbfgs", step)

    final = integration.final_evaluation(model, cfg)
    last_step = stats["lbfgs_accepted_updates"]
    endpoint = {
        "phase": "lbfgs", "step": last_step, "updates": cfg["adam_steps"] + last_step,
        "loss": final["arm_eval_loss"], "relative_l2": final["relative_error_l2"],
        "error": final["error_l2"], "evaluation_rule": [final["eval_time_order"], final["eval_space_order"]],
        "mean_training_rule": integration.MOMENT_RULES[rule_index] if cfg["arm"] == "I" else None,
    }
    if history[-1]["updates"] == endpoint["updates"]:
        history[-1] = endpoint
    else:
        history.append(endpoint)
    with (directory / "history.jsonl").open("w", encoding="utf-8") as stream:
        for row in history:
            row["error_squared_over_loss"] = row["error"] ** 2 / row["loss"]
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = {
        "max_error_squared_over_loss": max(row["error_squared_over_loss"] for row in history),
        "example": "reaction_diffusion", "time": cfg["terminal_time"], "seed": cfg["seed"],
        "method": cfg["method"], "adam_steps": cfg["adam_steps"], **stats, "stop_reason": reason,
        "loss": final["arm_eval_loss"], "relative_l2": final["relative_error_l2"],
        "error": final["error_l2"], "pde_loss": final["eval_pde"],
        "initial_loss": final["eval_ic"], "mean_loss": final["eval_integral"],
        "mean_error": final["mean_error_l2"],
        "reference_norm_quadrature": final["reference_norm_quadrature"],
        "reference_l2_squared": final["reference_l2_squared"],
        "evaluation_rule": [final["eval_time_order"], final["eval_space_order"]], **identity,
    }
    torch.save(model.state_dict(), directory / "weights.pt")
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    args = parse_args(__doc__, "time", (4, 8, 16))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for method in methods(args.method):
        directory = run_directory(args.output, "reaction_diffusion", args.time, args.seed, method)
        cfg = {
            **SETTINGS, "terminal_time": args.time, "epsilon": 1 / args.time,
            "method": method, "arm": "I" if method == "augmented" else "S",
            "seed": args.seed, "device": args.device,
        }
        train(cfg, directory)


if __name__ == "__main__":
    main()

