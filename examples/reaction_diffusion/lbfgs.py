"""Verified strong-Wolfe steps with persistent native L-BFGS state."""
import torch

from .physics import components, combine, scalar
from .integration import require


def new_lbfgs(model, cfg):
    # One outer call is at most ONE native internal iteration. State persists
    # across calls; max_eval does not multiply the requested iteration budget.
    return torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=1, max_eval=30,
                            history_size=cfg["lbfgs_history"], line_search_fn="strong_wolfe",
                            tolerance_grad=cfg["lbfgs_gradient_tolerance"], tolerance_change=0.0)


def finite_model(model):
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Nonfinite model")


def objective(model, optimizer, cfg, points, rules, stats, closure=False):
    optimizer.zero_grad(set_to_none=True)
    parts = components(model, points, rules, cfg["epsilon"], cfg["arm"] == "I")
    loss = combine(parts, cfg["arm"])
    require(bool(torch.isfinite(loss)), "Nonfinite objective")
    loss.backward()
    require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
            "Nonfinite or missing parameter gradient")
    stats["lbfgs_objective_evaluations"] += 1
    if closure:
        stats["lbfgs_closure_evaluations"] += 1
    return loss


def lbfgs_update(model, optimizer, cfg, points, rules, stats):
    """Verify actual accepted steps; a no-op is a stop/failure, never progress."""
    params = list(model.parameters())
    flatten_grad = lambda: torch.cat([p.grad.reshape(-1) for p in params]).detach().clone()
    f0 = scalar(objective(model, optimizer, cfg, points, rules, stats))
    g0 = flatten_grad()
    norm0 = scalar(g0.abs().max())
    if norm0 <= cfg["lbfgs_gradient_tolerance"]:
        return dict(stop_reason="gradient_tolerance", accepted=False, train_total=f0,
                    gradient_infinity_norm=norm0, native_iteration_delta=0)
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()
    state = optimizer.state[params[0]]
    n0 = int(state.get("n_iter", 0))
    calls0 = stats["lbfgs_closure_evaluations"]
    stats["lbfgs_outer_calls"] += 1
    optimizer.step(lambda: objective(model, optimizer, cfg, points, rules, stats, closure=True))
    state = optimizer.state[params[0]]
    delta = int(state.get("n_iter", 0)) - n0
    stats["lbfgs_iterations"] += delta
    stats["lbfgs_segment_iterations"] = int(state.get("n_iter", 0))
    require(delta == 1, "Expected exactly one native L-BFGS internal iteration")
    finite_model(model)
    f1 = scalar(objective(model, optimizer, cfg, points, rules, stats))
    g1 = flatten_grad()
    direction, step_size = state.get("d"), float(state.get("t", 0.0))
    require(direction is not None, "L-BFGS direction missing")
    step_norm = scalar((torch.nn.utils.parameters_to_vector(params).detach() - theta0).abs().max())
    slope0, slope1 = scalar(torch.dot(g0, direction)), scalar(torch.dot(g1, direction))
    slack = 1e-13 * max(1.0, abs(f0), abs(f1))
    armijo = f1 <= f0 + 1e-4 * step_size * slope0 + slack
    curvature = abs(slope1) <= 0.9 * abs(slope0) + slack
    row = dict(accepted=False, train_total=f1, function_before=f0, function_after=f1,
               native_iteration_delta=delta, segment_native_iterations=int(state["n_iter"]),
               step_size=step_size, actual_parameter_step_infinity_norm=step_norm,
               gradient_infinity_norm_before=norm0, gradient_infinity_norm=scalar(g1.abs().max()),
               directional_derivative_before=slope0, directional_derivative_after=slope1,
               armijo=bool(armijo), curvature=bool(curvature), verification_roundoff_slack=slack,
               line_search_closures=stats["lbfgs_closure_evaluations"] - calls0,
               relative_loss_change=abs(f1 - f0) / max(abs(f0), abs(f1), 1e-30))
    if step_norm == 0 or step_size <= 0:
        row["stop_reason"] = "stalled_no_parameter_update"
    elif slope0 >= 0 or not (armijo and curvature):
        row["stop_reason"] = "unverified_strong_wolfe_step"
    else:
        stats["lbfgs_accepted_updates"] += 1
        row.update(accepted=True, stop_reason=None)
    return row
