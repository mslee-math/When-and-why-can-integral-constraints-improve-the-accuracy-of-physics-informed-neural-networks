import math

import torch


def comparison(a, b, atol=1e-12, rtol=1e-3):
    a, b = float(a), float(b)
    finite = math.isfinite(a) and math.isfinite(b)
    difference = abs(a - b) if finite else None
    threshold = atol + rtol * max(abs(a), abs(b)) if finite else None
    return dict(passed=bool(finite and difference <= threshold), coarse=a if math.isfinite(a) else None,
                fine=b if math.isfinite(b) else None, absolute_difference=difference,
                tolerance=threshold, atol=atol, rtol=rtol)


def quadrature_qa(model, problem, parameter, device, dtype, rule_config=None,
                  atol=1e-12, rtol=1e-3):
    """Compare actual loss values AND complete model-parameter gradients.

    PDE refinement is checked as well as the added integral. Both arms use
    this same diagnostic. This is internal implementation QA, not a theorem
    about finite sampling or optimizer convergence. Parameter .grad fields
    are not modified (autograd.grad only).
    """
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    levels = {}
    for level in ("train", "fine"):
        rules = problem.build_rules(device, dtype, rule_config, level=level)
        terms = problem.loss_terms(model, float(parameter), rules, need_constraint=True)
        level_data = {}
        keys = ("pde", "integral")
        for index, key in enumerate(keys):
            value = terms[key]
            if parameters:
                derivatives = torch.autograd.grad(value, parameters, retain_graph=index < len(keys) - 1,
                                                  allow_unused=True)
                gradient = torch.cat([(torch.zeros_like(p) if d is None else d).detach().reshape(-1)
                                      for p, d in zip(parameters, derivatives)])
                gradient = gradient.cpu()
            else:
                gradient = torch.empty(0, dtype=torch.float64)
            level_data[key] = (float(value.detach()), gradient)
        levels[level] = level_data
        del terms, rules
    report = dict(passed=True, problem=problem.NAME, parameter=float(parameter),
                  atol=atol, rtol=rtol, gradient_comparison="full flattened parameter vector L2",
                  rule_config=rule_config or dict(problem.DEFAULT_RULE_CONFIG), components={})
    for key in ("pde", "integral"):
        va, ga = levels["train"][key]
        vb, gb = levels["fine"][key]
        value_record = comparison(va, vb, atol, rtol)
        na, nb = float(torch.linalg.vector_norm(ga)), float(torch.linalg.vector_norm(gb))
        diff = float(torch.linalg.vector_norm(ga - gb))
        finite = all(math.isfinite(v) for v in (na, nb, diff))
        threshold = atol + rtol * max(na, nb) if finite else None
        gradient_record = dict(passed=bool(finite and diff <= threshold),
                               coarse_norm=na if math.isfinite(na) else None,
                               fine_norm=nb if math.isfinite(nb) else None,
                               difference_norm=diff if math.isfinite(diff) else None,
                               tolerance=threshold, parameter_count=int(ga.numel()))
        report["components"][key] = dict(value=value_record, gradient=gradient_record)
        report["passed"] &= value_record["passed"] and gradient_record["passed"]
    return report


def evaluation_refinement_qa(model, problem, parameter, device, dtype, rule_config=None,
                             atol=1e-12, rtol=1e-3):
    cfg = dict(problem.DEFAULT_RULE_CONFIG)
    cfg.update(rule_config or {})
    fine = dict(cfg)
    fine["evaluation_points"] = 2 * int(cfg["evaluation_points"]) - 1
    a = problem.evaluate(model, parameter, device, dtype, cfg)
    b = problem.evaluate(model, parameter, device, dtype, fine)
    checks = {}
    for key in sorted(a.keys() & b.keys()):
        # Grid maxima and grid counts are different observables after refinement.
        if any(token in key for token in ("linf", "eval_", "points", "seconds", "count")):
            continue
        if isinstance(a[key], (int, float)) and isinstance(b[key], (int, float)):
            checks[key] = comparison(a[key], b[key], atol, rtol)
    return dict(passed=bool(checks) and all(v["passed"] for v in checks.values()),
                coarse_config=cfg, fine_config=fine, checks=checks,
                coarse_metrics=a, fine_metrics=b)
