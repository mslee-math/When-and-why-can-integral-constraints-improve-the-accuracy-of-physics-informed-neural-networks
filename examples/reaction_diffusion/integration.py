"""Quadrature for the mean penalty, the checkpoint history and the final errors."""
import math

import numpy as np
import torch

from .physics import (derivative, field, gauss, initial_data, mean_target, reference,
                      reference_norm2, scalar, tensor_grid)


MOMENT_RULES = [(128,32),(256,64),(512,128),(1024,256),(2048,512)]


EVAL_RULES = [(128,64),(256,128),(512,256),(1024,512)]


def moment_value_gradient(model, cfg, nt, nx, batch=8):
    """Same weighted mean formula as components, with bounded graph size."""
    tn, tw = gauss(nt); xn, xw = gauss(nx)
    params = list(model.parameters())
    gradients = [torch.zeros_like(p) for p in params]
    total = 0.
    wx = torch.as_tensor(xw, device=cfg['device'])
    for start in range(0, nt, batch):
        ts = tn[start:start + batch]
        nodes = tensor_grid(ts, xn, cfg['device'])
        v = model(nodes).reshape(len(ts), nx)
        target = mean_target(nodes.reshape(len(ts), nx, 2)[:, 0, 0], cfg['epsilon'])
        weights = torch.as_tensor(tw[start:start + batch], device=cfg['device'])
        value = torch.sum(weights * (v @ wx - target)**2)
        gg = torch.autograd.grad(value, params)
        for dst, src in zip(gradients, gg):
            dst.add_(src.detach())
        total += scalar(value)
    return total, torch.cat([g.reshape(-1) for g in gradients]).detach().cpu().numpy()


def compare_moment(coarse, fine):
    c, cg = coarse; f, fg = fine
    scalar_change = abs(c - f)
    gradient_change = float(np.linalg.norm(cg - fg))
    fine_norm = float(np.linalg.norm(fg))
    return dict(value_coarse=c, value_fine=f, value_absolute_change=scalar_change,
        value_threshold=1e-12 + 1e-3 * abs(f),
        value_passed=scalar_change <= 1e-12 + 1e-3 * abs(f),
        gradient_l2_change=gradient_change, fine_gradient_l2_norm=fine_norm,
        gradient_max_change=float(np.max(np.abs(cg - fg))),
        gradient_relative_l2_change=gradient_change / max(fine_norm, 1e-300),
        gradient_threshold=1e-12 + 1e-3 * fine_norm,
        gradient_passed=gradient_change <= 1e-12 + 1e-3 * fine_norm,
        passed=scalar_change <= 1e-12 + 1e-3 * abs(f)
            and gradient_change <= 1e-12 + 1e-3 * fine_norm)


def moment_check(model,cfg,index):
    records=[]
    if cfg['arm']=='S':return index,records
    coarse=moment_value_gradient(model,cfg,*MOMENT_RULES[index])
    while index<len(MOMENT_RULES)-1:
        fine=moment_value_gradient(model,cfg,*MOMENT_RULES[index+1])
        comparison=compare_moment(coarse,fine)
        records.append(dict(coarse_rule=MOMENT_RULES[index],fine_rule=MOMENT_RULES[index+1],**comparison))
        if comparison['passed']:return index,records
        index+=1;coarse=fine
    raise RuntimeError('Training mean value/gradient integration unresolved at maximum rule: '+str(records))


def metrics_from_arrays(a, epsilon, arm):
    wt, wx = a['tau_w'],a['x_w']
    w = wt[:,None]*wx[None,:]
    err = a['v']-a['exact']
    target = 1+.5*np.sin(a['tau']/epsilon)
    target_tau = .5/epsilon*np.cos(a['tau']/epsilon)
    mean = a['v']@wx-target
    mean_error = err@wx
    pde = float(np.sum(w*a['r']**2))
    ic = float(wx@a['ic_error']**2)
    moment = float(wt@mean**2)
    raw = float(wt@(np.exp(-a['tau']/epsilon)*mean**2))
    e2 = float(np.sum(w*err**2))
    mean_e2 = float(wt@mean_error**2)
    zero_e2 = float(np.sum(w*(err-mean_error[:,None])**2))
    mean_r = a['r']@wx
    mean_vtau = a['vtau']@wx
    # meanR=epsilon*D_tau-D/2-boundary flux/pi^2, D=meanV-target.
    balance = mean_r-(epsilon*(mean_vtau-target_tau)-.5*mean)+(a['boundary_vx'][:,1]-a['boundary_vx'][:,0])/math.pi**2
    mean0 = float(wx@a['ic_error'])
    iczero = float(wx@(a['ic_error']-mean0)**2)
    rzero = float(np.sum(w*(a['r']-mean_r[:,None])**2))
    std = pde+ic
    out = dict(eval_pde=pde,eval_ic=ic,eval_integral=moment,
        eval_raw_integral=raw,eval_std=std,eval_aug=std+moment,
        eval_raw_total=std+raw,eval_pde_reweighted=pde/epsilon+ic,
        error_l2=math.sqrt(max(0,e2)),error_primary=math.sqrt(max(0,e2)),error_l2_squared=e2,
        relative_error_l2=math.sqrt(max(0,e2)/reference_norm2(epsilon)),
        relative_error_primary=math.sqrt(max(0,e2)/reference_norm2(epsilon)),
        mean_error_l2=math.sqrt(max(0,mean_e2)),mean_error_squared=mean_e2,
        fluctuation_error=math.sqrt(max(0,zero_e2)),fluctuation_error_squared=zero_e2,
        reference_l2_squared=reference_norm2(epsilon),reference_norm_quadrature=float(np.sum(w*a['exact']**2)),
        mean_error_max=float(np.max(np.abs(mean_error))),
        error_decomposition_defect=e2-mean_e2-zero_e2,
        mass_error_identity_defect=moment-mean_e2,
        mean_residual_balance_max_defect=float(np.max(np.abs(balance))),
        neumann_max_defect=float(np.max(np.abs(a['boundary_vx']))),
        refined_uniform_bound=2*epsilon*(-math.expm1(-.5/epsilon))*iczero+4*rzero+moment,
        solution_range=[float(a['v'].min()),float(a['v'].max())],
        eval_time_order=len(wt),eval_space_order=len(wx))
    out['arm_eval_loss'] = out['eval_std' if arm=='S' else 'eval_aug']
    for key,label in [('eval_std','std'),('eval_aug','aug'),('eval_raw_total','raw'),('eval_pde_reweighted','pde_reweighted')]:
        out['error_squared_over_'+label] = e2/out[key] if out[key]>1e-280 else None
    return out


def evaluate_nodes(model,cfg,tn,tw,xn,xw,save_path=None):
    eps=cfg['epsilon']
    arrays=dict(tau=tn,tau_w=tw,x=xn,x_w=xw)
    chunks={k:[] for k in ['v','vtau','vx','vxx','r','exact','boundary_vx']}
    to_np=lambda z:z.detach().cpu().numpy()
    for start in range(0,len(tn),cfg['eval_time_batch']):
        times=tn[start:start+cfg['eval_time_batch']]
        tx,v,dv,vxx,r=field(model,tensor_grid(times,xn,cfg['device']),eps)
        vals=dict(v=v,vtau=dv[:,0:1],vx=dv[:,1:2],vxx=vxx,r=r,exact=reference(tx,eps))
        for key,val in vals.items():chunks[key].append(to_np(val).reshape(len(times),len(xn)))
        bx=tensor_grid(times,np.array([0.,1.]),cfg['device']).requires_grad_(True)
        chunks['boundary_vx'].append(to_np(derivative(model(bx),bx)[:,1]).reshape(len(times),2))
    arrays.update({k:np.concatenate(v,axis=0) for k,v in chunks.items()})
    with torch.no_grad():
        itx=tensor_grid(np.array([0.]),xn,cfg['device'])
        arrays['ic_v']=to_np(model(itx)).ravel()
        arrays['ic_target']=to_np(initial_data(itx[:,1:2])).ravel()
        arrays['ic_error']=arrays['ic_v']-arrays['ic_target']
    arrays['mean_target']=1+.5*np.sin(tn/eps)
    arrays['mean_prediction']=arrays['v']@xw
    arrays['mean_error']=arrays['mean_prediction']-arrays['mean_target']
    arrays['time_error_l2_squared']=np.sum((arrays['v']-arrays['exact'])**2*xw[None,:],axis=1)
    result=metrics_from_arrays(arrays,eps,cfg['arm'])
    if save_path:np.savez(save_path,**arrays)
    return result


def evaluate(model,cfg,nt,nx,save_path=None):
    tn,tw=gauss(nt);xn,xw=gauss(nx)
    return evaluate_nodes(model,cfg,tn,tw,xn,xw,save_path)


QUADRATURE_KEYS = ['eval_pde','eval_ic','eval_integral','eval_raw_integral',
    'eval_std','eval_aug','eval_raw_total','eval_pde_reweighted','error_l2',
    'error_l2_squared','relative_error_l2','mean_error_l2','mean_error_squared',
    'fluctuation_error','fluctuation_error_squared','reference_norm_quadrature','refined_uniform_bound']


def quadrature_comparison(coarse, fine):
    changes = {key:abs(coarse[key]-fine[key]) for key in QUADRATURE_KEYS}
    passed = all(changes[key] <= 1e-12+1e-3*abs(fine[key]) for key in QUADRATURE_KEYS)
    for ev in [coarse,fine]:
        passed = passed and ev['mean_residual_balance_max_defect']<1e-9 and ev['neumann_max_defect']<1e-10
        passed = passed and abs(ev['error_decomposition_defect'])<1e-10*max(1,ev['error_l2_squared'])
        passed = passed and abs(ev['mass_error_identity_defect'])<1e-10*max(1,ev['error_l2_squared'])
    return dict(absolute_changes=changes, relative_tolerance=1e-3,absolute_tolerance=1e-12,passed=bool(passed))


ADDITIVE = ['eval_pde', 'eval_ic', 'eval_integral', 'eval_raw_integral',
    'error_l2_squared', 'mean_error_squared', 'fluctuation_error_squared',
    'reference_norm_quadrature', 'error_decomposition_defect',
    'mass_error_identity_defect', 'refined_uniform_bound']


def composite(model, cfg, density, nx):
    """Average cell integrals. Local weights sum to1; normalized total divides byT."""
    T = int(cfg['terminal_time'])
    require(T == cfg['terminal_time'] and T in (4, 8, 16), 'Use one of the terminal times 4, 8 or 16')
    gn, gw = gauss(density)
    xn, xw = gauss(nx)
    require(abs(float(gw.sum()) - 1) < 2e-14 and abs(float(xw.sum()) - 1) < 2e-14,
              'Unit-cell quadrature measure mismatch')
    cells = []
    for j in range(T):
        # evaluate_nodes receives normalized tau; gw is dt on [j,j+1].
        # Its time-integral outputs are averaged only after all physical cells.
        ev = evaluate_nodes(model, cfg, (j + gn) / T, gw, xn, xw)
        require(all(math.isfinite(ev[k]) for k in ADDITIVE + ['arm_eval_loss', 'relative_error_l2']), 'Nonfinite cell metric')
        cells.append(ev)
    m = {k: math.fsum(z[k] for z in cells) / T for k in ADDITIVE}
    # IC is not time integrated. It is identical in each cell; averaging retains it once.
    require(max(z['eval_ic'] for z in cells) - min(z['eval_ic'] for z in cells) < 1e-25,
              'Initial residual differs across cells')
    m.update(eval_std=m['eval_pde'] + m['eval_ic'],
             eval_aug=m['eval_pde'] + m['eval_ic'] + m['eval_integral'],
             eval_raw_total=m['eval_pde'] + m['eval_ic'] + m['eval_raw_integral'],
             eval_pde_reweighted=m['eval_pde'] / cfg['epsilon'] + m['eval_ic'],
             reference_l2_squared=reference_norm2(cfg['epsilon']))
    m.update(error_l2=math.sqrt(max(0, m['error_l2_squared'])),
             relative_error_l2=math.sqrt(max(0, m['error_l2_squared']) / m['reference_l2_squared']),
             mean_error_l2=math.sqrt(max(0, m['mean_error_squared'])),
             fluctuation_error=math.sqrt(max(0, m['fluctuation_error_squared'])))
    m['arm_eval_loss'] = m['eval_std' if cfg['arm'] == 'S' else 'eval_aug']
    for k in ['mean_error_max', 'mean_residual_balance_max_defect', 'neumann_max_defect']:
        m[k] = max(z[k] for z in cells)
    m['solution_range'] = [min(z['solution_range'][0] for z in cells), max(z['solution_range'][1] for z in cells)]
    m.update(eval_time_order=T * density, eval_space_order=nx,
             physical_time_cells=T, temporal_points_per_physical_unit=density,
             residual_points=T * density * nx, time_measure='dt/T = d_tau',
             cell_metrics=cells)
    return m

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def history_evaluation(model, cfg):
    coarse = evaluate(model, cfg, *EVAL_RULES[0])
    for rule in EVAL_RULES[1:]:
        fine = evaluate(model, cfg, *rule)
        if quadrature_comparison(coarse, fine)["passed"]:
            return fine, rule
        coarse = fine
    raise RuntimeError("Checkpoint evaluation failed the quadrature refinement check")


def final_evaluation(model, cfg):
    coarse = composite(model, cfg, 128, 64)
    fine = composite(model, cfg, 256, 128)
    if not quadrature_comparison(coarse, fine)["passed"]:
        raise RuntimeError("Final evaluation failed the quadrature refinement check")
    reference_error = abs(fine["reference_norm_quadrature"] - fine["reference_l2_squared"])
    if not reference_error < 2e-11:
        raise RuntimeError(f"Final quadrature differs from the exact squared reference norm by {reference_error:.6g}")
    return fine
