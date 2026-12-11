"""Network, physical residual and unit-weight losses for Section 4.4.

The input coordinates are (t/T, x). The residual uses the physical derivative
v_t = (1/T) v_tau. The exact interior solution is used only in evaluation.
"""
from functools import lru_cache
import math

import numpy as np
import torch

from common.networks import uniform_tanh_network


@lru_cache(maxsize=16)
def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x+1)/2, w/2


def build_model(cfg):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = uniform_tanh_network(2, cfg["width"], cfg["hidden_layers"])

        def forward(self, tx):
            features = torch.cat((2*tx[:,0:1]-1, torch.cos(math.pi*tx[:,1:2])), dim=1)
            return self.net(features)
    return Model().to(cfg['device'])


def derivative(v, tx):
    if not v.requires_grad:
        return tx*0.
    out = torch.autograd.grad(v, tx, torch.ones_like(v), create_graph=True, allow_unused=True)[0]
    return tx*0. if out is None else out


def initial_data(x):
    return 1+.5*torch.cos(math.pi*x)


def tensor_grid(t, x, device):
    tt, xx = np.meshgrid(t,x,indexing='ij')
    return torch.tensor(np.column_stack((tt.ravel(),xx.ravel())), device=device)


def training_rules(cfg):
    xn, xw = gauss(cfg['ic_order'])
    tn, tw = gauss(cfg['moment_time_order'])
    mn, mw = gauss(cfg['moment_space_order'])
    return dict(ic_nodes=tensor_grid(np.array([0.]),xn,cfg['device']),
        ic_weights=torch.tensor(xw[:,None],device=cfg['device']),
        moment_nodes=tensor_grid(tn,mn,cfg['device']),
        moment_x_weights=torch.tensor(mw,device=cfg['device']),
        moment_t_weights=torch.tensor(tw,device=cfg['device']),
        arrays=dict(ic_x=xn,ic_w=xw,moment_tau=tn,moment_tau_w=tw,moment_x=mn,moment_x_w=mw))


def combine(parts, arm):
    return parts[0]+parts[1]+(parts[2] if arm=='I' else 0)


def scalar(value):
    return float(value.detach().cpu())


def physical_source(t, x):
    return -.5 + .5*torch.cos(t) - .25*torch.sin(t) + (
        .25*torch.cos(t) - .5*torch.sin(t))*torch.cos(math.pi*x)


def mean_target(tau, epsilon):
    """Bounded solution of m'-m/2=mean(f), m(0)=1; no field data."""
    return 1 + .5*torch.sin(tau/epsilon)


def field(model, nodes, epsilon):
    tx = nodes.detach().clone().requires_grad_(True)
    v = model(tx)
    dv = derivative(v, tx)
    vxx = derivative(dv[:,1:2], tx)[:,1:2]
    r = epsilon*dv[:,0:1]-vxx/math.pi**2-.5*v-physical_source(tx[:,0:1]/epsilon,tx[:,1:2])
    return tx, v, dv, vxx, r


def reference(tx, epsilon):
    """Evaluation/validation only. Neither components nor source calls this."""
    t = tx[:,0:1]/epsilon
    return 1 + .5*torch.sin(t) + .5*torch.cos(t)*torch.cos(math.pi*tx[:,1:2])


def reference_norm2(epsilon):
    T = 1/epsilon
    return 19/16 + (1-math.cos(T))/T - math.sin(2*T)/(32*T)


def components(model, points, rules, epsilon, with_moment=True):
    _, _, _, _, r = field(model, points, epsilon)
    pde = torch.mean(r*r)
    vi = model(rules['ic_nodes'])
    ic = torch.sum(rules['ic_weights']*(vi-initial_data(rules['ic_nodes'][:,1:2]))**2)
    if with_moment:
        nt, nx = len(rules['moment_t_weights']), len(rules['moment_x_weights'])
        v = model(rules['moment_nodes']).reshape(nt,nx)
        tau = rules['moment_nodes'].reshape(nt,nx,2)[:,0,0]
        defect = v@rules['moment_x_weights']-mean_target(tau,epsilon)
        moment = torch.sum(rules['moment_t_weights']*defect**2)
    else:
        moment = pde.new_zeros(())
    return pde, ic, moment
