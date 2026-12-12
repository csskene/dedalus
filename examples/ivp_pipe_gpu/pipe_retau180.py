"""
Turbulent pipe flow at Re_tau ~ 180 (Re_b = 2 U_b R / nu = 5300) at constant mass flux,
for comparison with Yao, Rezaeiravesh, Schlatter & Hussain, J. Fluid Mech. 956, A18 (2023).

Units: pipe radius R = 1 and laminar centreline velocity U_cl = 2 U_b = 1, so Re = U_cl R / nu = Re_b.
The mean pressure gradient G = -dP/dz is a scalar unknown fixed by the flux constraint integ(w) = Lz pi / 2.
Then tau_w = G / 2, u_tau = sqrt(tau_w), Re_tau = u_tau Re and lambda = 8 tau_w / U_b^2 = 16 G (laminar: 64 / Re).

Writes <out>/series.csv (t, G, Re_tau, lambda, perturbation energy) and an overwritten <out>/state.npz
(coefficients, usable as --ic). --steps N stops after N steps and prints the timing only (for scaling tests).

    python3 pipe_retau180.py --gpu --out runs/retau180
    python3 pipe_retau180.py --gpu --Nz 64 --Nphi 64 --Nr 32 --steps 200      # timing only
"""

import argparse
import os
import time
import numpy as np
import dedalus.public as d3
import logging
logger = logging.getLogger(__name__)

p = argparse.ArgumentParser()
p.add_argument('--gpu', action='store_true')
p.add_argument('--Re', type=float, default=5300.0)
p.add_argument('--Lz', type=float, default=10 * np.pi)
p.add_argument('--Nz', type=int, default=600, help='axial Fourier modes')
p.add_argument('--Nphi', type=int, default=192, help='azimuthal Fourier modes')
p.add_argument('--Nr', type=int, default=64, help='radial modes')
p.add_argument('--dt', type=float, default=0.025)
p.add_argument('--timestepper', default='RK222')
p.add_argument('--stop-time', type=float, default=4000.0)
p.add_argument('--steps', type=int, default=0, help='if > 0: stop after this many steps, timing only')
p.add_argument('--amp', type=float, default=0.1, help='amplitude of the random initial perturbation')
p.add_argument('--ic', default=None, help='state.npz from a previous run (same resolution)')
p.add_argument('--log-every', type=int, default=200)
p.add_argument('--save-every', type=int, default=4000)
p.add_argument('--out', default='runs/retau180')
args = p.parse_args()

if args.gpu:
    import cupy as xp
else:
    xp = np
dtype = np.float64

# Bases
cz = d3.Coordinate('z')
cpolar = d3.PolarCoordinates('phi', 'r')
coords = d3.DirectProduct(cz, cpolar)
dist = d3.Distributor(coords, dtype=dtype, array_namespace=xp)
zbasis = d3.RealFourier(cz, size=args.Nz, bounds=(0, args.Lz), dealias=3/2)
disk = d3.DiskBasis(cpolar, shape=(args.Nphi, args.Nr), radius=1, dealias=3/2, dtype=dtype)
z, phi, r = dist.local_grids(zbasis, disk)

# Fields: in-disk velocity uh (polar vector), axial velocity w, as in examples/evp_disk_pipe_flow
uh = dist.VectorField(cpolar, name='uh', bases=(zbasis, disk))
w = dist.Field(name='w', bases=(zbasis, disk))
p_ = dist.Field(name='p', bases=(zbasis, disk))
G = dist.Field(name='G')
tau_uh = dist.VectorField(cpolar, name='tau_uh', bases=(zbasis, disk.edge))
tau_w = dist.Field(name='tau_w', bases=(zbasis, disk.edge))
tau_p = dist.Field(name='tau_p')

# Substitutions
Re = args.Re
Q = args.Lz * np.pi / 2
lift = lambda A: d3.Lift(A, disk.derivative_basis(2), -1)
dz = lambda A: d3.Differentiate(A, cz)
grad_h = lambda A: d3.grad(A, coordsys=cpolar)
lap_h = lambda A: d3.lap(A, coordsys=cpolar)

# Problem: G = -dP/dz is set by the flux constraint
problem = d3.IVP([uh, w, p_, G, tau_uh, tau_w, tau_p], namespace=locals())
problem.add_equation("div(uh) + dz(w) + tau_p = 0")
problem.add_equation("dt(uh) + grad_h(p_) - (lap_h(uh) + dz(dz(uh)))/Re + lift(tau_uh) = - uh@grad_h(uh) - w*dz(uh)")
problem.add_equation("dt(w) + dz(p_) - (lap_h(w) + dz(dz(w)))/Re - G + lift(tau_w) = - uh@grad_h(w) - w*dz(w)")
problem.add_equation("integ(w) = Q")
problem.add_equation("uh(r=1) = 0")
problem.add_equation("w(r=1) = 0")
problem.add_equation("integ(p_) = 0")

# Initial condition
if args.ic:
    data = np.load(args.ic)
    uh['c'] = xp.asarray(data['uh'])
    w['c'] = xp.asarray(data['w'])
    t0 = float(data['t'])
else:
    t0 = 0.0
    for i, f in enumerate([uh, w]):
        noise = f.copy()
        noise.fill_random('g', seed=1 + i)
        noise.low_pass_filter(scales=0.25)
        f['g'] = noise['g'] * args.amp * (1 - r**2)
    w['g'] += 1 - r**2

solver = problem.build_solver(getattr(d3, args.timestepper))
solver.sim_time = t0
solver.stop_sim_time = args.stop_time
if args.steps:
    solver.stop_iteration = args.steps

# Diagnostics
uh_p = uh - d3.Average(uh, cz)
w_p = w - d3.Average(w, cz)
E = d3.integ(uh_p @ uh_p + w_p * w_p) / (np.pi * args.Lz)


def scalar(field):
    return float(field.evaluate()['g'].ravel()[0])


def G_value():
    return float(G['g'].ravel()[0])


os.makedirs(args.out, exist_ok=True)
series = None if args.steps else open(os.path.join(args.out, 'series.csv'), 'a')
if series is not None and series.tell() == 0:
    series.write('t,G,Re_tau,lambda,E\n')

logger.info(f"Nz, Nphi, Nr = {args.Nz}, {args.Nphi}, {args.Nr}; dt = {args.dt}; gpu = {args.gpu}")
t_start = None
while solver.proceed:
    solver.step(args.dt)
    it = solver.iteration
    if it == 10:
        # Exclude matrix factorisation and warm-up from the timing
        if args.gpu:
            xp.cuda.Device().synchronize()
        t_start = time.time()
    if it % args.log_every == 0 or (args.steps and it == args.steps):
        g = G_value()
        Re_tau = np.sqrt(max(g, 0) / 2) * Re
        e = scalar(E)
        if not np.isfinite(e):
            raise RuntimeError(f"NaN at t = {solver.sim_time}")
        logger.info(f"it {it}, t {solver.sim_time:.2f}, Re_tau {Re_tau:.1f}, 100 lambda {1600 * g:.3f}, E' {e:.3e}")
        if series is not None:
            series.write(f"{solver.sim_time},{g},{Re_tau},{16 * g},{e}\n")
            series.flush()
    if series is not None and it % args.save_every == 0:
        host = lambda a: a.get() if args.gpu else a
        np.savez(os.path.join(args.out, 'state.npz'), uh=host(uh['c']), w=host(w['c']), t=solver.sim_time)

if args.gpu:
    xp.cuda.Device().synchronize()
n = solver.iteration - 10
rate = n / (time.time() - t_start) if t_start and n > 0 else float('nan')
mem = f", GPU pool {xp.get_default_memory_pool().total_bytes() / 2**30:.2f} GiB" if args.gpu else ""
logger.info(f"TIMING Nz {args.Nz} Nphi {args.Nphi} Nr {args.Nr}: {rate:.2f} steps/s{mem}")
