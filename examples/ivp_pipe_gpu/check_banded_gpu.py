"""
Check the BandedWoodbury matsolver on the GPU: pipe flow after a few RK222 steps with BandedWoodbury on CuPy,
against SuperLU on Numpy from the same initial condition. Prints the max relative difference of the state
(anything above ~1e-11 is a bug) and the GPU time per step for both matsolvers.

    python3 check_banded_gpu.py --Nz 16 --Nphi 32 --Nr 24
"""

import argparse
import time
import numpy as np
import cupy as cp
import dedalus.public as d3
import logging
logging.disable(logging.WARNING)

p = argparse.ArgumentParser()
p.add_argument('--Nz', type=int, default=16)
p.add_argument('--Nphi', type=int, default=32)
p.add_argument('--Nr', type=int, default=24)
p.add_argument('--steps', type=int, default=10)
args = p.parse_args()
if args.steps < 2:
    p.error('--steps must be at least 2 (the first step is not timed)')


def run(xp, matsolver):
    cz = d3.Coordinate('z')
    cpol = d3.PolarCoordinates('phi', 'r')
    dist = d3.Distributor(d3.DirectProduct(cz, cpol), dtype=np.float64, array_namespace=xp)
    zbasis = d3.RealFourier(cz, size=args.Nz, bounds=(0, 2*np.pi), dealias=3/2)
    disk = d3.DiskBasis(cpol, shape=(args.Nphi, args.Nr), radius=1, dealias=3/2, dtype=np.float64)
    z, phi, r = dist.local_grids(zbasis, disk)
    uh = dist.VectorField(cpol, name='uh', bases=(zbasis, disk))
    w = dist.Field(name='w', bases=(zbasis, disk))
    p = dist.Field(name='p', bases=(zbasis, disk))
    G = dist.Field(name='G')
    tau_uh = dist.VectorField(cpol, name='tau_uh', bases=(zbasis, disk.edge))
    tau_w = dist.Field(name='tau_w', bases=(zbasis, disk.edge))
    tau_p = dist.Field(name='tau_p')
    Re = 1000
    Q = np.pi**2
    lift = lambda A: d3.Lift(A, disk.derivative_basis(2), -1)
    dz = lambda A: d3.Differentiate(A, cz)
    grad_h = lambda A: d3.grad(A, coordsys=cpol)
    lap_h = lambda A: d3.lap(A, coordsys=cpol)
    problem = d3.IVP([uh, w, p, G, tau_uh, tau_w, tau_p], namespace=locals())
    problem.add_equation("div(uh) + dz(w) + tau_p = 0")
    problem.add_equation("dt(uh) + grad_h(p) - (lap_h(uh) + dz(dz(uh)))/Re + lift(tau_uh) = - uh@grad_h(uh) - w*dz(uh)")
    problem.add_equation("dt(w) + dz(p) - (lap_h(w) + dz(dz(w)))/Re - G + lift(tau_w) = - uh@grad_h(w) - w*dz(w)")
    problem.add_equation("integ(w) = Q")
    problem.add_equation("uh(r=1) = 0")
    problem.add_equation("w(r=1) = 0")
    problem.add_equation("integ(p) = 0")
    # Same initial condition on both devices: set on the CPU grid, copied over
    rng = np.random.default_rng(1)
    shape = w['g'].shape
    bump = np.asarray(1 - r**2) if xp is np else (1 - r**2).get()
    uh['g'] = xp.asarray(0.1 * bump * rng.standard_normal((2,) + shape))
    w['g'] = xp.asarray(bump * (1 + 0.1 * rng.standard_normal(shape)))
    solver = problem.build_solver(d3.RK222, matsolver=matsolver)
    solver.step(0.02)
    if xp is cp:
        cp.cuda.Device().synchronize()
    t0 = time.time()
    for i in range(args.steps - 1):
        solver.step(0.02)
    if xp is cp:
        cp.cuda.Device().synchronize()
    step_ms = 1e3 * (time.time() - t0) / (args.steps - 1)
    state = xp.concatenate([uh['c'].ravel(), w['c'].ravel(), p['c'].ravel(), G['c'].ravel()])
    return (state.get() if xp is cp else state), step_ms


reference, _ = run(np, 'SuperLUColamdFactorizedTranspose')
print(f"Nz {args.Nz}, Nphi {args.Nphi}, Nr {args.Nr}, {args.steps} RK222 steps")
for matsolver in ['BandedWoodbury', 'SuperLUColamdFactorizedTranspose']:
    state, step_ms = run(cp, matsolver)
    diff = np.abs(state - reference).max() / np.abs(reference).max()
    print(f"GPU {matsolver}: max rel diff vs CPU SuperLU {diff:.2e}, {step_ms:.1f} ms/step", flush=True)
