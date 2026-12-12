"""
Minimal Dedalus pipe-flow IVP (R = 1, laminar centreline velocity 1, w0 = 1 - r^2).
Total velocity u, driven by a constant pressure gradient 4/Re along z.
Validation: a small (kz=1, m=1) perturbation should decay at 2*Re(lambda) of the
slowest (kz=1, m=1) eigenmode from examples/evp_disk_pipe_flow (with Re = 1000, m = 1),
which is -0.14173.

To run on the CPU or on a single GPU with CuPy:
    $ python3 pipe_ivp.py
    $ python3 pipe_ivp.py --gpu
"""

import sys
import time
import numpy as np
import dedalus.public as d3
import logging
logger = logging.getLogger(__name__)

if '--gpu' in sys.argv:
    import cupy as xp
else:
    xp = np

# Parameters
Re = 1000
Lz = 2 * np.pi
Nz, Nphi, Nr = 8, 8, 24
dealias = 3/2
timestep = 0.02
stop_time = 200
eps = 1e-5
dtype = np.float64

# Bases
cz = d3.Coordinate('z')
cpolar = d3.PolarCoordinates('phi', 'r')
coords = d3.DirectProduct(cz, cpolar)
dist = d3.Distributor(coords, dtype=dtype, array_namespace=xp)
zbasis = d3.RealFourier(cz, size=Nz, bounds=(0, Lz), dealias=dealias)
disk = d3.DiskBasis(cpolar, shape=(Nphi, Nr), radius=1, dealias=dealias, dtype=dtype)
z, phi, r = dist.local_grids(zbasis, disk)
ez = dist.VectorField(coords, name='ez', bases=disk.radial_basis)
ez['g'][0] = 1

# Fields
u = dist.VectorField(coords, name='u', bases=(zbasis, disk))
p = dist.Field(name='p', bases=(zbasis, disk))
tau_u = dist.VectorField(coords, name='tau_u', bases=(zbasis, disk.edge))
tau_p = dist.Field(name='tau_p')
u0 = dist.VectorField(coords, name='u0', bases=disk)
u0['g'][0] = 1 - r**2

# Substitutions
lift = lambda A: d3.Lift(A, disk.derivative_basis(2), -1)
G = 4 / Re

# Problem
problem = d3.IVP([u, p, tau_u, tau_p], namespace=locals())
problem.add_equation("div(u) + tau_p = 0")
problem.add_equation("dt(u) + grad(p) - lap(u)/Re + lift(tau_u) = G*ez - u@grad(u)")
problem.add_equation("u(r=1) = 0")
problem.add_equation("integ(p) = 0")

# Initial condition: laminar + small (kz=1, m=1) perturbation vanishing at the wall
u['g'][0] = 1 - r**2 + eps * (1 - r**2) * r * np.cos(phi) * np.cos(2*np.pi*z/Lz)
u['g'][2] = eps * (1 - r**2) * r * np.sin(phi) * np.sin(2*np.pi*z/Lz)

solver = problem.build_solver(d3.RK222)
solver.stop_sim_time = stop_time
du = u - d3.Average(u, cz)  # kz != 0 part only (the kz = 0 mean-flow distortion is O(eps^2))
E = d3.integ(du @ du)

ts, Es = [], []
t0 = time.time()
while solver.proceed:
    solver.step(timestep)
    if solver.iteration % 10 == 0:
        ts.append(solver.sim_time)
        Es.append(float(E.evaluate()['g'].ravel()[0]))
wall = time.time() - t0
ts, Es = np.array(ts), np.array(Es)
late = ts > 0.75 * stop_time
rate = np.polyfit(ts[late], np.log(Es[late]), 1)[0]
logger.info(f"steps/s = {solver.iteration / wall:.1f}; energy decay rate = {rate:.6f} (expect 2*Re(lambda))")
