"""
Compare CuPy against Numpy for the periodic-cylinder (Fourier z x DiskBasis) pieces a pipe
IVP uses: scalar and vector transforms, grad, div, lap, curl, u@grad(u), lift and interpolation.
Prints the max relative difference for each; anything above ~1e-12 is a bug.

    python3 check_gpu_disk.py
"""
import numpy as np
import cupy as cp
import dedalus.public as d3

Nz, Nphi, Nr, Lz = 8, 16, 12, 2 * np.pi
rng = np.random.default_rng(1)


def build(xp):
    cz = d3.Coordinate('z')
    cpol = d3.PolarCoordinates('phi', 'r')
    coords = d3.DirectProduct(cz, cpol)
    dist = d3.Distributor(coords, dtype=np.float64, array_namespace=xp)
    zb = d3.RealFourier(cz, size=Nz, bounds=(0, Lz), dealias=3/2)
    disk = d3.DiskBasis(cpol, shape=(Nphi, Nr), radius=1, dealias=3/2, dtype=np.float64)
    return coords, dist, zb, disk


# Same random coefficients on both devices (coefficients so both start from valid data)
cases = {}
for name, xp in [('cpu', np), ('gpu', cp)]:
    coords, dist, zb, disk = build(xp)
    f = dist.Field(bases=(zb, disk))
    u = dist.VectorField(coords, bases=(zb, disk))
    cases[name] = (coords, dist, zb, disk, f, u)
fc = rng.standard_normal(cases['cpu'][4]['c'].shape)
uc = rng.standard_normal(cases['cpu'][5]['c'].shape)
for name in cases:
    xp = np if name == 'cpu' else cp
    f, u = cases[name][4], cases[name][5]
    f['c'] = xp.asarray(fc)
    u['c'] = xp.asarray(uc)
    # Round trip through grid space projects out any invalid coefficients identically on both
    f.change_scales(1); f['g']; f['c']
    u['g']; u['c']


def to_np(a):
    return a.get() if isinstance(a, cp.ndarray) else a


def expressions(coords, dist, zb, disk, f, u):
    lift = lambda A: d3.Lift(A, disk.derivative_basis(2), -1)
    tau = dist.VectorField(coords, bases=(zb, disk.edge))
    tau['g'] = 1
    return {
        'f grid': f, 'u grid': u,
        'grad f': d3.grad(f), 'lap f': d3.lap(f),
        'div u': d3.div(u), 'lap u': d3.lap(u), 'curl u': d3.curl(u),
        'u@grad(u)': u @ d3.grad(u),
        'lift tau': lift(tau),
        'u(r=1)': u(r=1),
        'integ f': d3.integ(f),
    }


ok = True
exprs = {name: expressions(*cases[name]) for name in cases}
for key in exprs['cpu']:
    a = exprs['cpu'][key]
    b = exprs['gpu'][key]
    try:
        a = a.evaluate() if hasattr(a, 'evaluate') else a
        b = b.evaluate() if hasattr(b, 'evaluate') else b
        a.change_scales(1); b.change_scales(1)
        ga, gb = to_np(a['g']), to_np(b['g'])
        err = np.max(np.abs(ga - gb)) / max(np.max(np.abs(ga)), 1e-300)
        flag = 'OK ' if err < 1e-12 else 'BAD'
        ok &= err < 1e-12
        print(f"{flag} {key:12s} rel diff {err:.2e}", flush=True)
    except Exception as e:
        ok = False
        print(f"ERR {key:12s} {type(e).__name__}: {e}", flush=True)
print("ALL OK" if ok else "SOME CHECKS FAILED")
