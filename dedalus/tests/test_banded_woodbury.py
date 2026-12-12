"""Test the BandedWoodbury matsolver and coupled-axes-first mode ordering."""

import pytest
import threading
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from types import SimpleNamespace
import dedalus.public as d3
from dedalus.libraries.matsolvers import matsolvers
from dedalus.tools import linalg_gpu


def bordered_banded_matrix(n, kl, ku, k, dtype, seed):
    """Random banded matrix with k dense leading rows."""
    rng = np.random.default_rng(seed)
    offsets = list(range(-kl, ku+1))
    A = sp.diags([rng.standard_normal(n) for d in offsets], offsets, shape=(n, n)).tolil()
    A.setdiag(4 + rng.random(n))
    A[:k, :] = rng.standard_normal((k, n))
    return A.tocsr().astype(dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_banded_woodbury_blocks(dtype):
    """Solve a permuted block-diagonal matrix of bordered banded blocks."""
    blocks = [bordered_banded_matrix(n, 2, 5, 3, dtype, seed=n) for n in (40, 25, 40)]
    A = sp.block_diag(blocks, format='csr')
    # Interleave the blocks, keeping the order within each block so they stay banded
    labels = np.concatenate([np.full(block.shape[0], b) for b, block in enumerate(blocks)])
    new_labels = np.random.default_rng(0).permutation(labels)
    perm = np.empty_like(labels)
    for b in range(len(blocks)):
        perm[new_labels == b] = np.flatnonzero(labels == b)
    A = A[perm][:, perm]
    solver = matsolvers['bandedwoodbury'](A)
    assert (solver.B, len(solver.dense)) == (len(blocks), 0)
    assert {(batch.kl, batch.ku, batch.k) for batch in solver.batches} == {(2, 5, 3)}
    b = np.random.default_rng(1).standard_normal((A.shape[0], 2)).astype(dtype)
    assert np.allclose(A @ solver.solve(b), b)
    assert np.allclose(A @ solver.solve(b[:, 0]), b[:, 0])


def test_banded_woodbury_empty():
    """An empty matrix gives an empty solution."""
    solver = matsolvers['bandedwoodbury'](sp.csr_matrix((0, 0)))
    assert solver.solve(np.zeros((0, 1))).shape == (0, 1)


def banded_factors(N, B, kl, ku):
    """Random banded matrices that need pivoting, with their gbtrf factors stacked batch-last."""
    rng = np.random.default_rng(2)
    lu = np.zeros((2*kl+ku+1, N, B))
    ipiv = np.zeros((N, B), dtype=np.int32)
    matrices = []
    for b in range(B):
        A = bordered_banded_matrix(N, kl, ku, 0, np.float64, seed=b).toarray()
        A[np.diag_indices(N)] = rng.standard_normal(N)
        ab = np.zeros((2*kl+ku+1, N))
        for d in range(-kl, ku+1):
            i = np.arange(max(0, -d), min(N, N-d))
            ab[kl+ku-d, i+d] = A[i, i+d]
        lu[:, :, b], ipiv[:, b], info = sla.lapack.dgbtrf(ab, kl, ku)
        matrices.append(A)
    return matrices, lu, ipiv


def gpu_available():
    """Whether CuPy can see a GPU."""
    if not linalg_gpu.cupy_available:
        return False
    try:
        return linalg_gpu.cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class EmulatedJit:
    """Stand-in for cupyx.jit running one thread block on the CPU, one Python thread per GPU thread."""

    def __init__(self, block, threads, shared):
        self.blockIdx = SimpleNamespace(x=block)
        self.blockDim = SimpleNamespace(x=threads)
        self.shared = shared
        self.local = threading.local()
        self.warp_barriers = [threading.Barrier(linalg_gpu.WARP_SIZE) for i in range(threads // linalg_gpu.WARP_SIZE)]

    @property
    def threadIdx(self):
        return SimpleNamespace(x=self.local.tid)

    def shared_memory(self, dtype, size):
        return self.shared

    def syncwarp(self):
        self.warp_barriers[self.local.tid // linalg_gpu.WARP_SIZE].wait(timeout=10)

    def run(self, kernel, args):
        def thread(tid):
            self.local.tid = tid
            kernel(*args)
        threads = [threading.Thread(target=thread, args=(tid,)) for tid in range(self.blockDim.x)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


@pytest.mark.parametrize('kl, ku', [(3, 4), (2, 36)])
def test_banded_lu_solve_kernel_emulated(kl, ku):
    """Run the GPU kernel body on the CPU, warp by warp, against LAPACK factors."""
    N, B, C, warps = 60, 3, 2, 4
    matrices, lu, ipiv = banded_factors(N, B, kl, ku)
    rhs = np.random.default_rng(3).standard_normal((N, B, C))
    x = rhs.copy()
    # With CuPy the decorated kernel wraps the Python function as _func
    kernel = linalg_gpu.banded_lu_solve_kernel(np.float64)
    kernel = getattr(kernel, '_func', kernel)
    jit = linalg_gpu.jit
    try:
        for block in range((B*C + warps - 1) // warps):
            linalg_gpu.jit = EmulatedJit(block, warps * linalg_gpu.WARP_SIZE, np.zeros(warps * N))
            linalg_gpu.jit.run(kernel, (lu, ipiv, x, kl, ku, N, B, C))
    finally:
        linalg_gpu.jit = jit
    for b in range(B):
        assert np.allclose(matrices[b] @ x[:, b], rhs[:, b])


@pytest.mark.skipif(not gpu_available(), reason="requires CuPy and a GPU")
def test_banded_lu_solve_kernel_gpu():
    """Compile and run the GPU kernel against LAPACK factors."""
    cp = linalg_gpu.cp
    N, B, C, kl, ku = 30, 3, 2, 3, 4
    matrices, lu, ipiv = banded_factors(N, B, kl, ku)
    rhs = np.random.default_rng(3).standard_normal((N, B, C))
    x = cp.asarray(rhs)
    linalg_gpu.cupy_banded_lu_solve(cp.asarray(lu), cp.asarray(ipiv.astype(np.uint32)), x, kl, ku)
    x = x.get()
    for b in range(B):
        assert np.allclose(matrices[b] @ x[:, b], rhs[:, b])


def pipe_solution(matsolver, coupling):
    """Pipe flow (Fourier x Disk) after a few RK222 steps from a random perturbation."""
    cz = d3.Coordinate('z')
    cpolar = d3.PolarCoordinates('phi', 'r')
    dist = d3.Distributor(d3.DirectProduct(cz, cpolar), dtype=np.float64)
    zbasis = d3.RealFourier(cz, size=8, bounds=(0, 2*np.pi), dealias=3/2)
    disk = d3.DiskBasis(cpolar, shape=(16, 8), radius=1, dealias=3/2, dtype=np.float64)
    z, phi, r = dist.local_grids(zbasis, disk)
    uh = dist.VectorField(cpolar, name='uh', bases=(zbasis, disk))
    w = dist.Field(name='w', bases=(zbasis, disk))
    p = dist.Field(name='p', bases=(zbasis, disk))
    G = dist.Field(name='G')
    tau_uh = dist.VectorField(cpolar, name='tau_uh', bases=(zbasis, disk.edge))
    tau_w = dist.Field(name='tau_w', bases=(zbasis, disk.edge))
    tau_p = dist.Field(name='tau_p')
    Re = 1000
    Q = np.pi**2
    lift = lambda A: d3.Lift(A, disk.derivative_basis(2), -1)
    dz = lambda A: d3.Differentiate(A, cz)
    grad_h = lambda A: d3.grad(A, coordsys=cpolar)
    lap_h = lambda A: d3.lap(A, coordsys=cpolar)
    problem = d3.IVP([uh, w, p, G, tau_uh, tau_w, tau_p], namespace=locals())
    problem.add_equation("div(uh) + dz(w) + tau_p = 0")
    problem.add_equation("dt(uh) + grad_h(p) - (lap_h(uh) + dz(dz(uh)))/Re + lift(tau_uh) = - uh@grad_h(uh) - w*dz(uh)")
    problem.add_equation("dt(w) + dz(p) - (lap_h(w) + dz(dz(w)))/Re - G + lift(tau_w) = - uh@grad_h(w) - w*dz(w)")
    problem.add_equation("integ(w) = Q")
    problem.add_equation("uh(r=1) = 0")
    problem.add_equation("w(r=1) = 0")
    problem.add_equation("integ(p) = 0")
    for seed, f in enumerate([uh, w]):
        f.fill_random('g', seed=seed)
        f.low_pass_filter(scales=0.5)
        f['g'] *= 0.1 * (1 - r**2)
    w['g'] += 1 - r**2
    solver = problem.build_solver(d3.RK222, matsolver=matsolver, matrix_coupling=coupling)
    for i in range(3):
        solver.step(0.02)
    return np.concatenate([uh['c'].ravel(), w['c'].ravel(), p['c'].ravel(), G['c'].ravel()])


@pytest.mark.parametrize('coupling', [(False, False, True), (True, False, True)])
def test_banded_woodbury_pipe(coupling):
    """BandedWoodbury (with coupled-axes-first ordering) matches SuperLU on pipe flow."""
    reference = pipe_solution('SuperLUColamdFactorizedTranspose', coupling)
    solution = pipe_solution('BandedWoodbury', coupling)
    assert np.allclose(solution, reference, rtol=0, atol=1e-11 * np.abs(reference).max())
