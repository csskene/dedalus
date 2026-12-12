"""Matrix solver wrappers."""

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from functools import partial
from types import SimpleNamespace
import array_api_compat
try:
    import cupyx.scipy.sparse as csp
    import cupyx.scipy.sparse.linalg as cupy_spla
    cupy_available = True
except ImportError:
    cupy_available = False

matsolvers = {}
def add_solver(solver):
    matsolvers[solver.__name__.lower()] = solver
    return solver


class SolverBase:
    """Abstract base class for all solvers."""

    config = {}

    def __init__(self, matrix, array_namespace=np, solver=None):
        pass

    def solve(self, vector):
        pass

    def solve_H(self,vector):
        raise NotImplementedError("%s has not implemented 'solve_H' method" % type(self))


@add_solver
class DummySolver(SolverBase):
    """Dummy solver that returns zeros for testing."""

    def solve(self, vector):
        return 0 * vector


class SparseSolver(SolverBase):
    """Base class for sparse solvers."""
    sparse = True
    banded = False


class BandedSolver(SolverBase):
    """Base class for banded solvers."""
    sparse = False
    banded = True

    @staticmethod
    def sparse_to_banded(matrix, u=None, l=None):
        """Convert sparse matrix to banded format."""
        matrix = sp.dia_matrix(matrix)
        if u is None:
            u = max(0, max(matrix.offsets))
        if l is None:
            l = max(0, max(-matrix.offsets))
        ab = np.zeros((u+l+1, matrix.shape[1]), dtype=matrix.dtype)
        ab[u-matrix.offsets] = matrix.data
        lu = (l, u)
        return lu, ab


class DenseSolver(SolverBase):
    """Base class for dense solvers."""
    sparse = False
    banded = False


@add_solver
class UmfpackSpsolve(SparseSolver):
    """UMFPACK spsolve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        from scikits import umfpack
        self.matrix = matrix.copy()
        self.array_namespace = array_namespace
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.solver = solver

    def solve(self, vector):
        out = spla.spsolve(self.matrix, vector, use_umfpack=True)
        # Fix return shape for matrices
        if vector.ndim == 2 and out.ndim == 1:
            out = out[:, None]
        return out


class _SuperluSpsolveBase(SparseSolver):
    """"SuperLU spsolve base class."""

    permc_spec = None

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.matrix = matrix.copy()
        self.array_namespace = array_namespace
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.solver = solver

    def solve(self, vector):
        out = spla.spsolve(self.matrix, vector, permc_spec=self.permc_spec, use_umfpack=False)
        # Fix return shape for matrices
        if vector.ndim == 2 and out.ndim == 1:
            out = out[:, None]
        return out


@add_solver
class SuperluNaturalSpsolve(_SuperluSpsolveBase):
    """SuperLU spsolve with 'NATURAL' column permutation."""
    permc_spec = "NATURAL"


@add_solver
class SuperluColamdSpsolve(_SuperluSpsolveBase):
    """SuperLU spsolve with 'COLAMD' column permutation."""
    permc_spec = "COLAMD"


@add_solver
class UmfpackFactorized(SparseSolver):
    """UMFPACK LU factorized solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        from scikits import umfpack
        self.array_namespace = array_namespace
        self.solver = solver
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.LU = umfpack.splu(matrix.tocsc())

    def solve(self, vector):
        return self.LU.solve(vector)


class _SuperluFactorizedBase(SparseSolver):
    """SuperLU factorized solver base class."""

    permc_spec = None
    diag_pivot_thresh = None
    relax = None
    panel_size = None
    options = {}
    trans = "N"

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        self.solver = solver
        if self.trans == "T":
            matrix = matrix.T
        elif self.trans == "H":
            matrix = matrix.conj().T
        self.LU = spla.splu(matrix.tocsc(),
                            permc_spec=self.permc_spec,
                            diag_pivot_thresh=self.diag_pivot_thresh,
                            relax=self.relax,
                            panel_size=self.panel_size,
                            options=self.options)
        # Cupy conversion
        if array_api_compat.is_cupy_namespace(array_namespace):
            # Avoid cupy splu which requires GPU matrices but transfers them to factorize on CPU
            # Run same typecheck as cupy splu
            if matrix.dtype.char not in 'fdFD':
                raise TypeError('Invalid dtype (actual: {})'.format(self.LU.dtype))
            # Build cupy factorization from scipy factorization of CPU matrices
            self.LU = cupy_spla.SuperLU(self.LU)
            self.LU.spsm_L_descr = None
            self.LU.spsm_U_descr = None
            self.solve = self.cupy_solve

    def cupy_solve(self, vector):
        from dedalus.tools.linalg_gpu import custom_SuperLU_solve
        return custom_SuperLU_solve(self.LU, vector, trans=self.trans)

    def solve(self, vector):
        return self.LU.solve(vector, trans=self.trans)

    def solve_H(self,vector):
        if self.trans == "N":
            return self.LU.solve(vector, trans="H")
        elif self.trans == "H":
            return self.LU.solve(vector)
        elif self.trans == "T":
            return np.conj(self.LU.solve(np.conj(vector)))


@add_solver
class SuperluNaturalFactorized(_SuperluFactorizedBase):
    """SuperLU factorized solve with 'NATURAL' column permutation."""
    permc_spec = "NATURAL"


@add_solver
class SuperluNaturalFactorizedTranspose(_SuperluFactorizedBase):
    """SuperLU factorized solve with 'NATURAL' row permutation."""
    permc_spec = "NATURAL"
    trans = "T"


@add_solver
class SuperluColamdFactorized(_SuperluFactorizedBase):
    """SuperLU factorized solve with 'COLAMD' column permutation."""
    permc_spec = "COLAMD"


@add_solver
class SuperluColamdFactorizedTranspose(_SuperluFactorizedBase):
    """SuperLU factorized solve with 'COLAMD' row permutation."""
    permc_spec = "COLAMD"
    trans = "T"


@add_solver
class ScipyBanded(BandedSolver):
    """Scipy banded solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        self.solver = solver
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.lu, self.ab = self.sparse_to_banded(matrix)

    def solve(self, vector):
        return sla.solve_banded(self.lu, self.ab, vector, check_finite=False)


@add_solver
class BandedWoodbury(SparseSolver):
    """
    Batched banded LU solve, with dense leading rows added back by the Woodbury formula.

    The matrix is split into its independent blocks (connected components of its sparsity
    pattern), such as decoupled parities or modes grouped into one subproblem. Each block is
    written as A = At + U V^T, where U selects the k leading rows with entries outside the band
    (e.g. boundary conditions, with BC_TOP) and At is banded. At is factored on the CPU with
    LAPACK gbtrf, and the solves of all blocks run together as one batch on the device. Blocks
    that cannot be solved this way to the tolerance use a dense inverse instead.
    """

    config = {'bc_top': True, 'tau_left': False, 'coupled_axes_first': True}
    # Most leading rows of a block that may be treated as dense
    max_dense_rows = 32
    # Accepted relative error of the banded solve of each block, and the largest accepted
    # condition number (1 / tolerance) of its Woodbury capacitance matrix
    tolerance = 1e-10
    # Number of batches of banded blocks, grouped by size
    size_batch_count = 4
    # The timestepper may solve all subproblems of a stage as one block-diagonal matrix
    stack_subproblems = True

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        self.solver = solver
        matrix = sp.csr_matrix(matrix)
        self.shape = matrix.shape
        self.dtype = matrix.dtype
        # Reorder rows and columns by block once, so each block is a contiguous slice
        row_order, col_order, bounds = self.split_blocks(matrix)
        matrix = matrix[row_order][:, col_order]
        banded, dense = [], []
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            rows, cols = row_order[i0:i1], col_order[i0:i1]
            A = matrix[i0:i1, i0:i1]
            factors = self.factor_block(A, *self.block_band(A))
            if factors is None:
                dense.append((rows, cols, sla.inv(A.toarray())))
            else:
                banded.append((rows, cols) + factors)
        self.B = len(banded)
        # Batches of blocks of similar size, so little storage and work goes to padding
        banded.sort(key=lambda block: len(block[0]))
        groups = np.array_split(np.arange(self.B), min(self.size_batch_count, self.B)) if self.B else []
        self.batches = [self._store_banded([banded[b] for b in group]) for group in groups]
        self._store_dense(dense)

    @staticmethod
    def split_blocks(matrix):
        """
        Row and column orderings that group the independent blocks of the matrix, and the
        bounds of each block in them (blocks are square, so rows and columns share bounds).
        """
        # Rows and columns are separate nodes, so row and column orderings need not match
        n = matrix.shape[0]
        if n == 0:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(1, dtype=int)
        graph = sp.bmat([[None, matrix], [matrix.T, None]])
        count, labels = connected_components(graph, directed=False)
        row_labels, col_labels = labels[:n], labels[n:]
        # Stable sorts keep each block's rows and columns in their original order
        row_order = np.argsort(row_labels, kind='stable')
        col_order = np.argsort(col_labels, kind='stable')
        row_bounds = np.searchsorted(row_labels[row_order], np.arange(count + 1))
        col_bounds = np.searchsorted(col_labels[col_order], np.arange(count + 1))
        if not np.array_equal(row_bounds, col_bounds):
            raise ValueError("Matrix has a non-square block.")
        return row_order, col_order, row_bounds

    def block_band(self, A):
        """Lower and upper bandwidths of a block, and its number k of dense leading rows."""
        A = sp.coo_matrix(A)
        n = A.shape[0]
        offsets = A.col - A.row
        row_lower = np.zeros(n, dtype=int)
        row_upper = np.zeros(n, dtype=int)
        np.maximum.at(row_lower, A.row, -offsets)
        np.maximum.at(row_upper, A.row, offsets)
        kl = max(0, row_lower.max(initial=0))
        # Upper bandwidth of rows k and below, for each k
        ku_below = np.maximum.accumulate(row_upper[::-1])[::-1]
        # Storage per row: band LU (2 kl + ku + 1 entries) plus W C^-1 and V (2 k entries)
        ks = np.arange(min(self.max_dense_rows, n - 1) + 1)
        storage = 2*kl + ku_below[ks] + 1 + 2*ks
        k = int(ks[np.argmin(storage)])
        return kl, int(ku_below[k]), k

    def factor_block(self, A, kl, ku, k):
        """
        Factor a block with bandwidths kl, ku and k dense leading rows.

        Returns kl, ku, the gbtrf factors and pivots of At, W C^-1 and V (both shape (n, k)),
        or None if the block should use a dense inverse: when band storage is no smaller than
        dense storage, or the banded solve misses the tolerance.
        """
        n = A.shape[0]
        if 2*kl + ku + 1 + 2*k >= n:
            return None
        ab, VT = self.split_band(A, kl, ku, k)
        gbtrf, gbtrs = sla.get_lapack_funcs(('gbtrf', 'gbtrs'), (ab,))
        lu, ipiv, info = gbtrf(ab, kl, ku)
        if info != 0:
            return None
        V = VT.toarray().T
        W, info = gbtrs(lu, kl, ku, np.eye(n, k, dtype=self.dtype), ipiv)
        C = np.identity(k) + V.T @ W
        # Comparisons are written so that NaN rejects the block
        if k and not np.linalg.cond(C) <= 1 / self.tolerance:
            return None
        WC = W @ sla.inv(C) if k else W
        # Residual check on a random vector catches ill-conditioning the checks above miss
        x = np.random.default_rng(0).standard_normal(n)
        y, info = gbtrs(lu, kl, ku, A @ x, ipiv)
        y = y - WC @ (V.T @ y)
        if not np.linalg.norm(y - x) <= self.tolerance * np.linalg.norm(x):
            return None
        return kl, ku, lu, ipiv, WC, V

    def split_band(self, A, kl, ku, k):
        """LAPACK band storage of At, and the out-of-band part V^T of the k leading rows."""
        A = sp.coo_matrix(A)
        n = A.shape[0]
        offsets = A.col - A.row
        in_band = (offsets >= -kl) & (offsets <= ku)
        # ab[kl + ku + i - j, j] = At[i, j]; the top kl rows hold fill from pivoting
        ab = np.zeros((2*kl+ku+1, n), dtype=self.dtype)
        ab[kl + ku - offsets[in_band], A.col[in_band]] = A.data[in_band]
        out = ~in_band
        VT = sp.coo_matrix((A.data[out], (A.row[out], A.col[out])), shape=(k, n))
        return ab, VT

    def _store_banded(self, banded):
        """Stack the factors of a batch of banded blocks on the device, batch axis last, padded with identity."""
        xp = self.array_namespace
        B = len(banded)
        N = max(len(rows) for rows, *_ in banded)
        kl = max(kl for rows, cols, kl, ku, *_ in banded)
        ku = max(ku for rows, cols, kl, ku, *_ in banded)
        k = max(V.shape[1] for *_, V in banded)
        lu = np.zeros((2*kl+ku+1, N, B), dtype=self.dtype)
        lu[kl+ku] = 1
        ipiv = np.tile(np.arange(N, dtype=np.int32)[:, None], (1, B))
        WC = np.zeros((N, B, k), dtype=self.dtype)
        V = np.zeros((N, B, k), dtype=self.dtype)
        row_index = np.zeros((N, B), dtype=np.int64)
        col_index = np.zeros((N, B), dtype=np.int64)
        valid = np.zeros((N, B), dtype=bool)
        for b, (rows, cols, kl_b, ku_b, lu_b, ipiv_b, WC_b, V_b) in enumerate(banded):
            n, kb = len(rows), WC_b.shape[1]
            # Align the diagonal row kl_b + ku_b of this block's factors with row kl + ku
            shift = (kl + ku) - (kl_b + ku_b)
            lu[shift:shift+len(lu_b), :n, b] = lu_b
            ipiv[:n, b] = ipiv_b
            WC[:n, b, :kb] = WC_b
            V[:n, b, :kb] = V_b
            row_index[:n, b] = rows
            col_index[:n, b] = cols
            valid[:n, b] = True
        if array_api_compat.is_cupy_namespace(xp):
            # The GPU kernel indexes with unsigned integers
            ipiv = ipiv.astype(np.uint32)
        return SimpleNamespace(kl=kl, ku=ku, k=k, lu=xp.asarray(lu), ipiv=xp.asarray(ipiv), WC=xp.asarray(WC), V=xp.asarray(V),
                               row_index=xp.asarray(row_index), col_index=xp.asarray(col_index[valid]),
                               valid_index=xp.asarray(np.flatnonzero(valid)))

    def _store_dense(self, dense):
        """Stack the dense inverses on the device, in batches of equal block size."""
        xp = self.array_namespace
        self.dense = []
        sizes = sorted(set(len(rows) for rows, cols, Ainv in dense))
        for n in sizes:
            group = [block for block in dense if len(block[0]) == n]
            rows = np.stack([rows for rows, cols, Ainv in group])
            cols = np.concatenate([cols for rows, cols, Ainv in group])
            Ainv = np.stack([Ainv for rows, cols, Ainv in group])
            self.dense.append((xp.asarray(rows), xp.asarray(cols), xp.asarray(Ainv)))

    def _solve_banded(self, batch, x):
        """Solve a batch of banded blocks in place for x of shape (N, B, C), then apply the Woodbury correction."""
        xp = self.array_namespace
        if array_api_compat.is_cupy_namespace(xp):
            from ..tools.linalg_gpu import cupy_banded_lu_solve
            cupy_banded_lu_solve(batch.lu, batch.ipiv, x, batch.kl, batch.ku)
        else:
            gbtrs, = sla.get_lapack_funcs(('gbtrs',), (batch.lu,))
            for b in range(x.shape[1]):
                x[:, b], info = gbtrs(batch.lu[:, :, b], batch.kl, batch.ku, x[:, b], batch.ipiv[:, b])
        if batch.k:
            VTx = xp.einsum('nbk,nbc->bkc', batch.V, x)
            x = x - xp.einsum('nbk,bkc->nbc', batch.WC, VTx)
        return x

    def solve(self, vector):
        xp = self.array_namespace
        squeeze = (vector.ndim == 1)
        if squeeze:
            vector = vector[:, None]
        out = xp.zeros((self.shape[1], vector.shape[1]), dtype=xp.result_type(self.dtype, vector.dtype))
        C = vector.shape[1]
        for batch in self.batches:
            x = vector[batch.row_index].astype(out.dtype, copy=False)
            x = self._solve_banded(batch, x)
            out[batch.col_index] = x.reshape(-1, C)[batch.valid_index]
        for rows, cols, Ainv in self.dense:
            # rows (Bd, n), Ainv (Bd, n, n): one batched product per block size
            out[cols] = (Ainv @ vector[rows]).reshape(-1, C)
        return out[:, 0] if squeeze else out


@add_solver
class SPQR_solve(SparseSolver):
    """SuiteSparse QR solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        import sparseqr
        self.array_namespace = array_namespace
        self.solver = solver
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.matrix = matrix.copy()

    def solve(self, vector):
        return sparseqr.solve(self.matrix, vector)


@add_solver
class BandedQR(BandedSolver):
    """pybanded QR solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        import pybanded
        matrix = pybanded.BandedMatrix.from_sparse(matrix)
        self.array_namespace = array_namespace
        self.solver = solver
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.QR = pybanded.BandedQR(matrix)

    def solve(self, vector):
        return self.QR.solve(vector)


@add_solver
class SparseInverse(SparseSolver):
    """Sparse inversion solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        self.solver = solver
        # Always invert on CPU
        self.matrix_inverse = spla.inv(matrix.tocsc())
        # Cupy conversion
        if array_api_compat.is_cupy_namespace(array_namespace):
            self.matrix_inverse = csp.csr_matrix(self.matrix_inverse)

    def solve(self, vector):
        return self.matrix_inverse @ vector


@add_solver
class DiagonalInverse(SparseSolver):
    """Diagonal inversion solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        self.solver = solver
        # Check diagonal
        diagonal = matrix.diagonal()
        if not matrix.nnz == np.count_nonzero(diagonal):
            raise ValueError("Matrix must be diagonal")
        # Always invert on CPU
        self.diagonal_inverse = (1 / diagonal)[:, None]
        # Cupy conversion
        if array_api_compat.is_cupy_namespace(array_namespace):
            self.diagonal_inverse = array_namespace.asarray(self.diagonal_inverse)

    def solve(self, vector):
        return self.diagonal_inverse * vector


class CupyCSRLSVQR(SparseSolver):
    """"cuSolverSP CSR-LS-V-QR wrapped through cupy."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        if not array_api_compat.is_cupy_namespace(array_namespace):
            raise ValueError("Only cupy namespace is currently supported.")
        self.matrix = csp.csr_matrix(self.matrix)

    def solve(self, vector):
        out = cupy_spla.spsolve(self.matrix, vector)
        # Fix return shape for matrices
        if vector.ndim == 2 and out.ndim == 1:
            out = out[:, None]
        return out


@add_solver
class DenseInverse(DenseSolver):
    """Dense inversion solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.matrix_inverse = sla.inv(matrix.toarray())
        array_namespace = array_namespace
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.solver = solver

    def solve(self, vector):
        return self.matrix_inverse @ vector


@add_solver
class BlockInverse(BandedSolver):
    """Block inversion solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        from dedalus.tools.sparse import same_dense_block_diag
        self.array_namespace = array_namespace
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        # Check separability
        self.solver = solver
        if solver is None:
            raise ValueError("Block solver requires a solver object.")
        if solver.domain.bases[-1].coupled:
            raise ValueError("Block solver requires uncoupled problems.")
        block_size = b = len(solver.problem.variables)
        # Produce inverse
        if block_size == 1:
            # Special-case diagonal matrices
            self.matrix_inv_diagonal = 1 / matrix.todia().data[0]
            self.solve = self._solve_diag
        else:
            # Covert to BSR to extract blocks
            bsr_matrix = matrix.tobsr(blocksize=(b, b))
            # Compute block inverses
            inv_blocks = np.linalg.inv(bsr_matrix.data)
            self.matrix_inverse = same_dense_block_diag(list(inv_blocks), format='csr')
            self.solve = self._solve_block

    def _solve_block(self, vector):
        return self.matrix_inverse @ vector

    def _solve_diag(self, vector):
        return self.matrix_inv_diagonal * vector


@add_solver
class ScipyDenseLU(DenseSolver):
    """Scipy dense LU factorized solve."""

    def __init__(self, matrix, array_namespace=np, solver=None):
        self.array_namespace = array_namespace
        if not array_api_compat.is_numpy_namespace(array_namespace):
            raise ValueError("Only numpy namespace is currently supported.")
        self.solver = solver
        self.LU = sla.lu_factor(matrix.toarray(), check_finite=False)

    def solve(self, vector):
        return sla.lu_solve(self.LU, vector, check_finite=False)


class Woodbury(SparseSolver):
    """Solve top & right bordered matrix using Woodbury formula."""

    config = {'bc_top': True}

    def __init__(self, matrix, subproblem, matsolver):
        self.matrix = matrix
        self.matsolver = matsolver
        self.update_rank = R = subproblem.update_rank
        # Form Woodbury factors
        self.U = U = np.zeros((matrix.shape[0], 2*R), dtype=matrix.dtype)
        self.V = V = np.zeros((2*R, matrix.shape[1]), dtype=matrix.dtype)
        # Remove top border, leaving upper left subblock
        U[:R, :R] = np.identity(R)
        V[:R, R:] = matrix[:R, R:].toarray()
        # Remove right border, leaving upper right and lower right subblocks
        U[R:-R, R:] = matrix[R:-R, -R:].toarray()
        V[-R:, -R:] = np.identity(R)
        self.A = matrix - sp.csr_matrix(U) @ sp.csr_matrix(V)
        # Solve A using specified matsolver
        self.A_matsolver = matsolver(self.A)
        self.Ainv = self.A_matsolver.solve
        self.Ainv_U = self.Ainv(U)
        # Solve S using scipy dense inverse
        S = np.identity(2*R) + V @ self.Ainv_U
        self.Sinv_ = sla.inv(S)
        self.Sinv = lambda Y, Sinv=self.Sinv_: Sinv @ Y

    def solve(self, Y):
        Ainv_Y = self.Ainv(Y)
        return Ainv_Y - self.Ainv_U @ self.Sinv(self.V @ Ainv_Y)


woodbury_matsolvers = {}
for name, matsolver in matsolvers.items():
    woodbury_matsolvers['woodbury' + name] = partial(Woodbury, matsolver=matsolver)
matsolvers.update(woodbury_matsolvers)

