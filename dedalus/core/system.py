"""
Classes for systems of coefficients/fields.

"""

import numpy as np
import array_api_compat
from math import prod
from scipy import sparse

from ..tools.array import apply_sparse
from ..tools.cache import CachedMethod
from ..tools.general import unify


class CoeffSystem:
    """
    Contiguous buffer for data from all subproblems.

    Parameters
    ----------
    subproblems : list of Subproblem objects
        Subproblems to represent
    dtype : dtype
        Data type
    array_namespace : array namespace
        Array namespace

    Attributes
    ----------
    data : ndarray
        Contiguous buffer for data from all subproblems
    views : dict
        Nested dictionary of views for each subproblem and subsystem

    """

    def __init__(self, subproblems, dtype, array_namespace):
        xp = array_namespace
        # Build buffer
        total_size = sum(sp.LHS.shape[1]*len(sp.subsystems) for sp in subproblems)
        self.data = xp.zeros(total_size, dtype=dtype)
        # Build views
        i0 = i1 = 0
        self.views = views = {}
        self.starts = {}
        for sp in subproblems:
            views[sp] = views_sp = {}
            self.starts[sp] = i0
            # View for each individual subsystem
            i00 = i0
            for ss in sp.subsystems:
                i1 += sp.LHS.shape[1]
                views_sp[ss] = self.data[i0:i1]
                i0 = i1
            i11 = i1
            # View combining all subsystems as rows in a matrix
            if i11 - i00 > 0:
                views_sp[None] = self.data[i00:i11].reshape((sp.LHS.shape[1], -1))
            else:
                views_sp[None] = self.data[i00:i11].reshape((0, 0))

    def get_subdata(self, sp, ss=None):
        return self.views[sp][ss]

    def gather_inputs(self, fields):
        """Gather and precondition input-like field data for all subproblems at once (see Subproblem.gather_inputs)."""
        self._gather(tuple(fields), 'pre_right_pinv')

    def gather_outputs(self, fields):
        """Gather and precondition output-like field data for all subproblems at once (see Subproblem.gather_outputs)."""
        self._gather(tuple(fields), 'pre_left')

    def scatter_inputs(self, fields):
        """Precondition and scatter data to input-like fields for all subproblems at once (see Subproblem.scatter_inputs)."""
        fields = tuple(fields)
        matrix, targets = self._scatter_matrix(fields)
        values = apply_sparse(matrix, self.data[:, None], axis=0)[:, 0]
        for field, (start, stop, index) in zip(fields, targets):
            field.data.reshape(-1)[index] = values[start:stop]

    def _gather(self, fields, preconditioner):
        xp = array_api_compat.array_namespace(self.data)
        matrix = self._gather_matrix(fields, preconditioner)
        field_data = xp.concatenate([field.data.reshape(-1) for field in fields])
        apply_sparse(matrix, field_data[:, None], axis=0, out=self.data[:, None])

    @CachedMethod
    def _gather_matrix(self, fields, preconditioner):
        """Sparse matrix taking the fields' concatenated flat data to this buffer."""
        rows, cols, data = [], [], []
        for sp, start in self.starts.items():
            P = host_csr(getattr(sp, preconditioner)).tocoo()
            index = sp.buffer_index(fields)
            nss = index.shape[1]
            for j in range(nss):
                rows.append(start + P.row*nss + j)
                cols.append(index[P.col, j])
                data.append(P.data)
        shape = (self.data.size, sum(field.data.size for field in fields))
        return self._to_device(host_coo_to_csr(rows, cols, data, shape))

    @CachedMethod
    def _scatter_matrix(self, fields):
        """
        Sparse matrix taking this buffer to the scattered field entries, and for each field
        the (start, stop) of its entries in the product and their flat indices in the field.
        """
        rows, cols, data, positions = [], [], [], []
        size = 0
        for sp, start in self.starts.items():
            P = host_csr(sp.pre_right).tocoo()
            index = sp.buffer_index(fields)
            nss = index.shape[1]
            for j in range(nss):
                rows.append(size + P.row)
                cols.append(start + P.col*nss + j)
                data.append(P.data)
                positions.append(index[:, j])
                size += index.shape[0]
        matrix = host_coo_to_csr(rows, cols, data, (size, self.data.size))
        positions = np.concatenate(positions)
        # Order the product by position in the fields, so each field's entries are contiguous
        order = np.argsort(positions)
        matrix = matrix[order]
        positions = positions[order]
        if np.any(np.diff(positions) == 0):
            raise ValueError("Subsystems overlap in the field data.")
        xp = array_api_compat.array_namespace(self.data)
        offsets = np.cumsum([0] + [field.data.size for field in fields])
        bounds = np.searchsorted(positions, offsets)
        targets = [(bounds[i], bounds[i+1], xp.asarray(positions[bounds[i]:bounds[i+1]] - offsets[i])) for i in range(len(fields))]
        return self._to_device(matrix), targets

    def _to_device(self, matrix):
        if array_api_compat.is_cupy_array(self.data):
            import cupyx.scipy.sparse as csp
            matrix = csp.csr_matrix(matrix)
        return matrix.astype(self.data.dtype)


def host_coo_to_csr(rows, cols, data, shape):
    """Scipy CSR matrix from lists of COO index and data arrays."""
    concat = lambda arrays: np.concatenate(arrays) if arrays else np.zeros(0, dtype=int)
    return sparse.csr_matrix((concat(data), (concat(rows), concat(cols))), shape=shape)


def host_csr(matrix):
    """Scipy copy of a Scipy or Cupy sparse matrix."""
    if sparse.issparse(matrix):
        return matrix
    return matrix.get()


class FieldSystem(CoeffSystem):
    """
    Collection of fields alongside a CoeffSystem buffer for efficient pencil
    and group manipulation.

    Parameters
    ----------
    field_names : list of strings
        Names of fields to build
    domain : domain object
        Problem domain

    Attributes
    ----------
    data : ndarray
        Contiguous buffer for field coefficients
    fields : list
        Field objects
    nfields : int
        Number of fields in system
    field_dict : dict
        Dictionary of fields

    """

    def __init__(self, fields, subproblems):

        domain = unify_attributes(fields, 'domain')
        array_shapes = [coeff_layout.local_array_shape(f.subdomain) for f in fields]
        array_sizes = [prod(shape) for shape in array_shapes]
        buffer_size = sum(array_sizes)
        starts = np.cumsum(array_sizes) - array_sizes
        buffer = np.zeros(buffer_size, dtype=domain.dtype)

        flat_views = [buffer[start:start+size] for start, size in zip(starts, array_sizes)]
        self.array_views = [flat.reshape(shape) for flat, shape in zip(flat_views, array_shapes)]

        blocks = [sp.group_to_modes(var.bases)*sp.local_to_group(var.subdomain) for var in vars for sp in subproblems]
        self.perm = sparse_block_diag(blocks, format='csr')

        self.buffer = buffer
        self.group_buffer = buffer[:self.perm.shape[0]]
        self.field_buffer = buffer[:self.perm.shape[1]]

        # # Build fields
        # fields = [domain.new_field(name=fn) for fn in field_names]
        # nfields = len(fields)

        # # Allocate data for joined coefficients
        # super().__init__(nfields, domain)

        # # Attributes
        # self.domain = domain
        # self.field_names = field_names
        # self.fields = fields
        # self.nfields = nfields
        # self.field_dict = dict(zip(field_names, fields))

    # def __getitem__(self, name):
    #     """Return field corresponding to specified name."""
    #     return self.field_dict[name]

    # @classmethod
    # def from_fields(cls, fields):
    #     names = [field.name for field in fields]
    #     domain = unify(field.domain for field in fields)
    #     sys = FieldSystem(names, domain)
    #     sys.fields = fields
    #     sys.field_dict = dict(zip(names, fields))
    #     return sys

    def gather(self):
        """Copy fields into system buffer."""
        for field, view in zip(self.fields, self.array_views):
            view[:] = field['c']
        self.group_buffer[:] = self.perm * self.field_buffer

        # stride = self.nfields
        # for start, field in enumerate(self.fields):
        #     field.require_coeff_space()
        #     np.copyto(self.data[..., start::stride], field.data)

    def scatter(self):
        """Extract fields from system buffer."""
        self.field_buffer[:] = self.perm.T * self.group_buffer
        for field, view in zip(self.fields, self.array_views):
            field['c'] = view

        # stride = self.nfields
        # coeff_layout = self.domain.dist.coeff_layout
        # for start, field in enumerate(self.fields):
        #     field.preset_layout(coeff_layout)
        #     np.copyto(field.data, self.data[..., start::stride])

