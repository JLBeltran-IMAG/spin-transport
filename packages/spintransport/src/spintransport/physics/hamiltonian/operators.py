# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.physics.hamiltonian.operators
# Brief : Basic operators for Hamiltonian construction
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Basic operators and utility functions for Hamiltonian construction.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from spintransport.physics import st


def KY(
    ny: int,
    dy_au: float
) -> np.ndarray:
    """
    Hermitian k_y operator. Note: st.partial_derivative_operator(ny, dy, 1)
    equals 2*k_y by construction; we multiply by 1/2.
    """
    return 0.5 * st.partial_derivative_operator(ny, dy_au, order=1)


def KY_sparse(
    ny: int,
    dy_au: float
) -> sparse.spmatrix:
    """
    Sparse hermitian k_y operator.
    """
    # -i (E1 - E-1) / dy
    data = np.array([
        np.full(ny-1, -0.5j/dy_au, dtype=complex),
        np.full(ny-1, 0.5j/dy_au, dtype=complex)
    ])
    offsets = np.array([1, -1])
    return sparse.spdiags(data, offsets, ny, ny)


def KY2(
    ny: int,
    dy_au: float
) -> np.ndarray:
    """
    k_y^2 operator (already positive by construction).
    """
    return st.partial_derivative_operator(ny, dy_au, order=2)


def KY2_sparse(
    ny: int,
    dy_au: float
) -> sparse.spmatrix:
    """
    Sparse k_y^2 operator.
    """
    # -(E1 - 2I + E-1) / dy^2
    factor = 1.0 / (dy_au ** 2)
    data = np.array([
        np.full(ny-1, factor, dtype=complex),
        np.full(ny, -2.0*factor, dtype=complex),
        np.full(ny-1, factor, dtype=complex)
    ])
    offsets = np.array([1, 0, -1])
    return -sparse.spdiags(data, offsets, ny, ny)


def symmetrize(
    A: np.ndarray,
    D: np.ndarray
) -> np.ndarray:
    """
    Hermitian symmetrization ½ (A D + D A), useful when coefficients depend on y.
    
    Parameters
    ----------
    A, D : np.ndarray
        Matrices to symmetrize
        
    Returns
    -------
    np.ndarray
        Symmetrized result as a dense array
    """
    return 0.5 * (A @ D + D @ A)


def symmetrize_sparse(
    A: sparse.csr_matrix,
    D: sparse.csr_matrix
) -> sparse.csr_matrix:
    """
    Hermitian symmetrization ½ (A D + D A) for sparse matrices.
    
    Parameters
    ----------
    A, D : sparse.csr_matrix
        Sparse matrices to symmetrize
        
    Returns
    -------
    sparse.csr_matrix
        Symmetrized result as a sparse matrix
    """
    # Multiply sparse matrices with the sparse dot product
    AD = A @ D  # sparse matrix multiplication
    DA = D @ A  # sparse matrix multiplication
    # Return the symmetrized result and ensure it's a csr_matrix
    result = 0.5 * (AD + DA)
    # Convert to CSR format if needed
    return sparse.csr_matrix(result)


def barrier_mask(
    ny: int,
    dy_au: float,
    barrier_thickness_A: float,
    center_index: int | None = None
):
    """
    Calculate a mask array for a barrier in a 1D system.

    This function creates a rectangular mask array of ones and zeros, where ones represent
    the barrier region. The barrier is centered either at the middle of the system or at
    a specified center index.

    Parameters
    ----------
    ny : int
        The total number of points in the system.
    dy_au : float
        The spatial step size in atomic units.
    barrier_thickness_A : float
        The thickness of the barrier in Angstroms.
    center_index : int or None, optional
        The index where the barrier should be centered. If None, the barrier is centered
        in the middle of the system. Default is None.

    Returns
    -------
    tuple
        A tuple containing three elements:
        - mask : numpy.ndarray
            An array of shape (ny,) with ones in the barrier region and zeros elsewhere.
        - left : int
            The leftmost index of the barrier region.
        - right : int
            The rightmost index of the barrier region.

    Notes
    -----
    The barrier edges are determined by converting the barrier thickness from Angstroms
    to atomic units and dividing by the spatial step size. The function ensures the
    barrier region stays within the system boundaries [0, ny].
    """
    # Convert barrier thickness from Angstroms to atomic units
    Lb_au = st.angstrom(barrier_thickness_A)
    half = int(0.5 * Lb_au / dy_au)
    mid = ny // 2 if center_index is None else int(center_index)
    mask = np.zeros(ny, dtype=float)
    left = max(0, mid - half)
    right = min(ny, mid + half)
    mask[left:right] = 1.0

    return mask, left, right


def potential_matrix(
    ny: int,
    Vb_eV: float,
    mask1d: np.ndarray
) -> np.ndarray:
    """Create a potential matrix for a 4-band Hamiltonian with a bias voltage.

    This function constructs a block diagonal matrix representing the potential energy
    in a 4-band (E1+, HH+, LH+, SO+) Hamiltonian. The potential is applied according
    to a spatial mask and is repeated for each band.

    Parameters
    ----------
    ny : int
        Number of spatial points in the y direction
    Vb_eV : float
        Bias voltage value in electron volts
    mask1d : np.ndarray
        1D array mask defining the spatial distribution of the potential

    Returns
    -------
    np.ndarray
        Complex 4ny x 4ny matrix with the potential energy for each band
        in block diagonal form
    """
    # Use dense matrix operations
    V = st.eV(Vb_eV) * mask1d.astype(float)
    V_diag = np.diag(V)
    potential = np.zeros((4 * ny, 4 * ny), dtype=complex)

    for b in range(4):
        potential[b * ny:(b + 1) * ny, b * ny:(b + 1) * ny] = V_diag

    return potential


def potential_matrix_sparse(
    ny: int,
    Vb_eV: float,
    mask1d: np.ndarray
) -> sparse.csr_matrix:
    """Create a sparse potential matrix for a 4-band Hamiltonian with a bias voltage.

    This function constructs a block diagonal sparse matrix representing the potential energy
    in a 4-band (E1+, HH+, LH+, SO+) Hamiltonian. The potential is applied according
    to a spatial mask and is repeated for each band.

    Parameters
    ----------
    ny : int
        Number of spatial points in the y direction
    Vb_eV : float
        Bias voltage value in electron volts
    mask1d : np.ndarray
        1D array mask defining the spatial distribution of the potential

    Returns
    -------
    sparse.csr_matrix
        Sparse complex 4ny x 4ny matrix with the potential energy for each band
        in block diagonal form
    """
    # Create sparse diagonal matrix
    V = st.eV(Vb_eV) * mask1d.astype(float)
    V_diag = sparse.diags(V)
    
    # Create sparse matrix for the full potential using block_diag
    # We need to create a list of sparse matrices, one for each band
    blocks = []
    for _ in range(4):  # 4 bands
        blocks.append(V_diag)
    
    # Convert to CSR format for efficient operations
    potential = sparse.block_diag(blocks).tocsr()
    
    # Ensure the correct return type
    return sparse.csr_matrix(potential)
