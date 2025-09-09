# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.physics.hamiltonian.kohn_luttinger
# Brief : Kohn-Luttinger Hamiltonian for spin transport simulations
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Kohn-Luttinger Hamiltonian implementation for spin transport simulations.
"""

from __future__ import annotations
import numpy as np
from scipy import sparse
from spintransport.physics import st
from .operators import KY, KY2


def kohn_luttinger_hamiltonian(
    ny: int,
    dy_au: float,
    gamma1: float,
    gamma2: float,
    gamma3: float,
    kz_expect: float = 1.0,
    with_mixing: bool = True
) -> np.ndarray:
    """
    Build the Kohn-Luttinger Hamiltonian in the basis [hh up, lh up, lh down, hh down].

    Parameters
    ----------
    ny : int
        Number of points in the y-direction grid
    dy_au : float
        Grid spacing in atomic units
    gamma1 : float
        First Luttinger parameter
    gamma2 : float
        Second Luttinger parameter  
    gamma3 : float
        Third Luttinger parameter
    kz_expect : float, optional
        Expectation value of k_z operator (in inverse length atomic units).
        Defaults to 1.0. For symmetric ground subband, it is ~0.
    with_mixing : bool, optional
        Whether to include HH-LH mixing terms. If False, only diagonal terms are included.
        Defaults to True.

    Returns
    -------
    np.ndarray
        Complex Hermitian matrix of shape (4*ny, 4*ny) representing the Hamiltonian

    Notes
    -----
    The basis states are ordered as: heavy-hole up, light-hole up, light-hole down, heavy-hole down.
    gamma+ = gamma1 + gamma2
    gamma- = gamma1 - gamma2
    All calculations are performed in atomic units.
    
    Blocks pattern in simplified notation:
    - H11 ~ (hbar^2 gamma+)/2 * ky^2
    - H22 ~ (hbar^2 gamma-)/2 * ky^2  
    - H12 ~ (hbar^2 sqrt(3) gamma3 <kz>)/2 * ky
    - H13 ~ (hbar^2 sqrt(3) gamma2)/2 * ky^2
    Remaining entries follow by symmetry for 4x4 structure.
    """
    gamma_p = gamma1 + gamma2
    gamma_m = gamma1 - gamma2

    ky = KY(ny, dy_au)
    ky2 = KY2(ny, dy_au)

    H11 = (st.HBAR_AU ** 2) * 0.5 * gamma_p * ky2
    H22 = (st.HBAR_AU ** 2) * 0.5 * gamma_m * ky2
    
    H = np.zeros((4 * ny, 4 * ny), dtype=complex)

    # Diagonal blocks (always included)
    H[0 * ny:1 * ny, 0 * ny:1 * ny] = H11
    H[1 * ny:2 * ny, 1 * ny:2 * ny] = H22
    H[2 * ny:3 * ny, 2 * ny:3 * ny] = H22
    H[3 * ny:4 * ny, 3 * ny:4 * ny] = H11

    # Off-diagonal blocks (HH-LH mixing terms)
    if with_mixing:
        H13 = (st.HBAR_AU ** 2) * 0.5 * np.sqrt(3.0) * gamma2 * ky2
        H12 = (st.HBAR_AU ** 2) * 0.5j * np.sqrt(3.0) * gamma3 * kz_expect * ky
    
        # Off-diagonal pattern
        H[0 * ny:1 * ny, 1 * ny:2 * ny] = H12
        H[1 * ny:2 * ny, 0 * ny:1 * ny] = H12.conj().T

        H[0 * ny:1 * ny, 2 * ny:3 * ny] = H13
        H[2 * ny:3 * ny, 0 * ny:1 * ny] = H13.conj().T

        H[1 * ny:2 * ny, 3 * ny:4 * ny] = H13
        H[3 * ny:4 * ny, 1 * ny:2 * ny] = H13.conj().T

        H[2 * ny:3 * ny, 3 * ny:4 * ny] = -H12
        H[3 * ny:4 * ny, 2 * ny:3 * ny] = -H12.conj().T

    return H
