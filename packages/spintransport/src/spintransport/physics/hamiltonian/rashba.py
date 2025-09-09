# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.physics.hamiltonian.rashba
# Brief : Rashba Hamiltonian for spin transport simulations
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Rashba Hamiltonian implementation for spin transport simulations.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from spintransport.physics import st
from .operators import KY, symmetrize


def rashba_hamiltonian(
    ny: int,
    dy_au: float,
    beta_eff_eVA: float,
    mask1d: np.ndarray
) -> np.ndarray:
    """
    Generate a Rashba-like effective Hamiltonian matrix with position-dependent coupling.

    This function constructs a 4ny x 4ny Hamiltonian matrix representing the Rashba spin-orbit
    coupling effect in a system with ny spatial points. The coupling is only active in regions
    where mask1d equals 1.

    Parameters
    ----------
    ny : int
        Number of points in the y direction (spatial grid size)
    dy_au : float
        Grid spacing in atomic units (Bohr)
    beta_eff_eVA : float
        Rashba coupling strength in eV·Å units
    mask1d : np.ndarray
        1D array of length ny specifying regions where Rashba coupling is active (1)
        or inactive (0)

    Returns
    -------
    numpy.ndarray
        Complex 4ny x 4ny Hamiltonian matrix representing the Rashba coupling

    Notes
    -----
    The Hamiltonian is constructed using a y-dependent Rashba coefficient β_eff and
    implements Hermitian symmetrization with k_y operator: K = ½(β k_y + k_y β).
    The matrix structure corresponds to a 4-band model with specific coupling patterns
    between different bands using √3/2 and unit factors.

    The returned matrix has the following block structure:
    [[ 0       -i√3/2K   0        0     ]
     [ i√3/2K   0       -iK       0     ]
     [ 0        0        0      -i√3/2K ]
     [ 0        0        i√3/2K   0     ]]

    where K is the symmetrized momentum-position operator product.
    """
    ky = KY(ny, dy_au)
    Beta = np.diag(st.alpha_eVA_to_au(beta_eff_eVA) * mask1d.astype(float))  # Ha·Bohr
    K = symmetrize(Beta, ky)

    i = 1j
    s3 = np.sqrt(3.0) / 2.0
    H = np.zeros((4 * ny, 4 * ny), dtype=complex)

    H[0 * ny:1 * ny, 1 * ny:2 * ny] = -i * s3 * K
    H[1 * ny:2 * ny, 0 * ny:1 * ny] = +i * s3 * K

    H[1 * ny:2 * ny, 2 * ny:3 * ny] = -i * K
    H[2 * ny:3 * ny, 1 * ny:2 * ny] = +i * K

    H[2 * ny:3 * ny, 3 * ny:4 * ny] = -i * s3 * K
    H[3 * ny:4 * ny, 2 * ny:3 * ny] = +i * s3 * K

    return H
