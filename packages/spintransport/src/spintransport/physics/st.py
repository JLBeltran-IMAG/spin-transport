# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.physics.st
# Brief : Core numerical operators (derivatives, Gaussian packets) and Crank–Nicolson time stepper.
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Numerical kernels used by the simulator (finite differences, evolution operator, solver).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg as spla
from scipy import sparse
from scipy.sparse import linalg as sp_linalg
from typing import overload


# ===========================
# Atomic units and converters
# ===========================
#: hbar in atomic units
HBAR_AU: float = 1.0

#: eV -> Hartree (atomic units of energy)
EV_TO_AU: float = 1.0 / 27.2114

#: Angstrom -> Bohr (atomic units of length)
ANGSTROM_TO_BOHR: float = 1.89

#: fs -> atomic units of time
FS_TO_AU: float = 41.35


@overload
def eV(x: float) -> float: ...
@overload
def eV(x: np.ndarray) -> np.ndarray: ...
def eV(x):  # type: ignore[override]
    return x * EV_TO_AU


@overload
def angstrom(x: float) -> float: ...
@overload
def angstrom(x: np.ndarray) -> np.ndarray: ...
def angstrom(x):
    return x * ANGSTROM_TO_BOHR


@overload
def femtosecond(x: float) -> float: ...
@overload
def femtosecond(x: np.ndarray) -> np.ndarray: ...
def femtosecond(x):
    return x * FS_TO_AU

def alpha_eVA_to_au(alpha_eVA: float) -> float:
    """Convert α (or β ε_z) from eV·Å to Hartree·Bohr (au)."""
    return alpha_eVA * EV_TO_AU * ANGSTROM_TO_BOHR

# =========================================
# Complex Absorbing Potential (CAP) helpers
# =========================================
def _cap_profile(
    ny: int,
    Lcap_A: float,
    dy_A: float,
    where: str = "both"
) -> np.ndarray:
    """
    Calculate a capping profile to smoothly suppress values at edges.

    This function creates a ramp-like profile that can be used to smoothly suppress 
    values at the edges of an array, useful for implementing boundary conditions.

    Parameters
    ----------
    ny : int
        Size of the output array.
    ny_A : float
        System length for unit conversion to array indices.
    dy_A : float
        Grid spacing in real units.
    where : str, optional
        Where to apply the capping profile. Options are:
        - 'both': Apply at both ends (default)
        - 'left': Apply only at left end
        - 'right': Apply only at right end

    Returns
    -------
    numpy.ndarray
        Array of shape (ny,) containing the capping profile, with values ranging
        from 0 to 1. Values are 0 at the edges (where capping is applied) and
        ramp up to 1 over the capping length.

    Notes
    -----
    The capping length in array indices is calculated by rounding Lcap_A/dy_A.
    If this results in a value <= 0, returns an array of zeros.
    """
    w = np.zeros(ny, float)
    ncap = int(max(1, round(Lcap_A / max(dy_A, 1e-30))))

    if ncap <= 0:
        return w

    if where in ("left", "both"):
        w[:ncap] = np.linspace(0.0, 1.0, ncap, endpoint=True)

    if where in ("right", "both"):
        ramp = np.linspace(0.0, 1.0, ncap, endpoint=True)
        w[-ncap:] = np.maximum(w[-ncap:], ramp[::-1])

    return w


def cap_potential_matrix(
    ny: int,
    dy_A: float,
    Lcap_A: float,
    eta_eV: float = 0.5,
    order: int = 3,
    where: str = "both"
) -> np.ndarray:
    """
    Generates a complex absorbing potential (CAP) matrix for spin transport calculations.

    The CAP matrix is used to prevent reflections at the boundaries of the simulation
    region by smoothly absorbing the wavefunction. The potential is applied at the edges
    of the system according to the 'where' parameter.

    Parameters
    ----------
    ny : int
        Number of grid points in the y direction.
    dy_A : float 
        Grid spacing in Angstroms.
    Lcap_A : float
        Length of the absorbing region in Angstroms.
    eta_eV : float, optional
        Strength of the absorbing potential in eV. Default is 0.5 eV.
    order : int, optional
        Power of the CAP profile function. Default is 3.
    where : str, optional
        Where to apply the CAP. Options are:
        - 'both': Apply CAP at both ends (default)
        - 'left': Apply CAP only at left end
        - 'right': Apply CAP only at right end

    Returns
    -------
    np.ndarray
        Complex absorbing potential matrix of shape (4*ny, 4*ny).
        The factor 4 accounts for electron/hole and spin up/down states.
        Returns zeros matrix if Lcap_A <= 0 or eta_eV <= 0.

    Notes
    -----
    The CAP matrix is constructed as H_CAP = -i*diag(W), where W(y) = η[w(y)]^n,
    with η being the strength (eta_eV), w(y) the spatial profile, and n the order.
    The matrix is block diagonal with 4 identical blocks for different spin/particle states.
    """
    if Lcap_A <= 0.0 or eta_eV <= 0.0:
        return np.zeros((4*ny, 4*ny), dtype=complex)

    w = _cap_profile(ny, Lcap_A, dy_A, where=where)
    w = w ** max(1, int(order))

    W_au = eV(float(eta_eV)) * w

    D = -1j * np.diag(W_au.astype(complex))

    Hcap = np.zeros((4*ny, 4*ny), dtype=complex)

    for b in range(4):
        Hcap[b*ny:(b+1)*ny, b*ny:(b+1)*ny] = D

    return Hcap


# =====================================
# Finite-difference derivative matrices
# =====================================
def partial_derivative_operator(
    ny: int,
    dy: float,
    order: int
) -> np.ndarray:
    """
    Returns the matrix representation of a partial derivative operator.

    This function constructs finite difference matrices for first and second order
    partial derivatives using central difference schemes.

    Parameters
    ----------
    ny : int
        Number of grid points in y direction
    dy : float
        Grid spacing in y direction
    order : int
        Order of the derivative (1 or 2)

    Returns
    -------
    np.ndarray
        Complex-valued matrix of shape (ny, ny) representing the partial derivative operator

    Notes
    -----
    For order=1, implements the first derivative using central difference:
        df/dy ≈ [f(y+dy) - f(y-dy)]/(2dy)

    For order=2, implements the second derivative using central difference:
        d²f/dy² ≈ [f(y+dy) - 2f(y) + f(y-dy)]/dy²

    Raises
    ------
    ValueError
        If order is not 1 or 2
    """
    if order == 1:
        # -i (E1 - E-1) / dy
        return -1j * (np.eye(ny, k=1, dtype=complex) - np.eye(ny, k=-1, dtype=complex)) / dy

    if order == 2:
        # -(E1 - 2I + E-1) / dy^2
        return -(
            np.eye(ny, k=1, dtype=complex)
            - 2.0 * np.eye(ny, dtype=complex)
            + np.eye(ny, k=-1, dtype=complex)
        ) / (dy ** 2)

    raise ValueError("order must be 1 or 2")


# ========================
# Wave-packet construction
# ========================
def gaussian_packet(
    y: np.ndarray,
    y0: float,
    sigma: float,
    k: np.ndarray | float,
    conj: bool = False
) -> np.ndarray:
    """
    Create a Gaussian wave packet with a specified wave vector.

    The function generates a Gaussian wave packet of the form:
        ψ(y) = exp(-(y-y0)²/(2 sigma²)) * exp(ik(y-y0))

    Parameters
    ----------
    y : numpy.ndarray
        Spatial coordinates where the wave packet is evaluated
    y0 : float
        Center position of the Gaussian packet
    sigma : float
        Width (standard deviation) of the Gaussian envelope
    k : numpy.ndarray or float
        Wave vector(s) of the plane wave component
    conj : bool, optional
        If True, multiply the result by i. Default is False

    Returns
    -------
    numpy.ndarray
        Complex-valued array representing the Gaussian wave packet.
        If k is an array, the output shape is (len(y), len(k))
        If k is a float, the output shape is (len(y), 1)

    Notes
    -----
    The wave packet is normalized in the y-direction.
    """
    phase = np.exp(1j * np.multiply.outer(y - y0, np.atleast_1d(k)))
    env = np.exp(-((y - y0) ** 2) / (2.0 * sigma ** 2))[:, None]
    packet = env * phase
    return (1j * packet) if conj else packet


# ==================================
# Crank-Nicolson time-evolution (LU)
# ==================================
def build_crank_nicolson_system(
    hamiltonian: np.ndarray,
    dt_au: float
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Builds the Crank-Nicolson system matrices for time evolution.

    This function constructs the left and right-hand side matrices for the Crank-Nicolson
    method used in quantum time evolution, along with the LU decomposition of the left matrix.

    The Crank-Nicolson method is based on the equation:
    (I + i*Δt/2 * H)ψ(t+Δt) = (I - i*Δt/2 * H)ψ(t)

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        The Hamiltonian matrix of the system
    dt_au : float
        Time step in atomic units

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, tuple[numpy.ndarray, numpy.ndarray]]
        A tuple containing:
        - left: The (I + i*Δt/2 * H) matrix
        - right: The (I - i*Δt/2 * H) matrix
        - (lu, piv): LU decomposition of the left matrix for efficient solving
    """
    n = hamiltonian.shape[0]
    I = sparse.identity(n, dtype="complex", format="csc")
    c = 1j * (dt_au * 0.5)  # i Δt / 2

    # Convert hamiltonian to sparse CSC format always
    H_sparse = sparse.csc_matrix(hamiltonian)

    left  = I + c * H_sparse
    right = I - c * H_sparse

    lu = sp_linalg.splu(left)
    return left, right, lu


def evolve_crank_nicolson(
    lu: tuple[np.ndarray, np.ndarray],
    right: np.ndarray,
    psi0: np.ndarray,
    n_time_steps: int,
    show_progress: bool = True
) -> np.ndarray:
    """"
    Evolves a quantum state using the Crank-Nicolson method for time propagation.

    The Crank-Nicolson method is an implicit method for solving partial differential equations,
    combining forward and backward Euler methods to achieve second-order accuracy in time.

    Parameters
    ----------
    lu : tuple[np.ndarray, np.ndarray]
        A tuple containing the LU decomposition matrix and pivot indices from scipy.linalg.lu_factor
    right : np.ndarray
        The right-hand side matrix of the Crank-Nicolson equation
    psi0 : np.ndarray
        Initial wavefunction array of shape (N, nE) where N is the number of spatial points
        and nE is the number of energy points
    n_time_steps : int
        Number of time steps for the evolution
    show_progress : bool, optional
        Whether to display a progress bar during computation (default is True)

    Returns
    -------
    np.ndarray
        Time-evolved wavefunction array of shape (N, n_time_steps, nE)

    Notes
    -----
    The function applies Dirichlet boundary conditions (psi = 0) at both ends of the spatial grid
    during each time step.
    """
    N, nE = psi0.shape
    psi = np.zeros((N, n_time_steps, nE), dtype=complex)
    psi[:, 0, :] = psi0

    # lu is now a SuperLU object from scipy.sparse.linalg.splu
    lu_solver: sp_linalg.SuperLU = lu  # type: ignore
    # --- Dirichlet BC en extremos ---
    def _enforce_dirichlet(t_idx: int) -> None:
        psi[0, t_idx, :] = 0.0
        psi[-1, t_idx, :] = 0.0

    for t in range(1, n_time_steps):
        rhs = right @ psi[:, t - 1, :]
        # Resolver para cada energía (columna)
        for e in range(nE):
            psi[:, t, e] = lu_solver.solve(rhs[:, e])

        # aplicar Dirichlet
        _enforce_dirichlet(t)

        if show_progress:
            frac = t / (n_time_steps - 1 if n_time_steps > 1 else 1)
            bar = int(50 * frac)
            print(f"\rTime-stepping: [{'#' * bar}{'-' * (50 - bar)}] {int(100 * frac)}%", end="")

    if show_progress:
        print("\nDone.")

    return psi

