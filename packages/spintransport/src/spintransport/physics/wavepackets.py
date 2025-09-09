# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.physics.wavepackets
# Brief : Initial wavepacket construction for spin transport simulations
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Initial wavepacket construction for spin transport simulations.
"""

from __future__ import annotations

import numpy as np
from spintransport.physics import st


def initial_wavepacket_bandmix(
    ny: int,
    y0: float,
    sigma: float,
    energies_au: np.ndarray,
    m_eff_hh: np.ndarray | float,
    m_eff_lh: np.ndarray | float,
    lead_fraction: float = 0.2,
) -> np.ndarray:
    """
    Build a 4-component spinor wave packet at t=0 with energy-resolved columns.

    Components order: [hh↑, lh↑, lh↓, hh↓], each of length ny stacked vertically.
    The injection wavenumbers are taken energy-by-energy and assumed y-independent.

    Parameters
    ----------
    ny : int
        Number of grid points per component.
    y0 : float
        Packet center (grid units, consistent with how you build `y = arange(ny)`).
    sigma : float
        Packet width (grid units).
    energies_au : np.ndarray
        Injection energies in atomic units, shape (nE,).
    m_eff_hh, m_eff_lh : np.ndarray | float
        Effective masses. If arrays (shape (ny,)), a scalar reference mass is built
        by averaging over the left `lead_fraction` of the domain (lead injection).
        If scalars, they are used directly.
    lead_fraction : float
        Fraction of the left domain used to average masses when arrays are provided.

    Returns
    -------
    np.ndarray
        ψ0 with shape (4*ny, nE), complex.
    """
    def _mass_ref(m):
        if np.ndim(m) == 0:
            return float(m)
        # 1D profile → average over left lead
        n_left = max(1, int(ny * lead_fraction))
        return float(np.mean(np.asarray(m)[:n_left]))

    m_hh_ref = _mass_ref(m_eff_hh)
    m_lh_ref = _mass_ref(m_eff_lh)

    # k(E) = sqrt(2 m* E)  → vectors of shape (nE,)
    k_hh = np.sqrt(2.0 * m_hh_ref * energies_au)
    k_lh = np.sqrt(2.0 * m_lh_ref * energies_au)

    y = np.arange(ny)
    hh_up = st.gaussian_packet(y, y0, sigma, k_hh, conj=False)  # (ny, nE)
    lh_up = st.gaussian_packet(y, y0, sigma, k_lh, conj=False)  # (ny, nE)
    lh_dn = st.gaussian_packet(y, y0, sigma, k_lh, conj=True)   # (ny, nE)
    hh_dn = st.gaussian_packet(y, y0, sigma, k_hh, conj=True)   # (ny, nE)

    # Gentle normalization for a localized packet, equally split across components
    norm_total = 2.0 / (np.pi * sigma ** 2) ** 0.25
    norm_spinor = 0.25

    hh_up *= norm_total * norm_spinor
    lh_up *= norm_total * norm_spinor
    lh_dn *= norm_total * norm_spinor
    hh_dn *= norm_total * norm_spinor

    psi0 = np.zeros((4 * ny, energies_au.size), dtype=complex)
    psi0[0 * ny:1 * ny, :] = hh_up
    psi0[1 * ny:2 * ny, :] = lh_up
    psi0[2 * ny:3 * ny, :] = lh_dn
    psi0[3 * ny:4 * ny, :] = hh_dn
    return psi0
