# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.analysis.transmission
# Brief : Transmission and reflection calculations for spin transport simulations
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Transmission and reflection analysis for spin transport simulations.
"""

from __future__ import annotations

import numpy as np


def transmission_reflection(
    psi: np.ndarray, 
    left_end: int, 
    right_start: int, 
    ny: int
):
    """
    Compute per-component and total transmission/reflection from densities
    at final time step (last t index) relative to initial normalization.

    Parameters
    ----------
    psi : np.ndarray
        Shape (4*ny, nt, nE)
    left_end : int
        Left index up to which reflection is integrated (exclusive).
    right_start : int
        Right index from which transmission is integrated (inclusive).
    ny : int
        Grid size per component.

    Returns
    -------
    T, R, Ttot, Rtot
        T, R have shape (4, nE). Ttot, Rtot have shape (nE,).
    """
    _, nt, nE = psi.shape
    T = np.zeros((4, nE))
    R = np.zeros((4, nE))

    def comp_block(b):  # last time slice
        return psi[b * ny:(b + 1) * ny, nt - 1, :]

    for b in range(4):
        dens_final = np.abs(comp_block(b)) ** 2
        dens_init = np.abs(psi[b * ny:(b + 1) * ny, 0, :]) ** 2
        norm0 = dens_init.sum(axis=0) + 1e-30
        T[b] = dens_final[right_start:, :].sum(axis=0) / norm0
        R[b] = dens_final[:left_end, :].sum(axis=0) / norm0

    return T, R, T.sum(axis=0), R.sum(axis=0)
