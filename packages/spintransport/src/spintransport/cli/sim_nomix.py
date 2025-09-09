
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
#
# Module: spintransport.cli.sim_nomix
# Brief : Time-domain simulation with diagonal Kohn–Luttinger (no HH–LH mixing)
#         and *with* effective Rashba coupling active.
# Project: spintransport-suite
# Authors: Jorge Luis Beltran Diaz and Leovildo Diago Cisneros
"""
Run a time-domain simulation of |psi(y,t;E)|^2 using a **no-mixing** Kohn-Luttinger
Hamiltonian (4×4 diagonal: HH and LH decoupled in KL), **plus effective Rashba**
coupling (which can mix HH/LH where the Rashba mask is non-zero, e.g., in the barrier).

Outputs (in --outdir):
- meta.json    : parameters (dy_A, dt_fs, yL/yR, Lb_A, Vb_eV, gamma1..3, beta_eff_eVA, mode)
- psi.npy      : complex array (4*ny, nt, nE)
- E_eV.npy     : energy axis (nE,)
- T.npy, R.npy : per-component transmission/reflection (4, nE)
- Ttot.npy, Rtot.npy : totals
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import numpy as np

from spintransport.physics import st
from spintransport.physics import wavepackets
from spintransport.physics.hamiltonian import (
    barrier_mask, 
    potential_matrix,
    kohn_luttinger_hamiltonian,
    rashba_hamiltonian
)
from spintransport.analysis.transmission import transmission_reflection


# =================
# Unit helpers (au)
# =================
# Moved to st.py - use directly


# =========================
# CLI and simulation driver
# =========================
@dataclass
class SimConfig:
    L_A: float
    T_fs: float
    dy_A: float
    dt_fs: float
    E_min_eV: float
    E_max_eV: float
    nE: int
    gamma1: float
    gamma2: float
    gamma3: float
    Lb_A: float
    Vb_eV: float
    beta_eff_eVA: float
    outdir: Path
    kz_expect: float


def parse_args() -> SimConfig:
    p = argparse.ArgumentParser(description="spintransport simulation (KL + Rashba, CN time evolution)")

    p.add_argument("--L_A", type=float, required=True, help="Total device length (Å).")
    p.add_argument("--T_fs", type=float, required=True, help="Total simulated time (fs).")
    p.add_argument("--dy_A", type=float, required=True, help="Grid spacing (Å).")
    p.add_argument("--dt_fs", type=float, required=True, help="Time step (fs).")

    p.add_argument("--E_min", type=float, required=True, help="Minimum injection energy (eV).")
    p.add_argument("--E_max", type=float, required=True, help="Maximum injection energy (eV).")
    p.add_argument("--nE", type=int, required=True, help="Number of energies for linspace [E_min, E_max].")

    p.add_argument("--gamma1", type=float, required=True, help="Luttinger parameter γ1.")
    p.add_argument("--gamma2", type=float, required=True, help="Luttinger parameter γ2.")
    p.add_argument("--gamma3", type=float, required=True, help="Luttinger parameter γ3.")

    p.add_argument("--Lb_A", type=float, required=True, help="Barrier thickness (Å).")
    p.add_argument("--Vb_eV", type=float, required=True, help="Barrier height (eV).")
    p.add_argument("--beta_eff_eVA", type=float, required=True, help="Effective Rashba β ε_z (eV·Å).")

    p.add_argument("--outdir", type=Path, required=True, help="Output directory path.")
    p.add_argument("--kz_expect", type=float, default=0.0, help="⟨kz⟩ (au, typically 0.0).")

    a = p.parse_args()

    if a.E_max < a.E_min:
        p.error("E_max must be >= E_min")
    if a.nE < 1:
        p.error("nE must be >= 1")

    return SimConfig(
        L_A=a.L_A,
        T_fs=a.T_fs,
        dy_A=a.dy_A,
        dt_fs=a.dt_fs,
        E_min_eV=a.E_min,
        E_max_eV=a.E_max,
        nE=int(a.nE),
        gamma1=a.gamma1,
        gamma2=a.gamma2,
        gamma3=a.gamma3,
        Lb_A=a.Lb_A,
        Vb_eV=a.Vb_eV,
        beta_eff_eVA=a.beta_eff_eVA,
        outdir=a.outdir,
        kz_expect=a.kz_expect,
    )


def run_simulation(cfg: SimConfig) -> None:
    """
    Full simulation pipeline:
    1) Build grid/time / energies.
    2) Build Hamiltonian H = H_KL + H_R + V(y).
    3) CN precompute (L, R, LU(L)).
    4) Build ψ(t=0; E).
    5) Time-evolve all energies at once (multi-RHS solve per step).
    6) Compute T(E), R(E); export arrays and meta.
    """
    # --- Grid & time ---
    dy = st.angstrom(cfg.dy_A)
    dt = st.femtosecond(cfg.dt_fs)
    ny = int(st.angstrom(cfg.L_A) / dy)
    nt = int(st.femtosecond(cfg.T_fs) / dt)

    # Center and width of the packet in *grid indices*
    y0 = ny / 4.0
    sigma = ny * 0.05

    # Energies (eV & au)
    E_eV = np.linspace(cfg.E_min_eV, cfg.E_max_eV, cfg.nE)
    E_au = st.eV(E_eV)

    # --- Materials (effective masses via γ1, γ2) ---
    # m* in the usual KL reduced form along y for hh/lh
    m_eff_hh = np.full(ny, 1.0 / (cfg.gamma1 + cfg.gamma2), dtype=float)
    m_eff_lh = np.full(ny, 1.0 / (cfg.gamma1 - cfg.gamma2), dtype=float)

    # --- Barrier mask and potential ---
    mask_b, yL, yR = barrier_mask(ny, dy, cfg.Lb_A)
    H_V = potential_matrix(ny, cfg.Vb_eV, mask_b)

    # --- Hamiltonian pieces ---
    # Using with_mixing=False to ensure no HH-LH mixing in the Kohn-Luttinger Hamiltonian
    H_KL = kohn_luttinger_hamiltonian(ny, dy, cfg.gamma1, cfg.gamma2, cfg.gamma3, kz_expect=cfg.kz_expect, with_mixing=False)
    H_R = rashba_hamiltonian(ny, dy, cfg.beta_eff_eVA, mask_b)

    H = H_KL + H_R + H_V

    # Complex Absorption Potential (CAP)
    cap_A_default   = 0.1 * cfg.L_A                           # 10% del dominio por lado
    cap_eta_default = 0.5 * max(cfg.E_max_eV, cfg.Vb_eV)        # escala razonable
    H += st.cap_potential_matrix(
        ny, dy_A=cfg.dy_A,
        Lcap_A=cap_A_default,
        eta_eV=cap_eta_default,
        order=3, where="both"
    )

    # --- Crank–Nicolson operators ---
    _, R, LU = st.build_crank_nicolson_system(H, dt)

    # --- Initial condition for all energies ---
    psi0 = wavepackets.initial_wavepacket_bandmix(ny, y0, sigma, E_au, m_eff_hh, m_eff_lh)  # (4ny, nE)

    # --- Time evolution (full history) ---
    psi = st.evolve_crank_nicolson(LU, R, psi0, n_time_steps=nt, show_progress=True)

    # --- Observables ---
    T, Rcoef, Ttot, Rtot = transmission_reflection(psi, yL, yR, ny)

    # --- Export ---
    cfg.outdir.mkdir(parents=True, exist_ok=True)

    meta = {
        "L_A": float(cfg.L_A),
        "T_fs": float(cfg.T_fs),
        "dy_A": float(cfg.dy_A),
        "dt_fs": float(cfg.dt_fs),
        "E_min_eV": float(cfg.E_min_eV),
        "E_max_eV": float(cfg.E_max_eV),
        "nE": int(cfg.nE),
        "gamma1": float(cfg.gamma1),
        "gamma2": float(cfg.gamma2),
        "gamma3": float(cfg.gamma3),
        "Lb_A": float(cfg.Lb_A),
        "Vb_eV": float(cfg.Vb_eV),
        "beta_eff_eVA": float(cfg.beta_eff_eVA),
        "kz_expect": float(cfg.kz_expect),
        "yL": int(yL),
        "yR": int(yR),
        "notes": "Crank-Nicolson with LU(left), multi-RHS solve; basis [hh↑, lh↑, lh↓, hh↓].",
    }
    (cfg.outdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    np.save(cfg.outdir / "psi.npy", psi)          # (4*ny, nt, nE)
    np.save(cfg.outdir / "T.npy", T)              # (4, nE)
    np.save(cfg.outdir / "R.npy", Rcoef)          # (4, nE)
    np.save(cfg.outdir / "Ttot.npy", Ttot)        # (nE,)
    np.save(cfg.outdir / "Rtot.npy", Rtot)        # (nE,)
    np.save(cfg.outdir / "E_eV.npy", E_eV)

    print(f"\n[OK] Results written to: {cfg.outdir.resolve()}")


def main():
    cfg = parse_args()
    run_simulation(cfg)


if __name__ == "__main__":
    main()
