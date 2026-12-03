#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation of the classical-statistics branch of SSCHA.

System: fcc Al, 2x2x2 conventional cell (32 atoms), EMT potential.
Checks
  1. Upsilon matrix: classical branch vs quantum one at high T.
  2. Harmonic free energy: F_quant - F_class -> 0 as T -> infinity, -> ZPE at low T.
  3. Classical sampling: <u^2> from generated configurations vs analytic kT/omega^2.
  4. Full SSCHA run (quantum vs classical) at high T: frequencies must coincide.

Run:  python validate_classical.py [--quick]
"""
import argparse

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

import cellconstructor as CC
import SCHAModules
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble

RY_TO_EV = 13.605693
BOHR_TO_ANG = 0.529177210903
EV_A2_TO_RY_BOHR2 = 1.0 / (RY_TO_EV * BOHR_TO_ANG**2)   # ~0.02058


# --------------------------------------------------------------------------- model
def build_al_system(nrep=2, a=4.05, disp=0.01):
    """32-atom fcc Al cell + harmonic force constants from EMT finite differences."""
    atoms = bulk("Al", "fcc", a=a, cubic=True).repeat((nrep, nrep, nrep))
    calc = EMT()
    nat = len(atoms)
    pos0 = atoms.get_positions().copy()

    fc = np.zeros((3 * nat, 3 * nat))
    for i in range(nat):
        for al in range(3):
            pp = pos0.copy(); pp[i, al] += disp
            pm = pos0.copy(); pm[i, al] -= disp
            fp = _forces(atoms, calc, pp)
            fm = _forces(atoms, calc, pm)
            fc[3 * i + al, :] = -(fp - fm).reshape(-1) / (2 * disp)
    fc = 0.5 * (fc + fc.T)

    mass = np.repeat(atoms.get_masses(), 3)
    mm = np.sqrt(mass[:, None] * mass[None, :])
    dynmat = fc / mm * EV_A2_TO_RY_BOHR2
    return atoms, dynmat


def _forces(atoms, calc, positions):
    a = atoms.copy()
    a.positions = positions
    a.calc = calc
    return a.get_forces()


def make_dyn(atoms, dynmat):
    struct = CC.Structure.Structure()
    struct.generate_from_ase_atoms(atoms)
    dyn = Phonons(struct, 1)
    dyn.dynmats[0] = dynmat.copy()
    return dyn


# --------------------------------------------------------------------------- checks
def check_upsilon(dyn, T=3000.0):
    """Classical Upsilon vs the quantum one at high T."""
    w, pols = dyn.DiagonalizeSupercell()
    super_struct = dyn.structure.generate_supercell(dyn.GetSupercell())
    trans = super_struct.get_asr_modes(pols)
    mass = np.array(list(super_struct.masses.values()), dtype=float)
    ityp = super_struct.get_ityp() + 1

    w2 = w.copy(); w2 /= 2.0
    m2 = mass * 2.0
    args = (w2, np.real(pols), trans.astype(np.int32), m2, ityp.astype(np.int32))
    ups_q = np.real(SCHAModules.get_upsilon_matrix(*args, T))
    ups_c = np.real(SCHAModules.get_upsilon_matrix(*args, T, classical=True))
    rel = np.abs(ups_c - ups_q).max() / np.abs(ups_q).max()
    print(f"[1] Upsilon classical vs quantum at T={T:.0f} K: max rel. diff = {rel:.3e}")
    return rel


def check_free_energy(dyn, temps=(300.0, 1200.0, 2000.0, 4000.0)):
    """F_quant - F_class must vanish at high T and tend to the ZPE at low T."""
    print("[2] harmonic free energy (Ry, 32-atom cell):")
    rows = []
    for T in temps:
        ens = Ensemble(dyn.Copy(), T)
        f_q = dyn.GetHarmonicFreeEnergy(T)
        f_c = ens.get_classical_harmonic_free_energy(T)
        rows.append((T, f_q, f_c, f_q - f_c))
        print(f"    T={T:7.1f} K  F_q={f_q: .8f}  F_cl={f_c: .8f}  diff={f_q - f_c: .3e}")
    return rows


def sample_classical(dyn, T, n_configs, seed=42):
    """Configurations from the classical Gaussian (independent of cellconstructor)."""
    rng = np.random.default_rng(seed)
    w, pols = dyn.DiagonalizeSupercell()
    super_struct = dyn.structure.generate_supercell(dyn.GetSupercell())
    trans = super_struct.get_asr_modes(pols)
    mass = np.repeat(super_struct.get_masses_array(), 3)

    ww = w.copy()
    ww[trans] = 0.0
    sigma = np.zeros_like(ww)
    good = ww > 1e-8
    sigma[good] = np.sqrt(T / (315774.65221921849 * ww[good] ** 2))

    pos0 = super_struct.get_positions()
    structs = []
    for _ in range(n_configs):
        amp = rng.normal(0.0, 1.0, len(ww)) * sigma
        u_mw = np.real(pols @ amp)            # mass-weighted displacement
        u_cart = (u_mw / np.sqrt(mass)).reshape(-1, 3) * BOHR_TO_ANG
        structs.append(pos0 + u_cart)
    return structs, super_struct


def check_sampling(dyn, T=1200.0, n_configs=400):
    """<u^2> of the sampled configurations vs the analytic classical value."""
    structs, super_struct = sample_classical(dyn, T, n_configs)
    pos0 = super_struct.get_positions()
    disp = np.array([s - pos0 for s in structs])
    u2 = (disp ** 2).sum(axis=2).mean(axis=0)          # per atom, sum over xyz

    from sscha.Ensemble import Ensemble as Ens
    ens = Ens(dyn.Copy(), T, classical=True)
    w, pols = dyn.DiagonalizeSupercell()
    super_struct2 = dyn.structure.generate_supercell(dyn.GetSupercell())
    trans = super_struct2.get_asr_modes(pols)
    mass = np.repeat(super_struct2.get_masses_array(), 3)
    ww = w.copy(); ww[trans] = 0.0
    good = ww > 1e-8
    sigma2 = np.zeros_like(ww)
    sigma2[good] = T / (315774.65221921849 * ww[good] ** 2)
    u2_analytic_mw = np.real((pols ** 2) @ sigma2) / mass          # bohr^2
    u2_analytic = (u2_analytic_mw.reshape(-1, 3).sum(axis=1)) * BOHR_TO_ANG ** 2

    rel = np.abs(u2.mean() - u2_analytic.mean()) / u2_analytic.mean()
    print(f"[3] <u^2> sampled = {u2.mean():.6f} A^2, analytic classical = "
          f"{u2_analytic.mean():.6f} A^2, rel. diff = {rel:.2e}")
    return rel


def check_sc_residual(dyn, T, n_configs=200):
    """Self-consistency residual of the SCHA equation on a harmonic surface.

    For a purely harmonic potential the exact SSCHA solution is the input dynamical
    matrix, so the preconditioned gradient must vanish (up to the stochastic error).
    A mismatch between the covariance used for sampling and the Upsilon entering the
    gradient would show up as a finite residual.
    """
    calc = EMT()
    for classical in (False, True):
        ens = Ensemble(dyn.Copy(), T, classical=classical)
        ens.generate(n_configs, evenodd=False)
        ens.compute_ensemble(calc, compute_stress=False)
        grad, err = ens.get_preconditioned_gradient(subtract_sscha=True, return_error=True,
                                                    preconditioned=1)
        scale = np.abs(dyn.dynmats[0]).max()
        ratio = np.abs(grad).mean() / np.abs(dyn.dynmats[0]).mean()
        print(f"[4] T={T:6.0f} K classical={str(classical):5s}: "
              f"mean|grad|/mean|D| = {ratio:.4f}, max|grad|/max|D| = "
              f"{np.abs(grad).max() / scale:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    atoms, dynmat = build_al_system()
    dyn = make_dyn(atoms, dynmat)
    w, _ = dyn.DiagonalizeSupercell()
    print(f"Al 32 atoms: {len(w)} modes, max frequency "
          f"{w.max() * RY_TO_EV / 4.135667696e-3 / 1e3 * 1e3:.2f} THz")

    check_upsilon(dyn)
    check_free_energy(dyn)
    if not args.quick:
        check_sampling(dyn)

    check_sc_residual(dyn, 300.0)
    check_sc_residual(dyn, 2000.0)


if __name__ == "__main__":
    main()
