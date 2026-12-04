#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantum vs classical statistics on EMT Al.

Test A (normalisation-free): at the SAME dynamical matrix and temperature the two
ensembles must give the same preconditioned gradient at high T (coth -> 1) and
different ones at low T (zero-point motion).
Test B: full SSCHA minimisation through the library minimiser for both statistics;
the final spectra must coincide at high T.
"""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

RY_TO_EV = 13.605693
BOHR = 0.529177210903
THZ = 4.135667696e-3          # eV per THz


def build_al(nrep=2, a=4.05, disp=0.01):
    atoms = bulk("Al", "fcc", a=a, cubic=True).repeat((nrep,) * 3)
    calc = EMT()
    nat = len(atoms)
    pos0 = atoms.get_positions().copy()
    fc = np.zeros((3 * nat, 3 * nat))
    for i in range(nat):
        for al in range(3):
            pp, pm = pos0.copy(), pos0.copy()
            pp[i, al] += disp
            pm[i, al] -= disp
            f = []
            for pos in (pp, pm):
                tmp = atoms.copy()
                tmp.positions = pos
                tmp.calc = calc
                f.append(tmp.get_forces().reshape(-1))
            fc[3 * i + al, :] = -(f[0] - f[1]) / (2 * disp)
    fc = 0.5 * (fc + fc.T)
    m = np.repeat(atoms.get_masses(), 3)
    dynmat = fc / np.sqrt(m[:, None] * m[None, :]) / (RY_TO_EV * BOHR ** 2)
    struct = CC.Structure.Structure()
    struct.generate_from_ase_atoms(atoms)
    dyn = Phonons(struct, 1)
    dyn.dynmats[0] = dynmat
    return atoms, dyn


def gradient(dyn, T, classical, n_configs=200):
    ens = Ensemble(dyn.Copy(), T, classical=classical)
    ens.generate(n_configs, evenodd=False)
    ens.compute_ensemble(EMT(), compute_stress=False)
    grad, err = ens.get_preconditioned_gradient(subtract_sscha=True,
                                                return_error=True, preconditioned=1)
    return np.squeeze(grad), ens


def test_gradient(dyn, T, n_configs=200):
    gq, _ = gradient(dyn, T, False, n_configs)
    gc, _ = gradient(dyn, T, True, n_configs)
    scale = np.abs(gq).max()
    rel = np.abs(gc - gq).max() / scale
    ratio = np.abs(gc).mean() / np.abs(gq).mean()
    print(f"[A] T={T:6.0f} K: |g_cl - g_q|_max/|g_q|_max = {rel:.3e}, "
          f"mean|g_cl|/mean|g_q| = {ratio:.4f}, shape {gq.shape}")
    return rel


def minimize(dyn0, T, classical, pop=60):
    ens = Ensemble(dyn0.Copy(), T, classical=classical)
    ens.generate(pop, evenodd=False)
    ens.compute_ensemble(EMT(), compute_stress=False)
    mini = SSCHA_Minimizer()
    mini.set_ensemble(ens)
    mini.init(verbosity=False)
    if hasattr(mini, "max_pop"):
        mini.max_pop = pop
    try:
        mini.run(verbose=0)
    except Exception as exc:                              # noqa: BLE001
        print(f"    run() stopped: {type(exc).__name__}: {exc}")
    return mini.dyn


def main():
    atoms, dyn0 = build_al()
    w0, _ = dyn0.DiagonalizeSupercell()
    print(f"harmonic Al (32 atoms): f_max = {w0.max() * RY_TO_EV / THZ:.3f} THz, "
          f"{len(w0)} modes")

    for T in (300.0, 2000.0):
        test_gradient(dyn0, T)

    for T in (1500.0, 2000.0):
        print(f"\n[B] SSCHA minimisation at T = {T:.0f} K")
        dq = minimize(dyn0, T, False)
        dc = minimize(dyn0, T, True)
        wq, _ = dq.DiagonalizeSupercell()
        wc, _ = dc.DiagonalizeSupercell()
        mask = np.abs(wq) > 1e-3
        a = np.sort(np.abs(wq[mask]))
        b = np.sort(np.abs(wc[mask]))
        print(f"    f_max: quantum {a.max() * RY_TO_EV / THZ:.4f} THz, "
              f"classical {b.max() * RY_TO_EV / THZ:.4f} THz")
        print(f"    max |f_q - f_cl| = {np.abs(b - a).max() * RY_TO_EV / THZ:.4f} THz "
              f"(relative {np.abs(b - a).max() / a.max():.3e})")


if __name__ == "__main__":
    main()