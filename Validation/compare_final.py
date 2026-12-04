#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final comparison: quantum vs classical SSCHA spectra, EMT Al.

Prediction: at 600 K (theta_D ~ 430 K) the spectra differ by a few percent, at
300 K by ~10-20 %, and the difference must shrink monotonically with T.
"""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

RY, BOHR = 13.605693, 0.529177210903


def build_al(nrep=2, a=4.05, disp=0.01):
    atoms = bulk("Al", "fcc", a=a, cubic=True).repeat((nrep,) * 3)
    calc = EMT()
    nat = len(atoms)
    pos0 = atoms.get_positions().copy()
    fc = np.zeros((3 * nat, 3 * nat))
    for i in range(nat):
        for al in range(3):
            f = []
            for s in (+1, -1):
                p = pos0.copy()
                p[i, al] += s * disp
                t = atoms.copy()
                t.positions = p
                t.calc = calc
                f.append(t.get_forces().reshape(-1))
            fc[3 * i + al, :] = -(f[0] - f[1]) / (2 * disp)
    fc = 0.5 * (fc + fc.T)
    m = np.repeat(atoms.get_masses(), 3)
    D = fc / np.sqrt(m[:, None] * m[None, :]) / (RY * BOHR ** 2)
    st = CC.Structure.Structure()
    st.generate_from_ase_atoms(atoms)
    dyn = Phonons(st, 1)
    dyn.dynmats[0] = D
    return atoms, dyn


def minimize(dyn0, calc, T, classical, pop=100, algo="sd", step=0.1):
    ens = Ensemble(dyn0.Copy(), T, classical=classical)
    ens.generate(pop, evenodd=False)
    ens.compute_ensemble(calc, compute_stress=False)
    mini = SSCHA_Minimizer()
    mini.set_ensemble(ens)
    mini.minimization_algorithm = algo
    mini.min_step_dyn = step
    mini.population = pop
    mini.init(verbosity=False)
    mini.run(verbose=0)
    w, _ = mini.dyn.DiagonalizeSupercell()
    return mini.dyn, np.sort(np.abs(w))


def main():
    atoms, dyn0 = build_al()
    calc = EMT()
    w_h, _ = dyn0.DiagonalizeSupercell()
    print(f"harmonic: f_max = {np.abs(w_h).max():.5f} (code units), "
          f"{len(w_h)} modes")

    rows = []
    for T in (300.0, 600.0):
        out = {}
        for cl in (False, True):
            dyn, w = minimize(dyn0, calc, T, cl)
            out[cl] = w
            print(f"  T={T:5.0f} K classical={cl!s:5s}: f_max = {w.max():.5f}, "
                  f"mean = {w[w > 1e-4].mean():.5f}, "
                  f"eig_min = {np.linalg.eigvalsh(dyn.dynmats[0]).min(): .2e}")
        msk = out[False] > 1e-4
        diff = np.abs(out[True][msk] - out[False][msk])
        rel_max = diff.max() / out[False][msk].max()
        rel_mean = diff.mean() / out[False][msk].mean()
        rows.append((T, out[False].max(), out[True].max(), rel_max, rel_mean))
        print(f"  --> T={T:.0f} K: max |dq - dc| = {diff.max():.5f}, "
              f"relative max = {rel_max:.3e}, relative mean = {rel_mean:.3e}")

    print("\nsummary (code units):")
    for T, fq, fc, rmax, rmean in rows:
        print(f"  T={T:5.0f} K  f_max(q)={fq:.4f}  f_max(cl)={fc:.4f}  "
              f"rel_max={rmax:.2e}  rel_mean={rmean:.2e}")


if __name__ == "__main__":
    main()