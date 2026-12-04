"""SSCHA by resampling: regenerate the ensemble from the current dyn every cycle.

In classical mode the ensemble cannot be reweighted (no classical Upsilon inside
cellconstructor), so the fixed point is obtained by resampling instead of importance
sampling. Each cycle runs a few minimiser steps and then rebuilds the ensemble.
"""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

RY, BOHR = 13.605693, 0.529177210903


class _Stop(Exception):
    pass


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


def sscha_resampled(dyn0, calc, T, classical, cycles=4, steps=3, pop=150):
    dyn = dyn0.Copy()
    for c in range(cycles):
        ens = Ensemble(dyn.Copy(), T, classical=classical)
        ens.generate(pop, evenodd=False)
        ens.compute_ensemble(calc, compute_stress=False)
        mini = SSCHA_Minimizer()
        mini.set_ensemble(ens)
        mini.minimization_algorithm = "sd"
        mini.min_step_dyn = 0.1
        mini.population = pop
        mini.init(verbosity=False)
        counter = {"n": 0}

        def post(m, counter=counter):
            counter["n"] += 1
            if counter["n"] >= steps:
                raise _Stop()

        try:
            mini.run(verbose=0, custom_function_post=post)
        except _Stop:
            pass
        except Exception as exc:                      # noqa: BLE001
            print(f"      cycle {c}: {type(exc).__name__}")
            break
        dyn = mini.dyn.Copy()
        w, _ = dyn.DiagonalizeSupercell()
        print(f"      cycle {c}: f_max = {np.abs(w).max():.5f}")
    return dyn


def main():
    atoms, dyn0 = build_al()
    calc = EMT()
    w0, _ = dyn0.DiagonalizeSupercell()
    print(f"harmonic: f_max = {np.abs(w0).max():.5f}")

    T = 600.0
    out = {}
    for cl in (False, True):
        print(f"  T={T:.0f} K classical={cl}")
        dyn = sscha_resampled(dyn0, calc, T, cl)
        w, _ = dyn.DiagonalizeSupercell()
        out[cl] = np.sort(np.abs(w))
        print(f"    final f_max = {out[cl].max():.5f}")
    if len(out) == 2:
        msk = out[False] > 1e-4
        d = np.abs(out[True][msk] - out[False][msk])
        print(f"  --> T={T:.0f} K: max |dq-dc| = {d.max():.5f}, "
              f"relative = {d.max() / out[False][msk].max():.3e}, "
              f"mean relative = {d.mean() / out[False][msk].mean():.3e}")


if __name__ == "__main__":
    main()