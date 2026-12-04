"""SSCHA minimisation: quantum vs classical statistics, EMT Al."""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

RY, BOHR, THZ = 13.605693, 0.529177210903, 4.135667696e-3
atoms = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 2))
nat = len(atoms); pos0 = atoms.get_positions(); calc = EMT()
fc = np.zeros((3*nat, 3*nat)); d = 0.01
for i in range(nat):
    for a in range(3):
        f = []
        for s in (+1, -1):
            p = pos0.copy(); p[i, a] += s*d
            t = atoms.copy(); t.positions = p; t.calc = calc
            f.append(t.get_forces().reshape(-1))
        fc[3*i+a] = -(f[0]-f[1])/(2*d)
fc = 0.5*(fc+fc.T)
m = np.repeat(atoms.get_masses(), 3)
D = fc/np.sqrt(m[:, None]*m[None, :])/(RY*BOHR**2)
st = CC.Structure.Structure(); st.generate_from_ase_atoms(atoms)
dyn0 = Phonons(st, 1); dyn0.dynmats[0] = D

def minimize(T, cl, pop=60):
    ens = Ensemble(dyn0.Copy(), T, classical=cl)
    ens.generate(pop, evenodd=False)
    ens.compute_ensemble(calc, compute_stress=False)
    mini = SSCHA_Minimizer(); mini.set_ensemble(ens); mini.init(verbosity=False)
    try:
        mini.run(verbose=0)
        ok = True
    except Exception as exc:
        print(f"    run() stopped: {type(exc).__name__}")
        M = np.array(mini.dyn.dynmats[0], dtype=float)
        print(f"      finite={np.isfinite(M).all()} nan={int((~np.isfinite(M)).sum())} "
              f"absmax={np.nanmax(np.abs(M)):.3e}")
        Mr = np.nan_to_num(M)
        ev = np.linalg.eigvalsh(Mr)
        print(f"      eig min {ev.min(): .3e} max {ev.max(): .3e}")
        ok = False
    return mini.dyn, ok

for T in (600.0,):
    out = {}
    for cl in (False, True):
        d, ok = minimize(T, cl)
        try:
            w, _ = d.DiagonalizeSupercell()
            out[cl] = np.sort(np.abs(w))
            print(f"  T={T:.0f} K classical={cl}: f_max={out[cl].max()*RY/THZ:.4f} THz "
                  f"f_mean={out[cl][out[cl]>1e-3].mean()*RY/THZ:.4f} THz ok={ok}")
        except Exception as exc:
            print(f"  T={T:.0f} K classical={cl}: diagonalisation failed "
                  f"({type(exc).__name__})")
    if len(out) == 2:
        a, b = out[False], out[True]
        msk = a > 1e-3
        print(f"  --> max |f_q - f_cl| = {np.abs(b[msk]-a[msk]).max()*RY/THZ:.4f} THz, "
              f"relative {np.abs(b[msk]-a[msk]).max()/a[msk].max():.3e}")
