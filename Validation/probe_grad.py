"""Where does the classical leg go bad? Inspect the gradient itself."""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble

RY, BOHR = 13.605693, 0.529177210903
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
dyn = Phonons(st, 1); dyn.dynmats[0] = D

for cl in (False, True):
    ens = Ensemble(dyn.Copy(), 600.0, classical=cl)
    ens.generate(150, evenodd=False)
    ens.compute_ensemble(calc, compute_stress=False)
    for prec in (0, 1):
        g, e = ens.get_preconditioned_gradient(subtract_sscha=True, return_error=True,
                                               preconditioned=prec)
        g = np.squeeze(g)
        print(f"cl={cl!s:5s} prec={prec}: finite={np.isfinite(g).all()} "
              f"max|g|={np.abs(g[np.isfinite(g)]).max() if np.isfinite(g).any() else float('nan'):.3e} "
              f"eig_min={np.linalg.eigvalsh(np.nan_to_num(g)).min(): .3e} "
              f"n_nan={int((~np.isfinite(g)).sum())}")
