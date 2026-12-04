"""Follow one minimisation step in classical mode and find the first NaN."""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble
from sscha.SchaMinimizer import SSCHA_Minimizer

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
dyn0 = Phonons(st, 1); dyn0.dynmats[0] = D

ens = Ensemble(dyn0.Copy(), 600.0, classical=True)
ens.generate(100, evenodd=False)
ens.compute_ensemble(calc, compute_stress=False)
print("u_disps finite:", np.isfinite(ens.u_disps).all(),
      "forces finite:", np.isfinite(ens.forces).all(),
      "rho:", ens.rho[:3], "N:", ens.N)

g, err = ens.get_preconditioned_gradient(subtract_sscha=True, return_error=True, preconditioned=1)
print("grad finite:", np.isfinite(g).all(), "nan:", int((~np.isfinite(g)).sum()))
print("free energy:", ens.get_free_energy())
print("kl ratio:", ens.get_effective_sample_size()/ens.N)

mini = SSCHA_Minimizer(); mini.set_ensemble(ens)
mini.minimization_algorithm = "sd"; mini.min_step_dyn = 0.1
mini.init(verbosity=False)
print("before update: dyn finite", np.isfinite(mini.dyn.dynmats[0]).all())
try:
    mini.minimizer.update_dyn(1.0, g, None)
    M = np.array(mini.dyn.dynmats[0], dtype=float)
    print("after update_dyn: finite", np.isfinite(M).all(), "nan", int((~np.isfinite(M)).sum()))
except Exception as exc:
    print("update_dyn raised", type(exc).__name__, str(exc)[:100])
