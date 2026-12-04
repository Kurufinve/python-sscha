"""Run the classical minimisation with a per-step probe."""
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

def probe(mini):
    M = np.array(mini.dyn.dynmats[0], dtype=float)
    ok = np.isfinite(M).all()
    ev = np.linalg.eigvalsh(np.nan_to_num(M))
    try:
        fe = mini.ensemble.get_free_energy()
    except Exception as exc:
        fe = f"{type(exc).__name__}"
    print(f"  step {len(mini._SSCHA_Minimizer__fe__) if hasattr(mini,'_SSCHA_Minimizer__fe__') else '?'}: "
          f"finite={ok} eigmin={ev.min(): .3e} eigmax={ev.max(): .3e} F={fe}")

ens = Ensemble(dyn0.Copy(), 600.0, classical=True)
ens.generate(100, evenodd=False)
ens.compute_ensemble(calc, compute_stress=False)
mini = SSCHA_Minimizer(); mini.set_ensemble(ens)
mini.minimization_algorithm = "sd"; mini.min_step_dyn = 0.1; mini.population = 100
mini.init(verbosity=False)
try:
    mini.run(verbose=0, custom_function_pre=probe)
except Exception as exc:
    print("run raised", type(exc).__name__)
