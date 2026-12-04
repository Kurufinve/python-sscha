"""Find minimiser settings under which the classical leg converges."""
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
T = 600.0

def attempt(cl, algo, step, pop=150):
    ens = Ensemble(dyn0.Copy(), T, classical=cl)
    ens.generate(pop, evenodd=False)
    ens.compute_ensemble(calc, compute_stress=False)
    mini = SSCHA_Minimizer(); mini.set_ensemble(ens)
    mini.minimization_algorithm = algo
    mini.min_step_dyn = step
    mini.population = pop
    mini.init(verbosity=False)
    try:
        mini.run(verbose=0)
        ev = np.linalg.eigvalsh(mini.dyn.dynmats[0])
        w, _ = mini.dyn.DiagonalizeSupercell()
        return True, np.sqrt(np.abs(ev)).max(), ev.min()
    except Exception as exc:
        return False, None, f"{type(exc).__name__}"

for cl in (False, True):
    for algo, step in (("sd", 0.1), ("sdes", 0.1), ("sd", 0.02)):
        ok, fmax, extra = attempt(cl, algo, step)
        print(f"classical={cl!s:5s} algo={algo:5s} step={step:4.2f} -> ok={ok} "
              f"fmax={fmax if fmax is None else round(fmax,5)} extra={extra}")
