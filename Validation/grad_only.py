"""Gradient consistency: classical vs quantum ensemble at the same dyn."""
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
ss = dyn.structure.generate_supercell(dyn.GetSupercell())
pos0sc = np.asarray(ss.coords)

def grad(T, cl, n=200):
    ens = Ensemble(dyn.Copy(), T, classical=cl)
    ens.generate(n, evenodd=False)
    u = np.array([np.asarray(s.coords) - pos0sc for s in ens.structures])
    u2 = (u**2).sum(axis=2).mean()
    ens.compute_ensemble(calc, compute_stress=False)
    g, _ = ens.get_preconditioned_gradient(subtract_sscha=True, return_error=True, preconditioned=1)
    return np.squeeze(g), u2

for T in (300.0, 1000.0, 2000.0):
    gq, uq = grad(T, False)
    gc, uc = grad(T, True)
    print(f"T={T:6.0f} K  <u2> q/c = {uq/uc:.4f}   "
          f"|g_cl-g_q|max/|g_q|max = {np.abs(gc-gq).max()/np.abs(gq).max():.3e}   "
          f"mean|g_cl|/mean|g_q| = {np.abs(gc).mean()/np.abs(gq).mean():.4f}")
