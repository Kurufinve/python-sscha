"""Exact quantum/classical <u^2> from the dynamical matrix vs the two samplers."""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble

RY, BOHR, M_E = 13.605693, 0.529177210903, 1822.888486
K_TO_RY = 6.336857346553283e-06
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
w, pols = dyn.DiagonalizeSupercell()
trans = ss.get_asr_modes(pols)
mass = np.repeat(ss.get_masses_array(), 3)

def exact(T, quantum=True):
    """<u^2> per atom in A^2, from the mass-weighted eigenvectors."""
    ww = np.array(w, dtype=float); ww[trans] = 0.0
    x = 0.5 * ww / (K_TO_RY * T)          # hbar*omega/(2 kT), omega in Ry
    amp = np.zeros_like(ww)
    good = ww > 1e-10
    if quantum:
        amp[good] = 0.5 / (mass[good] * M_E * ww[good]) / np.tanh(x[good])
    else:
        amp[good] = 1.0 / (mass[good] * M_E * ww[good] * (2 * x[good]))
    u2 = np.real((pols**2) @ amp)          # bohr^2 per cartesian dof
    return (u2.reshape(-1, 3).sum(axis=1) * BOHR**2)

for T in (300.0, 2000.0):
    res = {}
    for cl in (False, True):
        ens = Ensemble(dyn.Copy(), T, classical=cl)
        ens.generate(300, evenodd=False)
        u = np.array([np.asarray(s.coords) - pos0sc for s in ens.structures])
        res[cl] = (u**2).sum(axis=2).mean()
    print(f"T={T:6.0f} K  exact q={exact(T).mean():.6f}  sampler q={res[False]:.6f}  "
          f"exact cl={exact(T, False).mean():.6f}  sampler cl={res[True]:.6f}")
