"""Unambiguous SI reference for <u^2>: classical kT*D^-1 and quantum coth formula."""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble

RY, BOHR = 13.605693, 0.529177210903
AMU, HBAR, KB, EV = 1.66053907e-27, 1.054571817e-34, 1.380649e-23, 1.602176634e-19
CONV = 9.6485e27        # s^-2 per (eV / (A^2 amu))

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
m_amu = np.repeat(atoms.get_masses(), 3)
D = fc/np.sqrt(m_amu[:, None]*m_amu[None, :])      # eV/(A^2 amu)
lam, vec = np.linalg.eigh(D)
lam = np.clip(lam, 1e-12, None)
omega = np.sqrt(lam*CONV)                          # rad/s
m_kg = m_amu*AMU

st = CC.Structure.Structure(); st.generate_from_ase_atoms(atoms)
dyn = Phonons(st, 1); dyn.dynmats[0] = fc/np.sqrt(m_amu[:, None]*m_amu[None, :])/(RY*BOHR**2)
ss = dyn.structure.generate_supercell(dyn.GetSupercell())
pos0sc = np.asarray(ss.coords)

for T in (300.0, 2000.0):
    kT = KB*T
    keep = lam > 1e-4          # drop the 3 translational zero modes
    # classical: Cu = kT * sum_mu xi xi^T / lambda   (A^2 amu)
    Cu = (kT/EV) * (vec[:, keep]**2 / lam[keep]).sum(axis=1)
    u2_cl = (Cu/m_amu).reshape(-1, 3).sum(axis=1)
    # quantum
    x = HBAR*omega[keep]/(2*kT)
    pref = HBAR/(2*omega[keep])/np.tanh(x)          # kg m^2
    u2_q = ((vec[:, keep]**2) @ (pref/m_kg[keep])).reshape(-1, 3).sum(axis=1)*1e20
    res = {}
    for cl in (False, True):
        ens = Ensemble(dyn.Copy(), T, classical=cl)
        ens.generate(300, evenodd=False)
        u = np.array([np.asarray(s.coords) - pos0sc for s in ens.structures])
        res[cl] = (u**2).sum(axis=2).mean()
    print(f"T={T:6.0f} K  SI: q={u2_q.mean():.6f} cl={u2_cl.mean():.6f} A^2 | "
          f"samplers: q={res[False]:.6f} cl={res[True]:.6f} A^2")
