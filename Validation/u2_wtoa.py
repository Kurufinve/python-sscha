"""Is the Python amplitude w_to_a consistent with the exact quantum <u^2>?"""
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons
from sscha.Ensemble import Ensemble

RY, BOHR = 13.605693, 0.529177210903
AMU, HBAR, KB, EV = 1.66053907e-27, 1.054571817e-34, 1.380649e-23, 1.602176634e-19
CONV = 9.6485e27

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
D = fc/np.sqrt(m_amu[:, None]*m_amu[None, :])
lam, vec = np.linalg.eigh(D); lam = np.clip(lam, 1e-12, None)
omega = np.sqrt(lam*CONV); m_kg = m_amu*AMU

st = CC.Structure.Structure(); st.generate_from_ase_atoms(atoms)
dyn = Phonons(st, 1); dyn.dynmats[0] = D/(RY*BOHR**2)
ss = dyn.structure.generate_supercell(dyn.GetSupercell())
w, pols = dyn.DiagonalizeSupercell()
trans = ss.get_asr_modes(pols)
mass = np.repeat(ss.get_masses_array(), 3)

for T in (300.0, 2000.0):
    kT = KB*T
    keep = lam > 1e-4
    x = HBAR*omega[keep]/(2*kT)
    pref = HBAR/(2*omega[keep])/np.tanh(x)
    u2_q_si = ((vec[:, keep]**2) @ (pref/m_kg[keep])).reshape(-1, 3).sum(axis=1)*1e20

    ens = Ensemble(dyn.Copy(), T)
    a2 = ens.w_to_a(np.abs(w), T)**2          # code's amplitude, squared
    a2[trans] = 0.0
    u2_wtoa = (np.real((pols**2) @ a2)/mass).reshape(-1, 3).sum(axis=1)*BOHR**2

    ens_c = Ensemble(dyn.Copy(), T, classical=True)
    a2c = ens_c.w_to_a(np.abs(w), T)**2
    a2c[trans] = 0.0
    u2_wtoa_c = (np.real((pols**2) @ a2c)/mass).reshape(-1, 3).sum(axis=1)*BOHR**2

    print(f"T={T:6.0f} K  SI q={u2_q_si.mean():.6f} | w_to_a q={u2_wtoa.mean():.6f} "
          f"(ratio {u2_wtoa.mean()/u2_q_si.mean():.3f}) | w_to_a cl={u2_wtoa_c.mean():.6f}")
