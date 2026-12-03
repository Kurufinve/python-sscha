import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
import cellconstructor as CC
from cellconstructor.Phonons import Phonons

BOHR = 0.529177210903
atoms = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 2))
nat = len(atoms)
pos0 = atoms.get_positions()
calc = EMT()
disp = 0.01
fc = np.zeros((3 * nat, 3 * nat))
for i in range(nat):
    for al in range(3):
        pp = pos0.copy(); pp[i, al] += disp
        pm = pos0.copy(); pm[i, al] -= disp
        a1 = atoms.copy(); a1.positions = pp; a1.calc = calc
        a2 = atoms.copy(); a2.positions = pm; a2.calc = calc
        fc[3*i+al, :] = -(a1.get_forces() - a2.get_forces()).reshape(-1) / (2*disp)
fc = 0.5 * (fc + fc.T)
m = np.repeat(atoms.get_masses(), 3)
D = fc / np.sqrt(m[:, None] * m[None, :]) / (13.605693 * BOHR**2)

struct = CC.Structure.Structure(); struct.generate_from_ase_atoms(atoms)
dyn = Phonons(struct, 1); dyn.dynmats[0] = D

for T in (300.0, 2000.0):
    w, pols = dyn.DiagonalizeSupercell()
    ss = dyn.structure.generate_supercell(dyn.GetSupercell())
    trans = ss.get_asr_modes(pols)
    mass = np.repeat(ss.get_masses_array(), 3)
    ww = w.copy(); ww[trans] = 0.0
    good = ww > 1e-8
    sig2 = np.zeros_like(ww); sig2[good] = T / (315774.65221921849 * ww[good]**2)

    rng = np.random.default_rng(0)
    coords0 = np.asarray(ss.coords)
    u2 = []
    for _ in range(2000):
        amp = rng.normal(0.0, 1.0, len(ww)) * sig2 ** 0.5
        u_mw = np.real(pols @ amp)
        u = (u_mw / np.sqrt(mass)).reshape(-1, 3) * BOHR
        u2.append((u ** 2).sum(axis=1))
    u2 = np.mean(u2, axis=0).mean()

    u2_an = (np.real((pols**2) @ sig2) / mass).reshape(-1, 3).sum(axis=1) * BOHR**2
    print(f"T={T:6.0f} K  <u2> sampled={u2:.6f} A^2  analytic={u2_an.mean():.6f} A^2  "
          f"rel.diff={abs(u2-u2_an.mean())/u2_an.mean():.2e}")
