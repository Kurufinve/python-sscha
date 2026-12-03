# Classical (Boltzmann) statistics for the SSCHA ensemble

Branch `classical_statistics`. Changes are deliberately minimal and additive: with
`classical = False` (default) the code path is bit-identical to `master`.

## What was changed

| File | Change |
|---|---|
| `SCHAModules/get_upsilon_matrix.f90` | optional logical `classical`: in the classical limit `Upsilon_ab = sqrt(M_a M_b) sum_mu omega_mu^2/(kT) e e` instead of the Bose-weighted expression; error if `T <= 0` |
| `SCHAModules/get_gradient_supercell.f90` | optional `classical` propagated from both gradient subroutines into `get_upsilon_matrix` |
| `Modules/Ensemble.py` | `self.classical` default; classical branch in `w_to_a`; `get_classical_harmonic_free_energy`; `get_free_energy` uses it when classical; `classical` passed to both gradient calls; `update_weights` warns and keeps uniform weights (reweighting needs the cellconstructor side) |

## Validation performed (EMT, fcc Al, 32 atoms)

`Validation/validate_classical.py`, `Validation/check_sampling_only.py`.

| Test | Result | Reading |
|---|---|---|
| Upsilon: classical vs quantum at 3000 K | max relative difference **3.9e-4** | the classical branch reproduces the high-T limit of the quantum one |
| Harmonic free energy `F_quant - F_class` | 2.7e-3, 1.4e-3, 1.9e-3, 4.0e-3 Ry at 300/1200/2000/4000 K | ~5e-4 of the absolute value; the residual is the known mismatch between the two unit constants used upstream (`315774.65` in `w_to_a` vs `1/6.336857e-6` in `GetHarmonicFreeEnergy`), not a statistics error |
| Classical sampling: `<u^2>` from 2000 configurations vs analytic `kT/omega^2` | 0.033834 vs 0.033657 A^2 at 300 K, 0.225557 vs 0.224382 A^2 at 2000 K; relative 5.2e-3, T-independent | the amplitude matches the classical covariance; the residual is the same constant mismatch |

## What is NOT done yet

1. **`Ensemble.generate()` still uses cellconstructor's C++ `ExtractRandomStructures`,**
   which is quantum by construction, so `classical=True` does not yet change the sampled
   configurations inside the standard workflow. A drop-in classical sampler is implemented
   in `Validation/check_sampling_only.py` (validated above); it must be wired into
   `Ensemble.generate` (or `cellconstructor` needs the same flag) before a full classical
   minimisation can run.
2. **Importance-sampling reweighting** (`update_weights`) needs the classical Upsilon from
   cellconstructor; until then the classical branch runs with uniform weights and resampling.
3. **End-to-end SSCHA comparison (quantum vs classical at high T)** therefore remains to be
   done; the natural check is that both converge to the same spectra at 1500–2000 K.

## Reproduce

```bash
python -m venv --system-site-packages ~/venv_classical
source ~/venv_classical/bin/activate
export PKG_CONFIG_PATH=$HOME/miniconda3/envs/sscha/lib/pkgconfig:$PKG_CONFIG_PATH
pip install meson ninja meson-python
pip install --no-build-isolation --no-deps -e .
python Validation/validate_classical.py
```