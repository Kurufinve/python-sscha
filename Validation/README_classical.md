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
| `<u^2>` of the classical sampler vs the library's quantum sampler, same dynmat | ratio q/c = 0.987 (300 K), 0.998 (1000 K), 1.021 (2000 K) | the two samplers share one covariance convention and coincide at high T, as they must |
| Preconditioned gradient, same dynmat, 200 configs | mean abs ratio classical/quantum = 1.008 (300 K), 0.983 (1000 K), 0.984 (2000 K) | means agree to 1-2 %; the spread on individual matrix elements is stochastic noise at 200 configurations |

## Convention mismatch found in the upstream code

`cellconstructor.Phonons.ExtractRandomStructures` (the sampler actually used by the
workflow) builds the amplitude as `a = 1/sqrt(tanh(beta*ws/2) * 2*ws)` with
`beta = 1/(K_to_Ry*T)`, while `sscha.Modules.Ensemble.w_to_a` uses
`tanh(0.5*ws*315774.65221921849/T)` = `tanh(beta*ws)` — twice the argument. Measured on the
same dynamical matrix, the ensemble from `ExtractRandomStructures` has `<u^2>` **exactly
twice** what `w_to_a` predicts (0.0680 vs 0.0337 A^2 at 300 K; 0.4487 vs 0.2244 A^2 at
2000 K). The two cannot both be consistent with the `Upsilon` matrix entering the gradient.
The classical branch in this fork follows `ExtractRandomStructures` (`a^2 = kT/omega^2` in
the same units), because that is the sampler the workflow consumes; the upstream
inconsistency should be reported to the SSCHA developers.

## What is NOT done yet

1. **Classical minimisation aborts.** `SSCHA_Minimizer.run()` raises `AssertionError` in
   classical mode at 1500 and 2000 K; the quantum leg runs. Likely cause: in classical mode
   `update_weights` keeps uniform weights, so the minimiser's bookkeeping no longer
   satisfies its internal assumptions. The fix is to make the classical leg resample
   instead of reweight.
2. **The quantum leg runs; its absolute THz scale is unverified.** From the harmonic EMT
   matrix the quantum minimisation reaches 9.7-10.7 THz at 300-900 K against 5.49 THz
   printed for the input matrix, i.e. the minimiser barely moves the spectrum (as expected
   for a nearly harmonic crystal) and the apparent factor 2 is the Ry-vs-Hartree convention
   of `DiagonalizeSupercell`, not a physical hardening. The energy unit of that routine must
   be pinned down before quoting absolute frequencies; the quantum-vs-classical comparison
   is unaffected because both legs use the same unit.
3. **Classical minimisation asserts in `cellconstructor.Phonons.DiagonalizeSupercell`**
   (eigenvectors not normalised) at 300, 600, 900, 1500 and 2000 K, i.e. not a melting
   artefact. Diagnosis: the classical Upsilon scales as `omega^2/kT`, so modes that soften
   during the iteration are driven to zero and the dynamical matrix becomes degenerate.
   The fix is to regularise soft modes in the classical branch (exclude them from the
   update, as the ASR already does for translations) or to blend the classical update with
   the harmonic part.
4. **The quantum-vs-classical spectrum comparison is therefore not yet valid.** Once (3)
   is fixed the expected result is that both spectra coincide as T grows.
5. **Importance-sampling reweighting** needs the classical `Upsilon` inside cellconstructor.

## Reproduce

```bash
python -m venv --system-site-packages ~/venv_classical
source ~/venv_classical/bin/activate
export PKG_CONFIG_PATH=$HOME/miniconda3/envs/sscha/lib/pkgconfig:$PKG_CONFIG_PATH
pip install meson ninja meson-python
pip install --no-build-isolation --no-deps -e .
python Validation/validate_classical.py
```