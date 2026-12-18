# Dephasing crystal: residual coherence is higher than the model predicted

Measured 2026-12-18 on the lab PC, using single-photon polarization tomography (`Code/scripts/Tomography/tomography_single_photon.py`).

## Summary

The 20 mm calcite crystal does not dephase completely. A fraction **γ = 0.14 ± 0.01** of the H/V coherence survives.

The model in `Code/misc.ipynb` predicted γ ≈ 1e-8, effectively zero. The model's formula is fine. Its input spectrum is wrong: it assumes a 200 GHz FWHM Gaussian. The photons actually pass 100 GHz DWDM channels, which are about 75 GHz FWHM with steep edges.

The open question is how much γ ≈ 0.14 (or ≈ 0.06 with 200 GHz channels) matters for the quantum-switch incompatibility protocol.

## Setup

| item | value |
|---|---|
| source | ppLN type-0 Sagnac source (Neumann et al., arXiv:2107.07756), CW pump 775.06 nm, oven at 46.80 °C |
| raw SPDC spectrum | about 45 nm FWHM, so effectively flat across any DWDM channel |
| filters | DWDM channels 30 and 38 (1553.33 / 1546.92 nm) on the **100 GHz grid** |
| detectors | signal on Time Tagger ch 8, herald (idler) on ch 14, coincidences in an 800 ps window |
| crystal | **20 mm calcite** between HWP1 (state prep) and QWP0 (analyser). With Δn_g ≈ 0.17, the walk-off is Δτ = LΔn_g/c ≈ 11.3 ps |

The source's own OneNote "Spectrum measurement" and "DWDM" pages and the pump-tuning page say the DWDMs are 100 GHz ("C34 (1550.12 nm) channel of the 100GHz DWDM"). Section 5.1 of the paper says 200 GHz modules were also used with this source, but none are documented in the notebook.

The paper gives the passband as **FWHM ≈ 75% of the channel spacing**: about 75 GHz for 100 GHz modules and about 150 GHz for 200 GHz ones.

## Measurement

The input linear polarization was swept through 0–180° in 15° steps (HWP1 0–90° in 7.5° steps). Each input got a full tomography at 5 s per setting, with about 9k coincidences/s at H/H.

The data is in `Data/Characterization/Crystal/SinglePhoton/`:
- `sp_crystal_sweep_*`: this sweep.
- `sp_crystal_s1_*`: the standard 6-angle run.
- `sp_crystal_quick*`: early checks.

The plot is `crystal_axis_sweep.png`: output Bloch-vector length against input angle.

I fitted a partial-dephasing model with these free parameters: crystal axis, kept coherence γ, static phase, visibility along the axis, and an HWP1 zero offset. The result:

| parameter | fit |
|---|---|
| crystal axis | +2.2 ± 0.1° from H (polarization angle) |
| kept coherence γ | **0.14 ± 0.01** (86% dephased) |
| static phase on the surviving coherence | 146 ± 3° |
| visibility along the axis | 0.995 ± 0.005 |
| HWP1 zero offset | +0.08 ± 0.16°, i.e. the calibration is fine |
| χ²/dof | 165/34 |

H and V inputs stay pure (purity ≥ 0.994). D and A come out with purity about 0.51, and their Bloch length is about 0.15.

## Why the model was wrong

The coherence that survives is γ(Δτ) = |∫S(ν) e^{i2πνΔτ} dν| / ∫S(ν) dν. Here S is the heralded photon's spectrum, which is set by the DWDM passbands.

The model's Gaussian falls off extremely fast with delay. A steep-edged (flat-top-like) passband falls off slowly and has sinc-like side lobes. With the paper's 75 GHz FWHM for a 100 GHz channel and Δτ = 11.3 ps:

| spectral shape | predicted γ |
|---|---|
| Gaussian (model's shape) | 0.08 |
| ideal rectangle | 0.17 |
| super-Gaussian, order 2.2 (fitted to the measured value) | 0.14 |
| **measured** | **0.14 ± 0.01** |

The model also used 200 GHz as the FWHM. With a Gaussian of that width, γ ≈ 0.

The source notebook's spectra can't resolve the DWDM shape, because the spectrometer resolution is about 1 nm and a 100 GHz channel is about 0.6 nm wide.

## Predictions with the calibrated shape (20 mm crystal unless noted)

These keep the super-Gaussian order of 2.2 fitted above.

| filter | FWHM | predicted γ |
|---|---|---|
| 100 GHz DWDM (current) | ~75 GHz | 0.14 (measured) |
| 200 GHz DWDM (if available) | ~150 GHz | **≈ 0.06**; range 0.02–0.09 depending on edge steepness |
| 4 nm bandpass (in the lab, see "Visibility analysis") | ~500 GHz | ≈ 0 (≤ 0.06 even for an ideal rectangle) |
| 12 nm bandpass (in the lab) | ~1.5 THz | ≈ 0 (≤ 0.02 for an ideal rectangle) |

The second crystal (Δτ ≈ 18 ps) gives γ ≈ 0.002 even with 100 GHz channels, if the Gaussian estimate holds. Recompute it with the calibrated shape before relying on it.

## Question to assess with the project context

The protocol assumes Lüders dephasing channels A(ρ) = Σᵢ PᵢρPᵢ, implemented by walk-off (see `Poster/poster.qmd` and `Abstract_ViennaQFC2026.md`). In reality, each crystal implements a **partial dephasing**:

  A_γ(ρ) = Σᵢ PᵢρPᵢ + γ e^{iφ} (off-diagonal part of ρ),  with γ ≈ 0.14 now (≈ 0.06 with 200 GHz DWDMs), φ ≈ 146°

There is also a small axis tilt of 2.2°, which the analysis waveplates can correct.

1. How does γ > 0 change the switch signal and its relation to the mutual eigenspace disturbance? Is it a simple rescaling, an offset, or does it break the "signal = incompatibility measure" statement?
2. Does a partial dephasing still preserve the commutation argument? Temporal shifts commute regardless, but are both causal orders still identical once the surviving coherence carries a static phase?
3. What γ is acceptable for the planned measurements? Is calibrating γ out enough, or is a filter or crystal change needed (200 GHz DWDM, a 4/12 nm bandpass, or the longer crystal)?
