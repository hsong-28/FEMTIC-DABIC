# Changelog

## v2.7.2 - Dec. 21, 2026

### Contributions from Volker Rath

Volker Rath (DIAS) contributed the input-only check, iteration-based
scheduling of distortion updates, and signed data-misfit gradients in HDF5
output. He also contributed fixes to the ABIC log-determinant calculation
and OCCAM distortion updates.

- Set `INV_METHOD` to `-1` for a zero run. The program reads the configured
  inputs, locates stations and builds the roughening matrix. It skips forward
  solves, inversion and result files. Rank logs are still written. Restore the
  intended method before running the calculation. The check cannot verify
  compatibility with the method it replaces.
- With `DISTORTION` set to 1, 2 or 3, the optional `DISTORTION_SCHEDULE`
  takes a positive first model index and a positive interval. For example,
  `2 3` allows updates at models 2, 5, 8 and so on. Restarts keep the
  original numbering. Omitting the schedule allows updates at every step.
  During a hold, the exported Jacobian has zero distortion columns.
- With `HDF5_OUT=yes` and `ACTIVATE_HDF5_RESULTS 1`, results containing
  sensitivity also contain `/model/gradient/raw`. This is the signed
  derivative of the sum of squared normalized residuals with respect to
  `log10(rho)` per block. It excludes penalties and is zero for fixed blocks.
  The Python reader supports older files without this dataset.
- In ABIC, the packed Cholesky loop now advances to each diagonal entry
  when `INV_MAT_POSITIVE_DEFINITE` is enabled. Both packed factorization
  paths use a 64-bit diagonal index. The correction can change the selected
  trade-off parameter.
- OCCAM applies the distortion increment before evaluating a trial response.

### Additional corrections by Han Song

- Include the distortion penalty in the objective at a nonzero restart,
  even when the initial convergence-table row is suppressed.
- Keep the selected ABIC step, model, distortion, RMS and cached response
  together. Re-evaluate the selected step when the last trial differs.
- Retain the linear damping factor returned by the ABIC root search with
  the Laplacian filter.
- Write distortion parameters with 17 significant digits. Existing
  whitespace-delimited inputs remain readable. External fixed-width readers
  may need adjustment for the wider scientific-notation fields.

The new controls are optional. See the [usage notes](README.md) and
[HDF5 guide](src/README_hdf5.md) for examples and output timing.

## v2.7.1 - Oct. 3, 2026

Integrated Volker Rath's HDF5 output
and Python readers, optional input-file mapping, control-file enhancements,
sensitivity exports, and signed model-resolution diagonal correction.
Follow-up maintenance unifies the Makefile, validates control inputs, and
checks optional exports while retaining the existing output formats.

## Earlier Releases

***v2.7*** Aug. 3, 2026: Simplified the ABIC interface while preserving the
bracket-only inexact workflow and same-alpha reduced-step retry.

***v2.6*** Jul. 16, 2026: Implemented scalar negative-standard-deviation
masking for raw MT and VTF real and imaginary data, so inactive observations no
longer contribute to the residual, sensitivity matrix, RMS, or model update.

***v2.5*** Jun. 27, 2026: Added production model-resolution and
covariance-diagonal appraisal.

***v2.3*** Jun. 23, 2026: Unified fixed-alpha, ABIC, OCCAM, linear
cubic-spline L-curve, and nonlinear cubic-spline L-curve inversion under one
maintained control and diagnostic framework.

***v1.4*** Jan. 12, 2026: I've revised the D-DABIC workflow to ensure it is
capable of incorporating the distortion correction functionality.

***v1.3*** Sep. 13, 2025: Added Minimum Norm (MN) Stabilizer with Depth of
Investigation (DOI) Support. Introduced a new regularization option
(`|m - m_r|`) to constrain inversion toward a reference model (`m_r`); the
primary purpose of this option (for now) is to enable DOI analysis for model
appraisal.

***v1.2*** Sep. 11, 2025: Reference Model (`m_r`) Configuration Option. Added
support for defining a user-provided reference model (`m_r`), enabling
physics-based constraints in the inversion.

***v1.1*** Dec. 30, 2024: Laplacian Filter (LF) for Marginal Likelihood
Maximization. Enabled the LF as an alternative regularization during the
D-DABIC optimization.

***v1.0*** Nov. 28, 2024: Core FEMTIC-DABIC Framework. Implemented a 3-D
data-space inversion method using a data-space variant of Akaike's Bayesian
Information Criterion (D-DABIC).
