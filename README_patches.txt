FEMTIC-DABIC v2.7.1 patches, 2026-11-27
================================================================================
Prepared by Claude Sonnet 5.5 (Anthropic) for Volker Rath (DIAS).
AI-assisted code: review before production use.

Every patch saves the file(s) it changes into src/orig/ before changing them.
The Makefile does not compile anything in src/orig/.

HOW TO APPLY  (in the directory that contains src/)
--------------------------------------------------------------------------------
  patch -p1 --dry-run < patches/<name>.patch
  patch -p1           < patches/<name>.patch
  then rebuild. To undo: patch -p1 -R < patches/<name>.patch

PATCHES
--------------------------------------------------------------------------------
femtic-dabic_misfit_gradient_2026-12-16.patch                 NEW
  Adds /model/gradient/raw and /model/gradient/volume_normalised to
  results_iterN.h5: |dPhi_d/dlog10(rho)| per block, data misfit only.
  Files    inversion/Inversion.{h,cpp}, control/AnalysisControl.cpp,
           io/OutputHDF5.{h,cpp}, data/ObservedData.{h,cpp},
           python/femtic_hdf5_readers.py, README_hdf5.md,
           python/README_femtic_hdf5_readers.md
  Originals orig/v2.7_*_pre_gradient.*
  Applies to the FEMTIC-DABIC v2.7.1 sources uploaded on 2026-12-16.
  Build with HDF5_OUT=yes and set ACTIVATE_HDF5_RESULTS as before.
  Tests and their limits: README_hdf5.md, section "2026-12-16".
  Prepared by Claude Sonnet 5.5 (Anthropic) for Volker Rath (DIAS).
  AI-assisted code: review before production use.

optional_abic_logdet_fix.patch                               NEW
  File     inversion/InversionGaussNewtonDataSpace_ABIC.cpp
  Original orig/v2.7_InversionGaussNewtonDataSpace_ABIC_pre_logdet_fix.cpp
  Apply to the uploaded v2.7.1 or to the zero-run / schedule sources.

optional_occam_distortion_fix.patch                          now saves originals
  Files    control/AnalysisControl.cpp
           inversion/InversionGaussNewtonDataSpace_OCCAM.cpp
  Originals orig/v2.7_*_pre_occam_distortion_fix.cpp
  Needs the schedule sources (src/ of the distortion_schedule zip, or one of the
  two patches below).

femtic-dabic-2.7.1_distortion_schedule_vs_zero_run_2026-11-27.patch
  For the zero-run sources. Same code changes as before, now saves originals.

femtic-dabic-2.7.1_zero_run_and_distortion_schedule_vs_upload_2026-11-27.patch
  For the uploaded v2.7.1. Same code changes as before, now saves originals.

The last three replace the files of the same name in the
distortion_schedule zip of this morning. The src/ of that zip already contains
the originals of the zero-run and schedule changes; it contains neither
optional fix. The two optional fixes are independent of each other.

ABIC LOG-DETERMINANT FIX
--------------------------------------------------------------------------------
Problem (INV_METHOD 2 with INV_MAT_POSITIVE_DEFINITE only): the loop over the
Cholesky diagonal never advanced the packed-storage index, so the code returned
N*ln(A(0,0)) in place of ln det(A). ABIC was wrong, and with it the choice of
the trade-off parameter.

Change: (1) advance the index; (2) declare it long long. As int it would
overflow for N >= 65536 data. Change (2) also covers the default branch
(without the keyword), which uses the same variable.

Tests (g++ with stand-ins for MPI and MKL, reference LAPACK; synthetic model,
528 data; ABIC control file, ITERATION 0 5, without schedule and with "2 3"):
- Without the keyword: model, distortion and .cnv files byte-identical to the
  unfixed build.
- With the keyword: ABIC equal to the printed digits for all line-search trials
  that have the same trade-off parameter and objective as without the keyword.
  Resistivity and distortion files agree to a relative 3e-5 or better.
- With "2 3" the selected trade-off parameter differed (1.8e4 against 7.3e3 and
  1.5e4). ABIC on this model is nearly flat there (it changes by 0.05 between
  1e3 and 1e4), so rounding steers the line search.

Not tested: Intel MKL, several MPI processes, N >= 65536, real data. The rest of
the solver was not audited for large N.
