# Weak-lensing rotation curves and galaxy isolation

Python analysis for *It's only a paper MOND: Flat megaparsec-scale rotation curves as an artifact of photometric isolation*, by Qinxun Li, Kyle Dawson, Martin Kilbinger, Shurui Lin, Wentao Luo, and Zheng Zheng. [Read the paper on arXiv (2612.18036)](https://arxiv.org/abs/2612.18036).

The analysis uses galaxy–galaxy lensing to reconstruct circular-velocity profiles for galaxies selected by their spectroscopic environments. It compares NFW and singular isothermal sphere (SIS) fits, then tests how injecting photometric redshift errors changes the inferred profiles. The main driver reproduces the five figures in the paper from the stacked measurements and their covariances.

## Reproduce the figures and fits

You need Python 3.11 and the companion measurement archive, `wlrotation-main_jcap-data.zip`, which is distributed separately. The archive contains the stacked profiles, jackknife realizations, covariance matrices, and tabulated results. For a copy, contact the corresponding author listed in the paper.

Start in the directory containing the data archive. Cloning the repository and extracting the archive there will put the code and `wlrotation-data/` side by side.

```sh
git clone https://github.com/qxli2333/lensing-rotation-curves.git
unzip wlrotation-main_jcap-data.zip
cd lensing-rotation-curves
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The driver locates the measurements relative to the checkout. It writes the five figure PDFs, fitted parameters, reconstructed profiles, and covariance matrices to `../wlrotation-output/`. Once the dependencies are installed, this workflow runs offline.

| Paper result | Analysis | Figure |
| --- | --- | --- |
| KiDS isolated lenses and matched controls | Compare the measured rotation profiles and their paired difference | Figure 1 · [plot_rotation.py](plot_rotation.py) |
| Projected neighbor density and rotation profiles | Deproject the shear in each footprint, propagate the jackknife covariance, and combine the regional estimates | Figure 2 · [deprojection.py](deprojection.py), [plot_environment.py](plot_environment.py) |
| Slopes across samples and completeness tests | Reconstruct the 40 slope measurements and the NFW reference slopes | Figure 3 · [slope_comparison.py](slope_comparison.py), [plot_slopes.py](plot_slopes.py) |
| Halo models and redshift-error injection | Fit at radii below 0.3 Mpc and predict the outer profile. Fit the full profile below 1 Mpc separately. Compare the spectroscopic and perturbed-redshift branches | Figure 4 · [halo_models.py](halo_models.py), [injection_slope.py](injection_slope.py), [plot_rotation.py](plot_rotation.py) |
| Shear and random-point null tests | Evaluate the cross shear, random-point signal, and sensitivity to the outer-profile assumptions | Figure 5 · [shear_systematics.py](shear_systematics.py), [random_null.py](random_null.py), [plot_null_tests.py](plot_null_tests.py) |

The companion data README describes the units, sample labels, covariance ordering, and CSV files for Tables 1–4. The reproduction check compared the fitted values and covariance matrices to the archived results and rendered all five figures at 144 dpi for a pixel-by-pixel comparison with the manuscript figures.

## Repeat the measurements from survey catalogs

The programs in `measurement/` perform sample selection, shear stacking, and regional combination. This stage requires the original survey catalogs, random catalogs, and redshift calibrations, together with fitsio, healpy, Astropy, desitarget, and dsigma.

Two optional environment variables control the locations used by the survey loaders. `WLROT_WORK` selects the working directory for measurement products and defaults to the current directory. `WLROT_INPUTS` selects the survey input directory and defaults to `inputs/` inside the working directory. Relative values supplied through the environment are interpreted from the directory where the command starts. For example, from the repository root:

```sh
export WLROT_WORK=./measurement-work
export WLROT_INPUTS=./survey-inputs
```

Under `WLROT_INPUTS`, arrange the survey directories as follows. Each directory can also be a symbolic link to an existing local copy. The loaders retain the survey filenames and release selections used in the paper.

| Relative directory | Expected contents |
| --- | --- |
| `lss/` | DESI DR1 Iron LSS v1.2 BGS Bright and BGS Any data and random catalogs |
| `gfinder/`, `fastspecfit/` | Gfinder v1.0 galaxy, group, and membership files; FastSpecFit Iron v3.0 catalogs |
| `bright_targets/`, `legacy_randoms/` | DESI DR9 v1.1.1 resolved bright targets and Legacy Surveys DR9 randoms |
| `sources/decade/`, `sources/desy3/`, `sources/kids/` | Source shape catalogs for each weak-lensing survey |
| `redshifts/desiy3/`, `redshifts/desiy1/` | Source-redshift calibration files used by the DECADE/DES Y3 and KiDS loaders, respectively |

Programs that accept individual catalog or output paths expose those options through `--help`. For example, the redshift-injection measurement is a Python module. From the repository root, inspect its options with `PYTHONPATH=measurement python -m injection.measure --help` in the survey software environment.

| Measurement stage | Main entry points in `measurement/` |
| --- | --- |
| DESI lens selection and environment classification | `select_desi_parent.py`, `survey_completeness.py`, `aperture_coverage.py`, `classify_environment.py`, `match_environment.py` |
| Shear stacking | `measure_decade.py`, `measure_des_y3.py`, `measure_kids.py`, with shared random-point and jackknife routines in `random_subtraction.py` |
| Projected density and companion vetoes | `environment_density.py`, `veto_density.py`, `select_veto_parent.py`, `measure_depth_limited_veto.py`, `combine_veto.py` |
| KiDS controls and DESI redshift perturbations | `select_kids.py`, `match_kids.py`, `analyze_kids.py`, and the selection, measurement, and analysis modules in `injection/` |
| Completeness and footprint checks | `select_bgs_faint.py`, `match_low_redshift.py`, `match_mass_envelope.py`, `match_footprints.py`, `measure_companion_coverage.py`, `veto_contamination.py` |

The two depth-limited veto samples share one measurement script. The low-redshift, mass-completeness, and BGS Faint variants share `measure_matched_subsets.py`, with the lens file, sample flag, and weights supplied separately. The two DECADE-only variants share `fit_matched_subsets.py`.

The catalog-level programs were checked statically. Recounting the lens selections in Tables 2 and 3 requires the original survey inputs.
