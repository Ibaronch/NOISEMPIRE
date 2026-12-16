# NOISEMPIRE 2.0.1 — Cervaro

DOI:    [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21418286.svg)](https://doi.org/10.5281/zenodo.21418286)


**Empirical simulator of astronomical images: noise, backgrounds, artefacts and sources**

NOISEMPIRE uses an observed astronomical FITS image or cube (in particular a radio interferometric image) as a
reference to build a synthetic 2D image with the same noise properties, backgrounds, artefacts and source population.
The simulated image is a new realization with the same statistical properties as the reference image, not a copy of it: two runs give different, statistically equivalent images.

The reference image is separated into components (pixel-scale noise, large- and small-scale backgrounds,
high-frequency patterns, radial and elliptical patterns around the bright sources, bowls around the sources, sources).
Each component is simulated with the statistical properties of the original one: pixel-flux distribution, power
spectrum, local amplitude, correlations with the other components and position relative to the sources. Each
component can also be copied from the original image instead of simulated (configuration parameters). A real-sky image can be added, and a diagnostic report compares the original and simulated components.

## What it does

| Component | Description |
|---|---|
| Pixel-scale noise | Noise left after all the other components are removed; its local auto-correlation, power spectrum and pixel distribution are measured |
| Large-scale background (bck1) | Smooth background on scales much larger than the beam |
| Small-scale background (bck2) | Background on scales of a few beams |
| High-frequency patterns (HF) | Stripes, fringes and sub-beam texture (scales below `HFN_SCALE` x beam FWHM) |
| Radial and elliptical patterns | Rays and beam-shaped rings around the bright sources (e.g. calibration and deconvolution artefacts) |
| Bowls | Negative local background around the sources |
| Sources | Detected with SEP (the python version of the Source Extractor algorithm), modelled with Gaussian or multi-Gaussian components |

The simulated sources can be:

- **Realistic** (default): multi-Gaussian models of the original sources, with a smooth random deformation (about 30% of the flux changes place) and a random 180-degree flip;
- **Fitted**: the same models without deformation;
- **SimpleGauss**: one Gaussian per catalog component;
- **Original**: copies of the original sources.

Sources can also be drawn from user-defined distributions (`SRCS_SIM_METHOD USER`).

## Requirements

- Python 3.
- Python packages: `numpy`, `scipy`, `astropy`, `matplotlib`, `opencv-python` (`cv2`), `scikit-image` (`skimage`) and
  `sep`, for example:

  ```bash
  pip install numpy scipy astropy matplotlib opencv-python scikit-image sep
  ```

No external program is needed. Source extraction uses the Python library SEP through the module `sep_sextractor.py`.
The Source Extractor executable and its configuration files (`SEX_FOLDER`), required by version 1.0.4, are no longer
used.

Files:

| File | Content |
|---|---|
| `noisempire.py` | The program |
| `sep_sextractor.py` | Interface to SEP used for source extraction (documented in its docstrings); it must be in the same folder as the program or in the Python path |
| `default_config.txt` | Configuration file with all the parameters and their documentation |
| `output_list.txt` | List of all the files that the program can write, and when each one is written |

## Running NOISEMPIRE

A configuration file is mandatory. Run the program with:

```bash
python noisempire.py config_file.txt
```

All the configuration parameters can also be given on the command line (`--NAME value` or `--NAME=value`). Non-empty
command-line values override the values in the configuration file. For example:

```bash
python noisempire.py config_file.txt --INPUT_IMAGE /path/to/input_image.fits --WORKDIR ./out/ --DEBUG False
```

To add a real-sky image to the simulation:

```bash
python noisempire.py config_file.txt --INPUT_IMAGE /path/to/input_image.fits --REAL_SKY_IMAGE /path/to/real_sky.fits --NSIGMA_RSKY 5
```

List the available command-line arguments with:

```bash
python noisempire.py -h
# or
python noisempire.py --help
```

Check the program version with:

```bash
python noisempire.py --version
```

Read the configuration file before running the program. It contains the parameters needed for the run;
command-line arguments are overrides, not a replacement for the configuration file. The working directory
(`WORKDIR`) is created if it does not exist.

## Processing overview

1. **Read and prepare the reference image.** FITS cubes with more than two axes are reduced to a 2D image by summing
   over the extra axes. With `CUTOUT True`, only a rectangular sub-image is processed (the WCS is adjusted). Pixel
   scale and beam are read from the configuration file, from the FITS header, or measured on the image (`IMG_PARAMS`).
2. **Identify problematic pixels and non-scientific areas.** NaNs, values repeated more than five times (5 pixels), and values below `MIN_VAL` or above `MAX_VAL` are masked during processing (the cores of real sources above `MAX_VAL` are kept). Uniform 3x3 pixel blocks identify areas outside the scientific field. The `NP_...` image has the problematic pixels set to zero; a separate mask excludes them from all the calculations.
3. **Separate the components of the reference image.** SEP is used to estimate the large-scale background and to detect compact, extended and very extended sources. The radial and elliptical patterns around the bright sources are measured and isolated. The holes left by the removed sources are filled with random patches that have the power spectrum measured on the rest of the image. The small-scale background, the high-frequency patterns and the local RMS map are then measured.
4. **Simulate the noise and the backgrounds.** The pixel-scale noise is generated from the local auto-correlation function and/or the PSF (`NOISE_CONV`); its power spectrum and pixel distribution are matched to those of the original noise, and it is modulated with the local RMS map. The two backgrounds are simulated in the same way, keeping their correlation with each other and with the noise. The high-frequency patterns are simulated (`HFN_TYPE Simulate`) or copied (`HFN_TYPE Original`). The result is the source-free simulation (`sim_0_...`).
5. **Add the optional components.** A real-sky image, convolved with the PSF and scaled with `NSIGMA_RSKY`, can be added. With `ADD_SIM_SOURCES True`, simulated sources are injected (`SRCS_TYPE`, `SRCS_POSITION`). In `AUTO` mode each one carries the radial/elliptical patterns, the bowl and the excess of noise measured around its original source; in `USER` mode the bright sources receive the patterns of the original source nearest in flux. The result is the final simulation (`sim_2_...`).
6. **Diagnostic report.** The sources are removed from the simulated image with the same procedure used for the reference image, and the pixel-flux distributions and the power spectra (2D and azimuthally averaged 1D) of the original and simulated components are compared (`PS_REPORT`).
7. **Write the requested products and clean up.** The `IMG_*` parameters select which component images are kept. Intermediate files are kept only with `DEBUG True`.

## Main simulated products

All the files are written in `WORKDIR`. `<input_filename>` is the name of the input image, including its FITS
extension; `<input_basename>` is the same name without the extension. All the names start with `ALL_IMG_PREFIX`.

| Product | Contents |
| --- | --- |
| `<ALL_IMG_PREFIX>sim_0_<input_filename>` | Simulated image without sources: all the simulated components except the sources (and their patterns and bowls). Controlled by `IMG_SIM`. |
| `<ALL_IMG_PREFIX>sim_1_<input_filename>` | `sim_0` plus the real-sky image, convolved with the PSF and scaled with `NSIGMA_RSKY`. Written only with `REAL_SKY_IMAGE`. Controlled by `IMG_SIM` and `IMG_SIM1`. |
| `<ALL_IMG_PREFIX>sim_2_<input_filename>` | Final simulated image: noise, backgrounds, patterns, the simulated sources with their radial/elliptical patterns and bowls, and the real sky if given. Written when `ADD_SIM_SOURCES True`. Controlled by `IMG_SIM2`. |
| `<ALL_IMG_PREFIX>sim_2_input_cat_<input_basename>.txt` | Catalog of the injected sources, written when `ADD_SIM_SOURCES True`. Columns: RA, Dec, pixel X/Y, flux, significance, size in PSF units, axis ratio, position angle (PA). |
| `<ALL_IMG_PREFIX>PS_report_<input_basename>.pdf`, `.txt` | Diagnostic report (PDF) and table of the 1D power spectra (text). Controlled by `PS_REPORT`. |

## Component and analysis images

These FITS images are kept according to the corresponding `IMG_*` parameters (in brackets). `output_list.txt`
describes every file and when it is written.

Components of the reference image:

| Filename pattern | Contents |
| --- | --- |
| `FLAT_<input_filename>` | Input cube reduced to 2D, or a copy of an already 2D input (`IMG_FLC`). |
| `NP_<input_filename>` | Input image with problematic pixels set to zero (`IMG_NP`). |
| `PSF_sim_<input_filename>` | Synthesized PSF/beam based on the image parameters (`IMG_PSF`). |
| `bck1_<input_filename>` | Large-scale background (`IMG_BCK1`). |
| `bck2_<input_filename>` | Small-scale background (`IMG_BCK2`). |
| `HFN_<input_filename>` | High-frequency patterns (`IMG_HFN`). |
| `rms1_<input_filename>` | Local RMS map (`IMG_RMS`). |
| `Flat_noise_<input_filename>` | Noise (sources, backgrounds, HF and radial/elliptical patterns subtracted) divided by the local RMS map: the reference of the noise simulation (`IMG_FLAT_NOISE`). |
| `srcs_only1_<input_filename>` | First source-extraction stage, mainly compact/point-like sources (`IMG_SRCS1`). |
| `srcs_only2_<input_filename>` | Second source-extraction stage, compact and more extended components (`IMG_SRCS2`). |
| `srcs_only3_<input_filename>` | Very extended source components and/or large-scale background residuals (`IMG_SRCS3`). |
| `srcs_only_<input_filename>` | All the detected source components: compact, extended and very extended/residual (`IMG_SRCS_ALL`). |
| `srcs_only_deep_<input_filename>` | Sources above `SIM_REF_DEPTH`, the reference of the simulated sources with `SRCS_SIM_METHOD AUTO` (`IMG_SRCS_4SIM`). |
| `Radial_Patterns_<input_filename>` | Radial patterns isolated around the bright sources (`IMG_RAD`). |
| `Elliptical_Patterns_<input_filename>` | Elliptical (beam-shaped) patterns isolated around the bright sources (`IMG_ELL`). |
| `Uniform_Patterns_<input_filename>` | Uniform part (the same over 360 degrees) of the patterns around the bright sources (written when found, `AUTO` mode). |
| `Bowls_<input_filename>` | Bowls measured around the sources (written when found, `AUTO` mode). |

Simulated components:

| Filename pattern | Contents |
| --- | --- |
| `sim_bck1_<input_filename>` | Simulated large-scale background, only with `BCK1_TYPE Simulate` (`IMG_SIM_BCK1`). |
| `sim_bck2_<input_filename>` | Simulated small-scale background, only with `BCK2_TYPE Simulate` (`IMG_SIM_BCK2`). |
| `sim_srcs_only_<input_filename>` | Injected sources only (`IMG_SIM2`). |
| `sim_REP_<input_filename>` | Radial + elliptical patterns of the simulated sources (and of the bright structures of the real sky) (`IMG_SIM2`). |
| `sim_Radial_Patterns_<input_filename>` | Simulated radial patterns (`IMG_SIM_RAD`). |
| `sim_Elliptical_Patterns_<input_filename>` | Simulated elliptical patterns (`IMG_SIM_ELL`). |
| `sim_Uniform_Patterns_<input_filename>` | Uniform part of the patterns around the simulated sources (written when found, `AUTO` mode). |
| `sim_Bowls_<input_filename>` | Bowls injected around the simulated sources (written when found, `AUTO` mode). |

With `DEBUG True` the intermediate products used for source subtraction, background estimation, normalization and
diagnostics are also kept (for example `bck1_sub_...`, `nosrcs_bck3_HF_REP_sub_...`, `sim_noise_and_bck_...`); they
are listed in `output_list.txt`. The `IMG_*` parameters act also in `DEBUG` mode: a file whose `IMG_*` parameter is
`False` is not kept.

## Important configuration parameters

All the parameters are documented in `default_config.txt`.

- `INPUT_IMAGE`: path to the reference FITS image or cube.
- `WORKDIR`: directory of the output products (created if it does not exist).
- `IMG_PARAMS`: `user` to use `USER_CDELT1`, `USER_CDELT2`, `USER_BMAJ`, `USER_BMIN` and `USER_BPA`; `header` to read
  pixel scale and beam from the FITS header (keywords set by `CDELT1_KEY`, `CDELT2_KEY`, `BMAJ_KEY`, `BMIN_KEY`,
  `BPA_KEY`; if missing, the program tries the WCS, other common keywords and the AIPS history record); `image` to
  measure the beam on the image (Gaussian fits of its compact sources).
- `MIN_VAL` / `MAX_VAL`: optional lower and upper input-pixel limits; pixels outside these limits are treated as
  problematic, except the cores of real sources above `MAX_VAL`.
- `CUTOUT`, `PIX_X_MIN`, `PIX_X_MAX`, `PIX_Y_MIN`, `PIX_Y_MAX`: enable processing of a sub-image. The maximum X/Y
  coordinates follow Python slice semantics and are excluded from the cutout.
- `BCK1_TYPE` / `BCK2_TYPE` / `HFN_TYPE`: simulate or copy from the original the large-scale background, the
  small-scale background and the high-frequency patterns (`Simulate` or `Original`).
- `NOISE_CONV`: auto-correlation function used to generate the simulated pixel-scale noise: the local ACF of the noise
  (`LOCAL_ACF`), the PSF (`PSF`), or both (`PSF_&_LOCAL_ACF`). In all cases the power spectrum and the pixel
  distribution of the simulated noise are then matched to those of the original noise.
- `RAD_PATT_ISOLATE` / `ELL_PATT_ISOLATE`: isolate the radial and/or elliptical patterns around the bright sources; the
  simulated sources receive the patterns of their original sources, proportional to the flux. `REP_TYPE`: patterns
  simulated (`Simulate`) or copied (`Original`). `IMG_RAD` and `IMG_ELL` control only the retention of the isolated
  component maps; they do not, by themselves, request the isolation.
- `REAL_SKY_IMAGE` and `NSIGMA_RSKY`: optionally add a real-sky FITS image and set the approximate significance of its
  brightest feature relative to the simulated noise. The real-sky image must have the same size as the (cutout of the)
  reference image; it is not reprojected onto the reference WCS.
- `ADD_SIM_SOURCES`: inject simulated sources.
- `SRCS_SIM_METHOD`: `AUTO` simulates the sources of the input image, one by one, with their own flux and size (only
  those above `SIM_REF_DEPTH` sigma); `USER` draws Gaussian sources from analytic distributions (`N_SIM_SRCS`,
  `SIM_SRCS_SIGMA_MIN`, `SIM_SRCS_SIGMA_MAX`, `SIM_POWER_LAW_IDX`, `SIM_SRCS_SIZE_MIN`, `SIM_SRCS_SIZE_MAX`,
  `SIM_SRCS_BETA`, `SIM_SRCS_SIGMA`).
- `SRCS_TYPE`: how the sources are reproduced (`Realistic`, `Fitted`, `SimpleGauss`, `Original`; see above).
- `SRCS_POSITION`: positions of the injected sources: random (`Random`), original (`Original`), or original only for
  the sources with radial/elliptical patterns (`Original_REP`, useful for pointed observations).
- `SIM_SRCS_PSF`: PSF of the simulated sources: the beam (`Beam`), the PSF measured on the image (`Image`), or the
  measured PSF only when the compact sources are significantly narrower than the beam (`Auto`).
- `SIM_SRCS_BORDER_CUT`: sources cut by the border of the science area in the input image are cut by the border in the
  simulation too.
- `ALL_IMG_PREFIX`: prefix of all the output files.
- `PS_REPORT`: write the diagnostic report.
- `SHOW_PLOT`: display diagnostic plots during processing.
- `DEBUG`: keep the intermediate products.
- `END_IN_PDB`: stop in the Python debugger (`pdb`) at the end of the run, with all the variables available for
  inspection. Leave it `False` for unattended/batch runs.

`HFN_SCALE` and `LS_BCK_TH_P` (section "INTERNAL PARAMETERS" of the configuration file) should not be modified. The
parameters of the methods (e.g. source-extraction depth, background-subtraction scales) are internal options of the
code, not configuration parameters. `SIM_REF_DEPTH` controls only the reference extraction of the `AUTO`
simulated-source workflow; it is not a general override for every extraction stage.

## Version history

### V2.0.1 — Cervaro

Versions 1.0.5 and 2.0.0 were internal and not released: this list includes their changes.

- Source Extractor replaced by SEP (Python library, through the new module `sep_sextractor.py`): no external program
  or configuration file needed (parameter `SEX_FOLDER` removed).
- New diagnostic report (`PS_REPORT`): pixel-flux distributions and power spectra of the original and simulated
  components (`PS_report_<image>.pdf/.txt`).
- Power spectra of the simulated noise and backgrounds matched to the original ones; correlations between the two
  backgrounds and between noise and backgrounds reproduced.
- Holes left by the removed sources filled with random patches with the measured power spectrum; coherent HF patterns
  (stripes, fringes) continued inside the holes; border of the science area taken into account.
- High-frequency patterns simulated (new parameter `HFN_TYPE`: `Simulate` or `Original`).
- Radial/elliptical patterns measured around each bright source and simulated around its simulated counterpart,
  proportional to the flux (new parameter `REP_TYPE`; new outputs `IMG_SIM_RAD`, `IMG_SIM_ELL`).
- Bowls around the sources, uniform part of the patterns and excess of noise around the bright sources reproduced
  around the simulated sources.
- Simulated sources: true beam with its position angle; deconvolved intrinsic shapes with their original orientation;
  sources cut by the border as in the input image (new parameter `SIM_SRCS_BORDER_CUT`).
- New parameter `SRCS_TYPE` (`Realistic`, `Fitted`, `SimpleGauss`, `Original`): sources not described by the catalog
  Gaussians reproduced with fitted multi-Gaussian models; `Realistic` adds random deformations.
- New parameters `SRCS_POSITION` (`Random`, `Original`, `Original_REP`) and `SIM_SRCS_PSF` (`Auto`, `Beam`, `Image`).
- `IMG_PARAMS image`: beam measured on the image; `IMG_PARAMS header`: also WCS, other common keywords and AIPS history.
- Source simulation: noise standard deviation measured with random apertures; in `AUTO` mode, non-scientific image
  areas excluded with a weighting map.
- `MAX_VAL` no longer masks the cores of real sources.
- Corrected output of the deep extraction (`IMG_SRCS_4SIM`): a background-subtracted image was written in place of the
  sources.
- New parameter `END_IN_PDB` (stop in `pdb` at the end; before: always with `DEBUG True`).
- Parallel computation of the analysis of the radial/elliptical patterns.
- `NOISE_CONV ACF` removed (the global power spectrum is reproduced by the power-spectrum matching). `WORKDIR` created
  if missing.

### V1.0.4 — Belice

- Replaced the previous random-pixel-image convolution approach for PSF-scale noise and background simulation with direct synthesis using the reference PSF/ACF. The new ACF-stamp methods are `deterministic_stamp_from_acf()` and `random_stamp_from_acf()`; residual pixel-scale artefacts are removed afterward.
- Moved small-scale background (`BCK2`) computation before the high-frequency-pattern computation.
- Improved identification of very extended, low-surface-brightness sources as background excesses.
- Improved hole filling after source removal. In addition to copying patches from nearby image regions, `fill_image_holes()` can use patches generated with an ACF similar to that in the surrounding region or the global image.
- Deepened compact-source extraction from approximately 4σ to 2.5σ.
- Added a combined output map containing compact, extended and very extended/source-residual components (`srcs_only_...`).
- Added the option to process a smaller image cutout.
- Improved patching after source removal and subtraction of sources/residuals from large- and small-scale background maps.
- Added optional injection of point-like and extended PSF-shaped simulated sources, including `AUTO` and `USER` population-generation modes.
- Added a strategy for identifying non-scientific image areas and corrected minor bugs.

### V1.0.3 — Noce

- Fixed handling of odd-sized and rectangular images.
- Added masking of NaNs, repeated pixel values, and values outside `MIN_VAL` / `MAX_VAL`; the `NP_...` image records problematic pixels as zero.
- Allowed image pixel scale and beam parameters to be read from the FITS header or supplied by the user.
- Added `ALL_IMG_PREFIX` and user selection of retained output images; `DEBUG` controls additional diagnostic products.
- Renamed `IMG_ELL_PATT` to `IMG_ELL` and `IMG_RAD_PATT` to `IMG_RAD`.
- Added execution-time reporting and fixed minor bugs.

### V1.0.2

- Fixed a bug affecting cube flattening when extracting radial and elliptical patterns.

### V1.0.1

- Removed a duplicated import and misleading comments.

## Citation

If you use NOISEMPIRE in a publication, please cite it through its Zenodo DOI: [10.5281/zenodo.21418286](https://doi.org/10.5281/zenodo.21418286) (all versions; the page also gives the DOI of each version). Source extraction uses SEP (Barbary 2016), which implements the core algorithms of Source Extractor (Bertin & Arnouts 1996): please cite them too.

## License

GNU General Public License v3.0 (see `LICENSE`).
