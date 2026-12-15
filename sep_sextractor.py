"""SEP-based, file-independent reimplementation of Source Extractor.

The public entry point is :func:`sim_SExtractor`.  Configuration is passed
through keyword arguments using familiar SExtractor parameter names.  No
SExtractor configuration, parameter, convolution-filter, or neural-network
files are read.

Requirements
------------
- numpy
- astropy
- sep >= 1.4.0

How it works
------------
Detection, deblending and cleaning are done by SEP, whose C code derives from
SExtractor's.  Everything SExtractor measures *afterwards* is done here by
numpy ports of SExtractor's own routines (scan.c, analyse.c, photom.c, back.c,
winpos.c, growth.c): the LOCAL photometric background, the isophotal
quantities (FLUX_ISO, ISOAREA, FLUX_MAX, THRESHOLD, FWHM_IMAGE, FLUX_ISOCOR),
Kron and Petrosian photometry (FLUX_AUTO, FLUX_PETRO), fixed apertures
(FLUX_APER), windowed centroids
(XWIN/YWIN) and FLAGS, including SExtractor's treatment of neighbouring
detections (MASK_TYPE CORRECT mirrors the contaminated pixels).  SEP's own
photometry routines are not used for these quantities because they treat the
local background, the neighbours and the masks differently, which is why the
earlier version of this module gave FLUX_AUTO values that did not agree with
SExtractor's.  The standard SExtractor .conv filters are reproduced
coefficient by coefficient.

The ports were checked against a SExtractor 2.28 binary run on synthetic
images; ``SIM_SEXTRACTOR_NOTES['known_differences']`` lists what is still not
identical.  The sim_SExtractor docstring has the details.

Changes in 1.1.0
----------------
SExtractor-faithful LOCAL background (BACKPHOTO_TYPE, BACKPHOTO_THICK,
BACK_PEARSON), MASK_TYPE CORRECT/BLANK, FLUX_ISO/ISOAREA/ISOAREAF/FLUX_MAX/
THRESHOLD/FLUX_ISOCOR, FLUX_AUTO and PHOT_AUTOAPERS, FLUX_PETRO, FLUX_APER, FWHM_IMAGE,
XWIN/YWIN/FLAGS_WIN, FLAGS bit values, FLUX_BEST, WEIGHT_TYPE NONE, the
BACKGROUND column, XPEAK/YPEAK, MAGERR (1.086), and the exact standard filters.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from functools import lru_cache
from typing import Optional

import numpy as np
import sep
from astropy.io import fits
from astropy.table import Table
from pdb import set_trace as stop # This way you can just write stop() to stop the program, and "c" or "continue" to continue.

try:
    from astropy.wcs import WCS
except Exception:  # pragma: no cover - optional WCS support
    WCS = None


__version__ = "1.1.0"

# SExtractor's 3x3 default convolution mask.
_DEFAULT_KERNEL = np.array(
    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
    dtype=np.float32,
) / 16.0

# A practical built-in default catalogue.  Users can select any supported
# SExtractor-style columns with CATALOG_COLUMNS.
DEFAULT_CATALOG_COLUMNS = (
    "NUMBER",
    "X_IMAGE", "Y_IMAGE",
    "FLUX_ISO", "FLUXERR_ISO", "MAG_ISO", "MAGERR_ISO",
    "FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER",
    "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
    "KRON_RADIUS", "BACKGROUND", "THRESHOLD", "FLUX_MAX",
    "ISOAREA_IMAGE", "XMIN_IMAGE", "YMIN_IMAGE", "XMAX_IMAGE", "YMAX_IMAGE",
    "XPEAK_IMAGE", "YPEAK_IMAGE",
    "A_IMAGE", "B_IMAGE", "THETA_IMAGE", "FWHM_IMAGE",
    "ELONGATION", "ELLIPTICITY", "FLAGS",
)

# Catalogue parameters available in this implementation. Vector-valued
# parameters (e.g. FLUX_APER) can be selected in full or by one-based index.
SUPPORTED_CATALOG_COLUMNS = (
    "NUMBER", "X_IMAGE", "Y_IMAGE", "X_IMAGE_DBL", "Y_IMAGE_DBL",
    "X2_IMAGE", "Y2_IMAGE", "XY_IMAGE", "ERRX2_IMAGE", "ERRY2_IMAGE", "ERRXY_IMAGE",
    "A_IMAGE", "B_IMAGE", "THETA_IMAGE", "CXX_IMAGE", "CYY_IMAGE", "CXY_IMAGE",
    "ERRA_IMAGE", "ERRB_IMAGE", "ERRTHETA_IMAGE", "XWIN_IMAGE", "YWIN_IMAGE",
    "FWHM_IMAGE", "FWHM_WORLD", "A_WORLD", "B_WORLD", "THETA_WORLD", "THETA_SKY", "THETA_J2000",
    "MU_MAX", "MU_THRESHOLD", "ELONGATION", "ELLIPTICITY", "POLAR_IMAGE",
    "XMIN_IMAGE", "YMIN_IMAGE", "XMAX_IMAGE", "YMAX_IMAGE", "XPEAK_IMAGE", "YPEAK_IMAGE",
    "FLUX_ISO", "FLUXERR_ISO", "MAG_ISO", "MAGERR_ISO",
    "FLUX_ISOCOR", "FLUXERR_ISOCOR", "MAG_ISOCOR", "MAGERR_ISOCOR",
    "FLUX_BEST", "FLUXERR_BEST", "MAG_BEST", "MAGERR_BEST",
    "FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER",
    "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
    "FLUX_PETRO", "FLUXERR_PETRO", "MAG_PETRO", "MAGERR_PETRO", "PETRO_RADIUS",
    "FLUX_RADIUS", "KRON_RADIUS", "BACKGROUND", "THRESHOLD", "FLUX_MAX",
    "ISOAREA_IMAGE", "ISOAREAF_IMAGE", "FLAGS", "FLAGS_WEIGHT", "FLAGS_WIN",
    "IMAFLAGS_ISO", "NLOWWEIGHT_ISO", "NIMAFLAGS_ISO", "SATURATED",
    "ALPHA_J2000", "DELTA_J2000", "X_WORLD", "Y_WORLD",
)

SIM_SEXTRACTOR_NOTES = {
    "implemented": (
        "background and RMS maps (SEP Background), thresholding, convolution "
        "filters (SExtractor's standard .conv files), extraction, deblending "
        "and cleaning (SEP), binary/variance/RMS weight maps, flag maps, and "
        "numpy ports of SExtractor's own measurement code: LOCAL photometric "
        "background, isophotal quantities, FWHM_IMAGE, Kron AUTO, Petrosian "
        "and fixed-aperture photometry with MASK_TYPE NONE/BLANK/CORRECT, "
        "PHOT_AUTOAPERS, windowed centroids, FLAGS, FLUX_ISOCOR and "
        "FLUX_BEST.  Also flux radii, common image and shape columns, WCS "
        "sky coordinates, FITS/ASCII catalogues and the principal check "
        "images."
    ),
    "known_differences": (
        "1) CLEAN: SExtractor merges the pixels of the detections it removes "
        "into the surviving object (FLUX_ISO, ISOAREAF, FLUX_ISOCOR, FLUX_MAX "
        "and the extent of that object, and FLUX_BEST when it is CROWDED); SEP "
        "only discards them, so these columns come out lower for the objects "
        "concerned (15-30 % of the objects in the test images, FLUX_ISO about "
        "0.66 of SExtractor's); the same objects can also carry TRUNCATED or "
        "CROWDED flags that SExtractor inherits from the swallowed fragments.  "
        "FLUX_AUTO, FLUX_APER, FLUX_PETRO, ISOAREA and the shape parameters "
        "are not affected.  SEP and SExtractor also clean slightly different "
        "sets of objects (974 vs 967 in the main test image).  "
        "2) The LOCAL background is bit-identical to SExtractor's for about "
        "half of the objects; for the others it differs by about 1 % of the "
        "pixel noise, because SExtractor blanks and restores the pixels of "
        "cleaned and sibling detections in an order that is not reproduced "
        "exactly.  "
        "3) The BACKGROUND column is sampled from SEP's spline-interpolated "
        "background map; SExtractor interpolates the mesh bilinearly "
        "(difference of order 1 % of the noise).  "
        "4) FLUX_RADIUS differs by about 0.5 % (SEP's flux_radius), more for "
        "merged objects, and XWIN/YWIN of deblended objects inherit that.  "
        "5) SExtractor reads the image in strips (MEMORY_BUFSIZE) and flushes "
        "objects early (MEMORY_OBJSTACK); the blanking order this implies is "
        "not reproduced for detections that span more rows than the strip."
    ),
    "approximated": (
        "MAP_VAR/MAP_WEIGHT rescaling (RESCALE_WEIGHTS=Y as in SExtractor, "
        "agreeing to ~0.1 %, the N option is not available); world-coordinate "
        "shape transforms; analytic Gaussian/top-hat/mexhat filters whose FWHM or "
        "size is overridden; the APERTURES check image (filled Kron ellipses "
        "labelled by object number, not SExtractor's outlines); and some "
        "catalogue error/flag semantics."
    ),
    "not_implemented": (
        "DETECT_TYPE PHOTO, neural-network CLASS_STAR, PSF/model/SOM fitting, "
        "association tables, double-image mode, INTERP_TYPE pixel repair "
        "and FILTER_THRESH (retina filtering)."
    ),
}


# ---------------------------------------------------------------------------
# Small general helpers
# ---------------------------------------------------------------------------


def _yes(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().upper() in {"Y", "YES", "TRUE", "1", "ON"}


def _as_float_list(value, name: str) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    elif np.isscalar(value):
        return [float(value)]
    out = [float(v) for v in value]
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite numbers.")
    return out


def _as_pair(value, name: str) -> tuple[float, float]:
    vals = _as_float_list(value, name)
    if len(vals) == 1:
        vals *= 2
    if len(vals) != 2:
        raise ValueError(f"{name} must contain one or two values.")
    return float(vals[0]), float(vals[1])


def _read_image_or_array(value, name: str):
    """Return (2D array copy, FITS header or None) from path or ndarray."""
    if isinstance(value, (str, bytes, os.PathLike)):
        filename = os.fspath(value)
        with fits.open(filename, memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None:
                    arr = np.asarray(hdu.data).copy()
                    hdr = hdu.header.copy()
                    break
            else:
                raise ValueError(f"No image data found in {filename!r}.")
    else:
        arr = np.asarray(value).copy()
        hdr = None

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional image; got shape {arr.shape}.")
    return arr, hdr


def _native_float32(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def _mag_from_flux(flux, zeropoint: float):
    flux = np.asarray(flux, dtype=np.float64)
    result = np.full(flux.shape, 99.0, dtype=np.float64)
    good = np.isfinite(flux) & (flux > 0)
    result[good] = zeropoint - 2.5 * np.log10(flux[good])
    return result


def _mag_error(flux, fluxerr):
    flux = np.asarray(flux, dtype=np.float64)
    fluxerr = np.asarray(fluxerr, dtype=np.float64)
    result = np.full(np.broadcast_shapes(flux.shape, fluxerr.shape), 99.0, dtype=np.float64)
    flux, fluxerr = np.broadcast_arrays(flux, fluxerr)
    good = np.isfinite(flux) & np.isfinite(fluxerr) & (flux > 0) & (fluxerr >= 0)
    result[good] = 1.086 * fluxerr[good] / flux[good]
    return result


def _isocor_flux(flux_iso, fluxerr_iso, fdnpix, dthresh):
    """SExtractor's computeisocorflux() (FLUX_ISOCOR / FLUXERR_ISOCOR)."""
    flux = np.asarray(flux_iso, dtype=np.float64)
    ferr = np.asarray(fluxerr_iso, dtype=np.float64)
    npix = np.asarray(fdnpix, dtype=np.float64)
    thr = np.asarray(dthresh, dtype=np.float64)
    with np.errstate(all="ignore"):
        ati = np.where(flux > 0.0, npix * thr / flux, 0.0)
        ati = np.clip(ati, 0.0, 1.0)
        eta = 1.0 - 0.196099 * ati - 0.751208 * ati * ati
        fcor = flux / eta
        sigtv = ferr * ferr / (flux * flux)
        dati = np.where(npix > 0, ati * np.sqrt(sigtv + 1.0 / npix), 0.0)
        dati = 0.196099 * dati + 0.751208 * 2.0 * ati * dati
        ecor = np.where(flux > 0.0, np.sqrt(sigtv + dati * dati) * flux, ferr)
    return fcor, ecor, eta


def _integral_image(array: np.ndarray) -> np.ndarray:
    return np.pad(
        np.cumsum(np.cumsum(array, axis=0, dtype=np.float64), axis=1, dtype=np.float64),
        ((1, 0), (1, 0)),
        mode="constant",
    )


def _rect_sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    """Sum over [y0:y1, x0:x1] using a padded integral image."""
    return float(
        integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    )


# ---------------------------------------------------------------------------
# Internal convolution filters; no .conv files are needed.
# ---------------------------------------------------------------------------


# SExtractor's standard filter files (config/*.conv), coefficient by coefficient:
# name -> (mask width, normalise?, values in row-major order).
_SEX_CONV_FILES = {
    "block_3x3": (3, True, (
        1, 1, 1,
        1, 1, 1,
        1, 1, 1,
    )),
    "default": (3, True, (
        1, 2, 1,
        2, 4, 2,
        1, 2, 1,
    )),
    "gauss_1.5_3x3": (3, True, (
        0.109853, 0.300700, 0.109853,
        0.300700, 0.823102, 0.300700,
        0.109853, 0.300700, 0.109853,
    )),
    "gauss_2.0_3x3": (3, True, (
        0.260856, 0.483068, 0.260856,
        0.483068, 0.894573, 0.483068,
        0.260856, 0.483068, 0.260856,
    )),
    "gauss_2.0_5x5": (5, True, (
        0.006319, 0.040599, 0.075183, 0.040599, 0.006319,
        0.040599, 0.260856, 0.483068, 0.260856, 0.040599,
        0.075183, 0.483068, 0.894573, 0.483068, 0.075183,
        0.040599, 0.260856, 0.483068, 0.260856, 0.040599,
        0.006319, 0.040599, 0.075183, 0.040599, 0.006319,
    )),
    "gauss_2.5_5x5": (5, True, (
        0.034673, 0.119131, 0.179633, 0.119131, 0.034673,
        0.119131, 0.409323, 0.617200, 0.409323, 0.119131,
        0.179633, 0.617200, 0.930649, 0.617200, 0.179633,
        0.119131, 0.409323, 0.617200, 0.409323, 0.119131,
        0.034673, 0.119131, 0.179633, 0.119131, 0.034673,
    )),
    "gauss_3.0_5x5": (5, True, (
        0.092163, 0.221178, 0.296069, 0.221178, 0.092163,
        0.221178, 0.530797, 0.710525, 0.530797, 0.221178,
        0.296069, 0.710525, 0.951108, 0.710525, 0.296069,
        0.221178, 0.530797, 0.710525, 0.530797, 0.221178,
        0.092163, 0.221178, 0.296069, 0.221178, 0.092163,
    )),
    "gauss_3.0_7x7": (7, True, (
        0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963,
        0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388,
        0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328,
        0.068707, 0.296069, 0.710525, 0.951108, 0.710525, 0.296069, 0.068707,
        0.051328, 0.221178, 0.530797, 0.710525, 0.530797, 0.221178, 0.051328,
        0.021388, 0.092163, 0.221178, 0.296069, 0.221178, 0.092163, 0.021388,
        0.004963, 0.021388, 0.051328, 0.068707, 0.051328, 0.021388, 0.004963,
    )),
    "gauss_4.0_7x7": (7, True, (
        0.047454, 0.109799, 0.181612, 0.214776, 0.181612, 0.109799, 0.047454,
        0.109799, 0.254053, 0.420215, 0.496950, 0.420215, 0.254053, 0.109799,
        0.181612, 0.420215, 0.695055, 0.821978, 0.695055, 0.420215, 0.181612,
        0.214776, 0.496950, 0.821978, 0.972079, 0.821978, 0.496950, 0.214776,
        0.181612, 0.420215, 0.695055, 0.821978, 0.695055, 0.420215, 0.181612,
        0.109799, 0.254053, 0.420215, 0.496950, 0.420215, 0.254053, 0.109799,
        0.047454, 0.109799, 0.181612, 0.214776, 0.181612, 0.109799, 0.047454,
    )),
    "gauss_5.0_9x9": (9, True, (
        0.030531, 0.065238, 0.112208, 0.155356, 0.173152, 0.155356, 0.112208, 0.065238, 0.030531,
        0.065238, 0.139399, 0.239763, 0.331961, 0.369987, 0.331961, 0.239763, 0.139399, 0.065238,
        0.112208, 0.239763, 0.412386, 0.570963, 0.636368, 0.570963, 0.412386, 0.239763, 0.112208,
        0.155356, 0.331961, 0.570963, 0.790520, 0.881075, 0.790520, 0.570963, 0.331961, 0.155356,
        0.173152, 0.369987, 0.636368, 0.881075, 0.982004, 0.881075, 0.636368, 0.369987, 0.173152,
        0.155356, 0.331961, 0.570963, 0.790520, 0.881075, 0.790520, 0.570963, 0.331961, 0.155356,
        0.112208, 0.239763, 0.412386, 0.570963, 0.636368, 0.570963, 0.412386, 0.239763, 0.112208,
        0.065238, 0.139399, 0.239763, 0.331961, 0.369987, 0.331961, 0.239763, 0.139399, 0.065238,
        0.030531, 0.065238, 0.112208, 0.155356, 0.173152, 0.155356, 0.112208, 0.065238, 0.030531,
    )),
    "mexhat_1.5_5x5": (5, True, (
        -0.000109, -0.002374, -0.006302, -0.002374, -0.000109,
        -0.002374, -0.032222, -0.025569, -0.032222, -0.002374,
        -0.006302, -0.025569, 0.276021, -0.025569, -0.006302,
        -0.002374, -0.032222, -0.025569, -0.032222, -0.002374,
        -0.000109, -0.002374, -0.006302, -0.002374, -0.000109,
    )),
    "mexhat_2.0_7x7": (7, True, (
        -0.000006, -0.000132, -0.000849, -0.001569, -0.000849, -0.000132, -0.000006,
        -0.000132, -0.002989, -0.017229, -0.028788, -0.017229, -0.002989, -0.000132,
        -0.000849, -0.017229, -0.042689, 0.023455, -0.042689, -0.017229, -0.000849,
        -0.001569, -0.028788, 0.023455, 0.356183, 0.023455, -0.028788, -0.001569,
        -0.000849, -0.017229, -0.042689, 0.023455, -0.042689, -0.017229, -0.000849,
        -0.000132, -0.002989, -0.017229, -0.028788, -0.017229, -0.002989, -0.000132,
        -0.000006, -0.000132, -0.000849, -0.001569, -0.000849, -0.000132, -0.000006,
    )),
    "mexhat_2.5_7x7": (7, True, (
        -0.000284, -0.002194, -0.007273, -0.010722, -0.007273, -0.002194, -0.000284,
        -0.002194, -0.015640, -0.041259, -0.050277, -0.041259, -0.015640, -0.002194,
        -0.007273, -0.041259, -0.016356, 0.095837, -0.016356, -0.041259, -0.007273,
        -0.010722, -0.050277, 0.095837, 0.402756, 0.095837, -0.050277, -0.010722,
        -0.007273, -0.041259, -0.016356, 0.095837, -0.016356, -0.041259, -0.007273,
        -0.002194, -0.015640, -0.041259, -0.050277, -0.041259, -0.015640, -0.002194,
        -0.000284, -0.002194, -0.007273, -0.010722, -0.007273, -0.002194, -0.000284,
    )),
    "mexhat_3.0_9x9": (9, True, (
        -0.000041, -0.000316, -0.001357, -0.003226, -0.004294, -0.003226, -0.001357, -0.000316, -0.000041,
        -0.000316, -0.002428, -0.010013, -0.022204, -0.028374, -0.022204, -0.010013, -0.002428, -0.000316,
        -0.001357, -0.010013, -0.035450, -0.054426, -0.050313, -0.054426, -0.035450, -0.010013, -0.001357,
        -0.003226, -0.022204, -0.054426, 0.033057, 0.164532, 0.033057, -0.054426, -0.022204, -0.003226,
        -0.004294, -0.028374, -0.050313, 0.164532, 0.429860, 0.164532, -0.050313, -0.028374, -0.004294,
        -0.003226, -0.022204, -0.054426, 0.033057, 0.164532, 0.033057, -0.054426, -0.022204, -0.003226,
        -0.001357, -0.010013, -0.035450, -0.054426, -0.050313, -0.054426, -0.035450, -0.010013, -0.001357,
        -0.000316, -0.002428, -0.010013, -0.022204, -0.028374, -0.022204, -0.010013, -0.002428, -0.000316,
        -0.000041, -0.000316, -0.001357, -0.003226, -0.004294, -0.003226, -0.001357, -0.000316, -0.000041,
    )),
    "mexhat_4.0_9x9": (9, True, (
        -0.002250, -0.007092, -0.015640, -0.024467, -0.028187, -0.024467, -0.015640, -0.007092, -0.002250,
        -0.007092, -0.021141, -0.041403, -0.054742, -0.057388, -0.054742, -0.041403, -0.021141, -0.007092,
        -0.015640, -0.041403, -0.057494, -0.024939, 0.008058, -0.024939, -0.057494, -0.041403, -0.015640,
        -0.024467, -0.054742, -0.024939, 0.145167, 0.271470, 0.145167, -0.024939, -0.054742, -0.024467,
        -0.028187, -0.057388, 0.008058, 0.271470, 0.459236, 0.271470, 0.008058, -0.057388, -0.028187,
        -0.024467, -0.054742, -0.024939, 0.145167, 0.271470, 0.145167, -0.024939, -0.054742, -0.024467,
        -0.015640, -0.041403, -0.057494, -0.024939, 0.008058, -0.024939, -0.057494, -0.041403, -0.015640,
        -0.007092, -0.021141, -0.041403, -0.054742, -0.057388, -0.054742, -0.041403, -0.021141, -0.007092,
        -0.002250, -0.007092, -0.015640, -0.024467, -0.028187, -0.024467, -0.015640, -0.007092, -0.002250,
    )),
    "mexhat_5.0_11x11": (11, True, (
        -0.002172, -0.005657, -0.011702, -0.019279, -0.025644, -0.028106, -0.025644, -0.019279, -0.011702, -0.005657, -0.002172,
        -0.005657, -0.014328, -0.028098, -0.042680, -0.052065, -0.054833, -0.052065, -0.042680, -0.028098, -0.014328, -0.005657,
        -0.011702, -0.028098, -0.049016, -0.059439, -0.051288, -0.043047, -0.051288, -0.059439, -0.049016, -0.028098, -0.011702,
        -0.019279, -0.042680, -0.059439, -0.030431, 0.047481, 0.093729, 0.047481, -0.030431, -0.059439, -0.042680, -0.019279,
        -0.025644, -0.052065, -0.051288, 0.047481, 0.235153, 0.339248, 0.235153, 0.047481, -0.051288, -0.052065, -0.025644,
        -0.028106, -0.054833, -0.043047, 0.093729, 0.339248, 0.473518, 0.339248, 0.093729, -0.043047, -0.054833, -0.028106,
        -0.025644, -0.052065, -0.051288, 0.047481, 0.235153, 0.339248, 0.235153, 0.047481, -0.051288, -0.052065, -0.025644,
        -0.019279, -0.042680, -0.059439, -0.030431, 0.047481, 0.093729, 0.047481, -0.030431, -0.059439, -0.042680, -0.019279,
        -0.011702, -0.028098, -0.049016, -0.059439, -0.051288, -0.043047, -0.051288, -0.059439, -0.049016, -0.028098, -0.011702,
        -0.005657, -0.014328, -0.028098, -0.042680, -0.052065, -0.054833, -0.052065, -0.042680, -0.028098, -0.014328, -0.005657,
        -0.002172, -0.005657, -0.011702, -0.019279, -0.025644, -0.028106, -0.025644, -0.019279, -0.011702, -0.005657, -0.002172,
    )),
    "tophat_1.5_3x3": (3, True, (
        0.000000, 0.180000, 0.000000,
        0.180000, 1.000000, 0.180000,
        0.000000, 0.180000, 0.000000,
    )),
    "tophat_2.0_3x3": (3, True, (
        0.080000, 0.460000, 0.080000,
        0.460000, 1.000000, 0.460000,
        0.080000, 0.460000, 0.080000,
    )),
    "tophat_2.5_3x3": (3, True, (
        0.260000, 0.700000, 0.260000,
        0.700000, 1.000000, 0.700000,
        0.260000, 0.700000, 0.260000,
    )),
    "tophat_3.0_3x3": (3, True, (
        0.560000, 0.980000, 0.560000,
        0.980000, 1.000000, 0.980000,
        0.560000, 0.980000, 0.560000,
    )),
    "tophat_4.0_5x5": (5, True, (
        0.000000, 0.220000, 0.480000, 0.220000, 0.000000,
        0.220000, 0.990000, 1.000000, 0.990000, 0.220000,
        0.480000, 1.000000, 1.000000, 1.000000, 0.480000,
        0.220000, 0.990000, 1.000000, 0.990000, 0.220000,
        0.000000, 0.220000, 0.480000, 0.220000, 0.000000,
    )),
    "tophat_5.0_5x5": (5, True, (
        0.150000, 0.770000, 1.000000, 0.770000, 0.150000,
        0.770000, 1.000000, 1.000000, 1.000000, 0.770000,
        1.000000, 1.000000, 1.000000, 1.000000, 1.000000,
        0.770000, 1.000000, 1.000000, 1.000000, 0.770000,
        0.150000, 0.770000, 1.000000, 0.770000, 0.150000,
    )),
}


def _sex_conv_kernel(name: str) -> np.ndarray:
    """Kernel of one of SExtractor's standard .conv files, normalised as getconv() does."""
    width, normalise, values = _SEX_CONV_FILES[name]
    kernel = np.array(values, dtype=np.float32).reshape(-1, width)
    if normalise:
        k64 = kernel.astype(np.float64)
        total = float(np.sum(np.abs(k64)))
        if total == 0.0:  # zero-sum filter: SExtractor switches to variance mode
            total = float(np.sqrt(np.sum(k64 * k64)))
        kernel = (k64 / total).astype(np.float32)
    return np.ascontiguousarray(kernel)


@lru_cache(maxsize=64)
def _cached_filter(name: str, fwhm_override: Optional[float], size_override: Optional[tuple[int, int]]):
    """Build a common SExtractor-style filter from its descriptive name."""
    clean = os.path.basename(str(name)).lower()
    if clean.endswith(".conv"):
        clean = clean[:-5]

    # SExtractor's own filter files, coefficient by coefficient (unless the
    # caller overrides FILTER_FWHM / FILTER_SIZE, which asks for a new kernel).
    if fwhm_override is None and size_override is None:
        key = {"default_conv": "default", "block3x3": "block_3x3"}.get(clean, clean).replace("-", "_")
        if key in _SEX_CONV_FILES:
            return _sex_conv_kernel(key)

    if clean in {"default", "default_conv"}:
        return _DEFAULT_KERNEL.copy()

    if clean in {"block_3x3", "block3x3"}:
        return np.ones((3, 3), dtype=np.float32) / 9.0

    match = re.fullmatch(r"(gauss|tophat|mexhat)[_-]([0-9]+(?:\.[0-9]+)?)[_-]([0-9]+)x([0-9]+)", clean)
    if match:
        filter_kind = match.group(1)
        default_fwhm = float(match.group(2))
        default_nx = int(match.group(3))
        default_ny = int(match.group(4))
    elif clean in {"gauss", "tophat", "mexhat"}:
        # Also accept a filter type alone with FILTER_FWHM/FILTER_SIZE.
        filter_kind = clean
        default_fwhm = 2.5
        default_nx = default_ny = 5
    else:
        raise ValueError(
            f"Unsupported FILTER_NAME={name!r}. Use default.conv, block_3x3.conv, "
            "gauss, tophat, mexhat, a descriptor such as gauss_2.5_5x5.conv, "
            "or pass FILTER_KERNEL as a NumPy array."
        )

    fwhm = float(fwhm_override) if fwhm_override is not None else default_fwhm
    nx = size_override[0] if size_override is not None else default_nx
    ny = size_override[1] if size_override is not None else default_ny

    if nx < 1 or ny < 1 or nx % 2 == 0 or ny % 2 == 0:
        raise ValueError("FILTER_SIZE must contain positive odd dimensions.")
    if fwhm <= 0:
        raise ValueError("FILTER_FWHM must be positive.")

    xx = np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0
    yy = np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0
    X, Y = np.meshgrid(xx, yy)
    rr2 = X * X + Y * Y

    if filter_kind == "gauss":
        # Preserve the standard SExtractor gauss_2.5_5x5.conv coefficients
        # exactly.  Other Gaussian sizes are generated analytically below.
        if np.isclose(fwhm, 2.5) and nx == 5 and ny == 5:
            kernel = np.array(
                [
                    [0.034673, 0.119131, 0.179633, 0.119131, 0.034673],
                    [0.119131, 0.409323, 0.617200, 0.409323, 0.119131],
                    [0.179633, 0.617200, 0.930649, 0.617200, 0.179633],
                    [0.119131, 0.409323, 0.617200, 0.409323, 0.119131],
                    [0.034673, 0.119131, 0.179633, 0.119131, 0.034673],
                ],
                dtype=np.float64,
            )
        else:
            sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            kernel = np.exp(-0.5 * rr2 / sigma**2)
        # SExtractor marks its standard kernels CONV NORM.
        kernel /= kernel.sum()

    elif filter_kind == "tophat":
        # FWHM is interpreted as the diameter of the circular top-hat.
        kernel = (rr2 <= (fwhm / 2.0) ** 2).astype(np.float64)
        if not np.any(kernel):
            kernel[ny // 2, nx // 2] = 1.0
        kernel /= kernel.sum()

    else:  # mexhat: zero-sum Laplacian-of-Gaussian approximation
        sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        u = rr2 / sigma**2
        kernel = (2.0 - u) * np.exp(-0.5 * u)
        kernel -= kernel.mean()
        norm = np.sqrt(np.sum(kernel**2))
        if norm > 0:
            kernel /= norm

    return np.ascontiguousarray(kernel, dtype=np.float32)


def _make_filter(FILTER, FILTER_NAME, FILTER_KERNEL, FILTER_FWHM, FILTER_SIZE, FILTER_NORM):
    if not _yes(FILTER):
        return None
    if FILTER_KERNEL is not None:
        kernel = np.asarray(FILTER_KERNEL, dtype=np.float32)
        if kernel.ndim != 2 or not np.all(np.isfinite(kernel)):
            raise ValueError("FILTER_KERNEL must be a finite 2D array.")
        kernel = np.ascontiguousarray(kernel)
        if _yes(FILTER_NORM):
            kernel_sum = float(np.sum(kernel, dtype=np.float64))
            if not np.isfinite(kernel_sum) or abs(kernel_sum) < 1.0e-15:
                raise ValueError(
                    "FILTER_NORM=True requires a non-zero-sum custom kernel; "
                    "set FILTER_NORM=False for zero-sum filters."
                )
            kernel = kernel / kernel_sum
    else:
        size = None
        if FILTER_SIZE is not None:
            sx, sy = _as_pair(FILTER_SIZE, "FILTER_SIZE")
            size = (int(round(sx)), int(round(sy)))
        kernel = _cached_filter(str(FILTER_NAME), FILTER_FWHM, size).copy()

    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Convolution kernels must have odd dimensions.")
    if not np.any(kernel):
        raise ValueError("FILTER_KERNEL cannot be all zeros.")
    return kernel


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SExtractor-faithful measurement stage.
#
# SEP and SExtractor share the same detection / deblending / cleaning code, so
# the *detection* stage is left to SEP.  What differs is everything that
# SExtractor does afterwards (back.c, scan.c, analyse.c, photom.c):
#
# * detected pixels are blanked (-BIG) in the measurement image, with a
#   row-lag of convh/2 rows while the scan is running;
# * the LOCAL background is estimated at detection time with a histogram
#   estimator (backstat()/backguess()) in a rectangular annulus;
# * every object's own pixels are pasted back before its photometry, the
#   pixels of all the other detections stay blanked and are replaced by their
#   mirror image (MASK_TYPE CORRECT) or by zero;
# * Kron photometry is done in two passes with SExtractor's own rules
#   (computeautoflux()), aperture photometry uses 5x5 sub-sampling of the
#   border pixels (computeaperflux()).
#
# The functions below are numpy ports of those routines.  Arithmetic is done
# in float32 / float64 exactly where the C code uses float / double, so that
# pixel membership of apertures is decided in the same way.
# ---------------------------------------------------------------------------

_F32 = np.float32
_KRON_NSIG = 6.0           # KRON_NSIG = 3 * MARGIN_SCALE (MARGIN_SCALE = 2.0)
_CROWD_THRESHOLD = 0.1     # photom.h
_APER_OVERSAMP = 5         # photom.h
_QUANTIF_NSIGMA = 5        # back.h
_QUANTIF_NMAXLEVELS = 4096
_QUANTIF_AMIN = 4
_OBJ_CROWDED = 0x0001      # SExtractor FLAGS bits
_OBJ_MERGED = 0x0002
_OBJ_SATUR = 0x0004
_OBJ_TRUNC = 0x0008
_OBJ_APERT_PB = 0x0010


def _rint_f32(x) -> int:
    """SExtractor's RINT(x) = (int)floor(x + 0.5), for a float32 argument."""
    return int(math.floor(float(x) + 0.5))


def _two_pointer_split(hist: np.ndarray):
    """Closed form of the double-ended scan used by backguess().

    backguess() walks a histogram from both ends: at every step it takes the
    next bin from the low side if ``lowsum < highsum`` and from the high side
    otherwise, until all bins have been consumed.  This is a merge of the two
    sorted sequences of partial sums (ties go to the high side), so the number
    ``k`` of bins taken from the low side can be found with one searchsorted.

    Returns ``(k, lowsum, highsum)``.
    """
    n = hist.size
    cs = np.cumsum(hist, dtype=np.int64)
    total = int(cs[-1])
    low = np.empty(n, dtype=np.int64)       # low[k] = sum of the first k bins
    low[0] = 0
    low[1:] = cs[:-1]
    high = np.empty(n, dtype=np.int64)      # high[j] = sum of the last j bins
    high[0] = 0
    high[1:] = (total - cs[:-1])[::-1]
    pos = np.arange(n, dtype=np.int64) + np.searchsorted(high, low, side="right")
    k = int(np.count_nonzero(pos < n))
    lowsum = int(low[k]) if k < n else total
    return k, lowsum, total - lowsum


def _backguess_reference(histo, nlevels, qzero, qscale, bmean, pearson):
    """Literal (slow) transcription of SExtractor's backguess(); used for tests."""
    nlm1 = nlevels - 1
    lcut, hcut = 0, nlm1
    sig = 10.0 * nlm1
    sig1 = 1.0
    medfac = pearson
    meafac = pearson - 1.0
    mea = med = float(bmean)
    n = 100
    while True:
        go = n > 0
        n -= 1
        if not (go and sig >= 0.1 and abs(sig / sig1 - 1.0) > 1.0e-4):
            break
        sig1 = sig
        total = 0
        mea = sig = 0.0
        lowsum = highsum = 0
        ilow, ihigh = lcut, hcut
        for i in range(lcut, hcut + 1):
            if lowsum < highsum:
                lowsum += int(histo[ilow])
                ilow += 1
            else:
                highsum += int(histo[ihigh])
                ihigh -= 1
            p = int(histo[i])
            total += p
            dpix = float(p) * i
            mea += dpix
            sig += dpix * i
        if ihigh >= 0:
            den = 2.0 * float(max(histo[ilow], histo[ihigh]))
            num = float(highsum) - float(lowsum)
            with np.errstate(all="ignore"):
                med = float(ihigh) + 0.5 + float(np.float64(num) / np.float64(den))
        else:
            med = 0.0
        if total:
            mea /= float(total)
            sig = sig / total - mea * mea
        sig = math.sqrt(sig) if sig > 0.0 else 0.0
        ft = med - 3.0 * sig
        if not np.isfinite(ft):
            break
        lcut = int(ft + 0.5 if ft > 0.0 else ft - 0.5) if ft > 0.0 else 0
        ft = med + 3.0 * sig
        if not np.isfinite(ft):
            break
        hcut = int(ft + 0.5 if ft > 0.0 else ft - 0.5) if ft < nlm1 else nlm1
    if abs(sig) > 0.0:
        if abs((mea - med) / sig) < 0.3:
            mean = float(qzero) + (medfac * med - meafac * mea) * float(qscale)
        else:
            mean = float(qzero) + med * float(qscale)
    else:
        mean = float(qzero) + mea * float(qscale)
    return float(_F32(mean)), float(_F32(sig * float(qscale)))


def _backguess(histo, nlevels, qzero, qscale, bmean, pearson):
    """Vectorised backguess(): same result as :func:`_backguess_reference`."""
    nlm1 = nlevels - 1
    lcut, hcut = 0, nlm1
    sig = 10.0 * nlm1
    sig1 = 1.0
    medfac = pearson
    meafac = pearson - 1.0
    mea = med = float(bmean)
    n = 100
    while True:
        go = n > 0
        n -= 1
        if not (go and sig >= 0.1 and abs(sig / sig1 - 1.0) > 1.0e-4):
            break
        sig1 = sig
        h = histo[lcut:hcut + 1]
        k, lowsum, highsum = _two_pointer_split(h)
        idx = np.arange(lcut, hcut + 1, dtype=np.float64)
        hf = h.astype(np.float64)
        total = int(h.sum())
        mea = float(np.dot(hf, idx))
        sig = float(np.dot(hf * idx, idx))
        ihigh = lcut + k - 1
        ilow = lcut + k
        if ihigh >= 0:
            den = 2.0 * float(max(histo[ilow], histo[ihigh]))
            num = float(highsum) - float(lowsum)
            with np.errstate(all="ignore"):
                med = float(ihigh) + 0.5 + float(np.float64(num) / np.float64(den))
        else:
            med = 0.0
        if total:
            mea /= float(total)
            sig = sig / total - mea * mea
        sig = math.sqrt(sig) if sig > 0.0 else 0.0
        ft = med - 3.0 * sig
        if not np.isfinite(ft):
            break
        lcut = int(ft + 0.5 if ft > 0.0 else ft - 0.5) if ft > 0.0 else 0
        ft = med + 3.0 * sig
        if not np.isfinite(ft):
            break
        hcut = int(ft + 0.5 if ft > 0.0 else ft - 0.5) if ft < nlm1 else nlm1
    if abs(sig) > 0.0:
        if abs((mea - med) / sig) < 0.3:
            mean = float(qzero) + (medfac * med - meafac * mea) * float(qscale)
        else:
            mean = float(qzero) + med * float(qscale)
    else:
        mean = float(qzero) + mea * float(qscale)
    return float(_F32(mean)), float(_F32(sig * float(qscale)))


def _sex_back_estimate(pix: np.ndarray, pearson: float = 2.5):
    """Port of the body of SExtractor's localback(): backstat() + backguess().

    ``pix`` is the float32 vector of valid pixels of the annulus.  Returns
    ``(dbkg, sigbkg)`` or ``None`` when no estimate is possible.
    """
    npix = int(pix.size)
    if npix == 0:
        return None
    p = pix.astype(np.float64)
    mean = float(p.sum()) / npix
    sig = float(np.dot(p, p)) / npix - mean * mean
    sigma = math.sqrt(sig) if sig > 0.0 else 0.0
    lcut = float(_F32(mean - 2.0 * sigma))
    hcut = float(_F32(mean + 2.0 * sigma))
    keep = p[(p <= hcut) & (p >= lcut)]
    n2 = int(keep.size)
    if n2 == 0:
        return None
    mean = float(keep.sum()) / n2
    sig = float(np.dot(keep, keep)) / n2 - mean * mean
    sigma = math.sqrt(sig) if sig > 0.0 else 0.0
    bmean = float(_F32(mean))
    step = math.sqrt(2.0 / math.pi) * _QUANTIF_NSIGMA / _QUANTIF_AMIN
    nlevels = int(step * n2 + 1)
    if nlevels > _QUANTIF_NMAXLEVELS:
        nlevels = _QUANTIF_NMAXLEVELS
    qscale = _F32(2 * _QUANTIF_NSIGMA * sigma / nlevels) if sigma > 0.0 else _F32(1.0)
    qzero = _F32(mean - _QUANTIF_NSIGMA * sigma)
    cste = _F32(0.499999 - float(_F32(qzero / qscale)))
    with np.errstate(all="ignore"):
        pos = (pix / qscale + cste)
        bins = pos.astype(np.int64)
    bins = bins[(bins >= 0) & (bins < nlevels)]
    histo = np.bincount(bins, minlength=nlevels).astype(np.int64)
    return _backguess(histo, nlevels, qzero, qscale, bmean, pearson)


def _sex_localback(img, bad, det, xmin, xmax, ymin, ymax, ylast_blank, pbs, pearson):
    """SExtractor's localback() for one object.

    ``img``     background-subtracted float32 image (strip content),
    ``bad``     pixels that are -BIG from the start (NaN, masked, ...),
    ``det``     all pixels above the detection threshold (they are blanked),
    ``xmin..ymax``  inclusive bounding box of the object,
    ``ylast_blank`` last image row that is already blanked when the object is
                analysed (blanking lags the scan by convh/2 rows).
    Returns ``(dbkg, sigbkg_or_None)``; dbkg is 0 when the annulus does not fit
    inside the image, as in SExtractor.
    """
    h, w = img.shape
    oxsize = xmax - xmin + 1
    oysize = ymax - ymin + 1
    bxnml = oxsize // 4 if oxsize < w // 2 else (w - oxsize) // 4
    bynml = oysize // 4 if oysize < h // 2 else (h - oysize) // 4
    ixmin = xmin - bxnml
    ixmax = xmax + 1 + bxnml
    iymin = ymin - bynml
    iymax = ymax + 1 + bynml
    bxmin = ixmin - pbs
    bxmax = ixmax + pbs
    bymin = iymin - pbs
    bymax = iymax + pbs
    if not (bymin >= 0 and bymax < h and bxmin >= 0 and bxmax < w):
        return 0.0, None
    win = img[bymin:bymax, bxmin:bxmax]
    ok = ~bad[bymin:bymax, bxmin:bxmax]
    nblank = min(bymax, ylast_blank + 1) - bymin      # rows already blanked
    if nblank > 0:
        ok[:nblank] &= ~det[bymin:bymin + nblank, bxmin:bxmax]
    ok[iymin - bymin:iymax - bymin, ixmin - bxmin:ixmax - bxmin] = False
    est = _sex_back_estimate(win[ok], pearson)
    if est is None:
        return 0.0, None
    return est[0], est[1]


def _sex_boxes(mx, my, dxlim, dylim, w, h):
    """Clipped integration box of computeautoflux(); returns (box, flag)."""
    flag = 0
    xmin = _rint_f32(_F32(mx - dxlim))
    xmax = _rint_f32(_F32(mx + dxlim)) + 1
    ymin = _rint_f32(_F32(my - dylim))
    ymax = _rint_f32(_F32(my + dylim)) + 1
    if xmin < 0:
        xmin = 0
        flag = _OBJ_APERT_PB
    if xmax > w:
        xmax = w
        flag = _OBJ_APERT_PB
    if ymin < 0:
        ymin = 0
        flag = _OBJ_APERT_PB
    if ymax > h:
        ymax = h
        flag = _OBJ_APERT_PB
    return (xmin, xmax, ymin, ymax), flag


def _ellipse_extent(cx2, cy2, cxy, factor):
    """dxlim, dylim of computeautoflux() (float32 results)."""
    t = _F32(cxy * cxy)
    dxlim = _F32(float(cx2) - float(t) / (4.0 * float(cy2)))
    dxlim = _F32(factor / math.sqrt(float(dxlim))) if float(dxlim) > 0.0 else _F32(0.0)
    dylim = _F32(float(cy2) - float(t) / (4.0 * float(cx2)))
    dylim = _F32(factor / math.sqrt(float(dylim))) if float(dylim) > 0.0 else _F32(0.0)
    return dxlim, dylim


def _mirror_values(img, blank_fn, var_img, x, y, mx, my, w, h):
    """Mirror-pixel substitution of MASK_TYPE=CORRECT.

    ``x``, ``y`` are the integer positions of the masked pixels; returns the
    replacement pixel and variance (variance only if ``var_img`` is given),
    or zero where no valid mirror pixel exists.
    """
    x2 = np.trunc(float(_F32(mx + mx)) + 0.49999 - x.astype(np.float64)).astype(np.int64)
    y2 = np.trunc(float(_F32(my + my)) + 0.49999 - y.astype(np.float64)).astype(np.int64)
    ok = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
    pix = np.zeros(x.shape, dtype=np.float64)
    var = np.zeros(x.shape, dtype=np.float64)
    if np.any(ok):
        xi, yi = x2[ok], y2[ok]
        good = ~blank_fn(yi, xi)
        sel = np.flatnonzero(ok)[good]
        pix[sel] = img[yi[good], xi[good]]
        if var_img is not None:
            var[sel] = var_img[yi[good], xi[good]]
    return pix, var


def _sex_autoflux(img, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
                  corrflag, mx, my, a, b, cxx, cyy, cxy, dbkg, autoparam, autoaper, w, h):
    """Port of computeautoflux() for one object.

    ``own_blank(y0, y1, x0, x1)`` returns the boolean blanked-state window for
    this object (its own pixels already pasted back); ``blank_fn(yi, xi)`` is
    the same for arbitrary pixel positions.
    Returns (flux, fluxerr, kronfactor, flag_bits).
    """
    mx = _F32(mx)
    my = _F32(my)
    a, b = _F32(a), _F32(b)
    flag = 0
    ab = _F32(a * b)

    # ---- first step: Kron factor
    if _KRON_NSIG * math.sqrt(float(ab)) > autoaper[0] / 2.0:
        cx2, cy2, cxy_ = _F32(cxx), _F32(cyy), _F32(cxy)
        dxlim, dylim = _ellipse_extent(cx2, cy2, cxy_, _KRON_NSIG)
        klim2 = _F32(_KRON_NSIG * _KRON_NSIG)
    else:
        cx2 = cy2 = _F32(1.0)
        cxy_ = _F32(0.0)
        dxlim = dylim = _F32(autoaper[0] / 2.0)
        klim2 = _F32(float(dxlim) * float(dxlim))
    (xmin, xmax, ymin, ymax), fl = _sex_boxes(mx, my, dxlim, dylim, w, h)
    flag |= fl

    def _inside(xmin, xmax, ymin, ymax, cx2, cy2, cxy_, klim2):
        dx = np.arange(xmin, xmax, dtype=np.float64).astype(_F32) - mx
        dy = np.arange(ymin, ymax, dtype=np.float64).astype(_F32) - my
        dx = dx[None, :]
        dy = dy[:, None]
        r2 = ((cx2 * dx) * dx + (cy2 * dy) * dy) + (cxy_ * dx) * dy
        return r2, r2 <= klim2

    r1 = v1 = 0.0
    area = areab = 0
    if xmax > xmin and ymax > ymin:
        r2, ins = _inside(xmin, xmax, ymin, ymax, cx2, cy2, cxy_, klim2)
        blk = own_blank(ymin, ymax, xmin, xmax)
        good = ins & ~blk
        area = int(good.sum())
        areab = int((ins & blk).sum())
        if area:
            pv = img[ymin:ymax, xmin:xmax][good].astype(np.float64)
            r1 = float(np.dot(np.sqrt(r2[good].astype(np.float64)), pv))
            v1 = float(pv.sum())
    area += areab
    if not area:
        return 0.0, 0.0, 0.0, flag

    if r1 > 0.0 and v1 > 0.0:
        kron = _F32(autoparam[0] * r1 / v1)
        if float(kron) < autoparam[1]:
            kron = _F32(autoparam[1])
    else:
        kron = _F32(autoparam[1])
    if float(_F32(areab) / _F32(area)) > _CROWD_THRESHOLD:
        flag |= _OBJ_CROWDED

    # ---- second step: integrate within the ellipse
    if float(kron) * math.sqrt(float(ab)) > autoaper[1] / 2.0:
        cx2, cy2, cxy_ = _F32(cxx), _F32(cyy), _F32(cxy)
        dxlim, dylim = _ellipse_extent(cx2, cy2, cxy_, float(kron))
        klim2 = _F32(kron * kron)
        kron_out = kron
    else:
        cx2 = cy2 = _F32(1.0)
        cxy_ = _F32(0.0)
        dxlim = dylim = _F32(autoaper[1] / 2.0)
        klim2 = _F32(float(dxlim) * float(dxlim))
        kron_out = _F32(0.0)
    (xmin, xmax, ymin, ymax), fl = _sex_boxes(mx, my, dxlim, dylim, w, h)
    flag |= fl

    area = areab = 0
    tv = sigtv = 0.0
    if xmax > xmin and ymax > ymin:
        r2, ins = _inside(xmin, xmax, ymin, ymax, cx2, cy2, cxy_, klim2)
        blk = own_blank(ymin, ymax, xmin, xmax)
        area = int(ins.sum())
        msk = ins & blk
        areab = int(msk.sum())
        pix = img[ymin:ymax, xmin:xmax].astype(np.float64)
        if var_img is not None:
            var = var_img[ymin:ymax, xmin:xmax].astype(np.float64)
        else:
            var = np.full(pix.shape, backnoise2, dtype=np.float64)
        if areab:
            iy, ix = np.nonzero(msk)
            if corrflag:
                mpix, mvar = _mirror_values(img, blank_fn, var_img, ix + xmin, iy + ymin,
                                            mx, my, w, h)
            else:
                mpix = np.zeros(iy.shape, dtype=np.float64)
                mvar = np.zeros(iy.shape, dtype=np.float64)
            pix[iy, ix] = mpix
            if var_img is not None:
                var[iy, ix] = mvar
        pi = pix[ins]
        tv = float(pi.sum())
        sigtv = float(var[ins].sum())
        if gainflag and gain > 0.0:
            pos = pi > 0.0
            sigtv += float(np.sum(pi[pos] / gain * var[ins][pos] / backnoise2))
    if float(areab) > _CROWD_THRESHOLD * area:
        flag |= _OBJ_CROWDED
    tv -= float(_F32(area) * _F32(dbkg))
    if (not gainflag) and gain > 0.0 and tv > 0.0:
        sigtv += tv / gain
    if tv <= 0.0:
        kron_out = _F32(0.0)
    return tv, math.sqrt(sigtv), float(kron_out), flag


_OVERSAMP_TABLES = {}


def _oversamp_area_table(n):
    """float32 value of ``locarea`` after k additions of scale2 (k = 0..n*n)."""
    tab = _OVERSAMP_TABLES.get(n)
    if tab is None:
        scale = _F32(1.0 / n)
        scale2 = _F32(scale * scale)
        tab = np.zeros(n * n + 1, dtype=_F32)
        s = _F32(0.0)
        for k in range(1, tab.size):
            s = _F32(s + scale2)
            tab[k] = s
        _OVERSAMP_TABLES[n] = tab
    return tab


def _aper_area_table():
    """Oversampled-area table of computeaperflux() (5x5 sub-pixels)."""
    return _oversamp_area_table(_APER_OVERSAMP)


def _sex_aperflux(img, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
                  corrflag, mx, my, diameter, dbkg, w, h):
    """Port of computeaperflux() (circular aperture, 5x5 oversampled border)."""
    mx = _F32(mx)
    my = _F32(my)
    raper = _F32(diameter / 2.0)
    raper2 = _F32(raper * raper)
    rintlim = _F32(float(raper) - 0.75)
    rintlim2 = _F32(rintlim * rintlim) if float(rintlim) > 0.0 else _F32(0.0)
    rextlim2 = _F32((float(raper) + 0.75) * (float(raper) + 0.75))
    scale = _F32(1.0 / _APER_OVERSAMP)
    offset = _F32(0.5 * (float(scale) - 1.0))
    flag = 0
    xmin = int(float(_F32(mx - raper)) + 0.499999)
    xmax = int(float(_F32(mx + raper)) + 1.499999)
    ymin = int(float(_F32(my - raper)) + 0.499999)
    ymax = int(float(_F32(my + raper)) + 1.499999)
    if xmin < 0:
        xmin = 0
        flag |= _OBJ_APERT_PB
    if xmax > w:
        xmax = w
        flag |= _OBJ_APERT_PB
    if ymin < 0:
        ymin = 0
        flag |= _OBJ_APERT_PB
    if ymax > h:
        ymax = h
        flag |= _OBJ_APERT_PB
    if xmax <= xmin or ymax <= ymin:
        return 0.0, 0.0, flag
    dx = (np.arange(xmin, xmax, dtype=np.float64).astype(_F32) - mx)[None, :]
    dy = (np.arange(ymin, ymax, dtype=np.float64).astype(_F32) - my)[:, None]
    r2 = dx * dx + dy * dy
    sel = r2 < rextlim2
    locarea = np.zeros(r2.shape, dtype=_F32)
    locarea[sel] = _F32(1.0)
    sub = sel & (r2 > rintlim2)
    if np.any(sub):
        dxs = (dx + np.zeros_like(r2))[sub] + offset
        dys = (dy + np.zeros_like(r2))[sub] + offset
        cnt = np.zeros(dxs.shape, dtype=np.int64)
        dyv = dys
        for _ in range(_APER_OVERSAMP):
            dy2 = dyv * dyv
            dx1 = dxs
            for _ in range(_APER_OVERSAMP):
                cnt += ((dx1 * dx1 + dy2) < raper2)
                dx1 = dx1 + scale
            dyv = dyv + scale
        locarea[sub] = _aper_area_table()[cnt]
    area = float(locarea.astype(np.float64).sum())
    blk = own_blank(ymin, ymax, xmin, xmax)
    pix = img[ymin:ymax, xmin:xmax].astype(np.float64)
    if var_img is not None:
        var = var_img[ymin:ymax, xmin:xmax].astype(np.float64)
    else:
        var = np.full(pix.shape, backnoise2, dtype=np.float64)
    msk = sel & blk
    if np.any(msk):
        iy, ix = np.nonzero(msk)
        if corrflag:
            mpix, mvar = _mirror_values(img, blank_fn, var_img, ix + xmin, iy + ymin,
                                        mx, my, w, h)
        else:
            mpix = np.zeros(iy.shape, dtype=np.float64)
            mvar = np.zeros(iy.shape, dtype=np.float64)
        pix[iy, ix] = mpix
        if var_img is not None:
            var[iy, ix] = mvar
    la = locarea[sel].astype(np.float64)
    pi = pix[sel]
    vi = var[sel]
    tv = float(np.dot(la, pi))
    sigtv = float(np.dot(vi, la))
    if gainflag and gain > 0.0:
        pos = pi > 0.0
        sigtv += float(np.sum(pi[pos] / gain * vi[pos] / backnoise2))
    tv -= area * dbkg
    if (not gainflag) and gain > 0.0 and tv > 0.0:
        sigtv += tv / gain
    return tv, math.sqrt(sigtv), flag


# ---------------------------------------------------------------------------
# FWHM_IMAGE (examineiso) and windowed centroid (compute_winpos)
# ---------------------------------------------------------------------------
_GROWTH_MINHLRAD = 0.5
_WINPOS_NITERMAX = 16
_WINPOS_NSIG = 4
_WINPOS_OVERSAMP = 11
_WINPOS_STEPMIN = 0.0001
_WINPOS_FAC = 2.0


def _sex_fwhm(vals, xs, ys, mx, my, dbkg, peak, thresh, sat, a, b):
    """FWHM_IMAGE as SExtractor computes it in examineiso().

    A weighted least-squares fit of ln(pix) against the squared distance to the
    centroid on the pixels brighter than max(peak/5, threshold) (and below
    saturation), i.e. a Gaussian-core FWHM that does not depend on where the
    isophotal footprint is truncated.  ``vals`` are the background-subtracted
    pixel values of the footprint (before the local-background offset),
    ``peak`` the footprint maximum, ``thresh`` the analysis threshold minus
    ``dbkg``, ``sat`` the saturation level above the local background.
    """
    peak = _F32(_F32(peak) - _F32(dbkg))
    thresh0 = _F32(float(peak) / 5.0)
    if float(thresh0) < float(thresh):
        thresh0 = _F32(thresh)
    if not float(thresh0) > 0.0:
        return 0.0
    pix = np.asarray(vals, dtype=np.float64) - float(_F32(dbkg))
    ok = (pix > float(thresh0)) & (pix < sat)
    if not np.any(ok):
        return 0.0
    p = pix[ok]
    dx = np.asarray(xs, dtype=np.float64)[ok] - float(mx)
    dy = np.asarray(ys, dtype=np.float64)[ok] - float(my)
    inv = p * p
    lp = np.log(p)
    d2 = dx * dx + dy * dy
    s = float(inv.sum())
    sx = float((d2 * inv).sum())
    sxx = float((d2 * d2 * inv).sum())
    sy = float((lp * inv).sum())
    sxy = float((lp * d2 * inv).sum())
    d = s * sxx - sx * sx
    if not abs(d) > 0.0:
        return 0.0
    bb = -(s * sxy - sx * sy) / d
    ab = float(a) * float(b)
    bmax = 1.0 / (13.0 * ab) if ab > 0.0 else float("inf")
    if bb < bmax:
        bb = bmax
    if not (bb > 0.0 and math.isfinite(bb)):
        return 0.0
    fwhm = _F32(1.6651 / math.sqrt(bb))
    if float(fwhm) > 0.0:
        fwhm = _F32(fwhm - _F32(1.0 / float(_F32(4.0 * float(fwhm)))))
    return float(fwhm)


def _sex_winpos(img, blank_fn, own_blank, corrflag, mx, my, hl_radius, cxx, cyy, cxy, w, h):
    """Port of compute_winpos(): iterated Gaussian-windowed centroid.

    Neighbouring sources are handled like in the aperture photometry (blanked
    pixels are replaced by their mirror image, MASK_TYPE=CORRECT, or by zero),
    which SEP's winpos() cannot do.  ``mx``, ``my`` are the 0-based isophotal
    centroid.  Returns (x, y, win_flag, aperture_flag): 0-based window
    position (the isophotal one when the measurement is flagged), SExtractor's
    FLAGS_WIN bits and the OBJ_APERT_PB bit raised when the window crosses the
    image border.
    """
    nov = _WINPOS_OVERSAMP
    sig = _F32(float(hl_radius) * 2.0 / 2.35)
    if not float(sig) > 0.0:
        return float(mx), float(my), 4, 0
    invtwosig2 = _F32(1.0 / (2.0 * float(sig) * float(sig)))
    raper = _F32(_WINPOS_NSIG * float(sig))
    raper2 = _F32(raper * raper)
    rintlim = _F32(float(raper) - 0.75)
    rintlim2 = _F32(rintlim * rintlim) if float(rintlim) > 0.0 else _F32(0.0)
    rextlim2 = _F32((float(raper) + 0.75) * (float(raper) + 0.75))
    scale = _F32(1.0 / nov)
    offset = _F32(0.5 * (float(scale) - 1.0))
    areatab = _oversamp_area_table(nov)
    mxw, myw = float(mx), float(my)
    apflag = 0
    tv = dxpos = dypos = mx2 = my2 = mxy = 0.0
    for _ in range(_WINPOS_NITERMAX):
        xmin = int(mxw - float(raper) + 0.499999)
        xmax = int(mxw + float(raper) + 1.499999)
        ymin = int(myw - float(raper) + 0.499999)
        ymax = int(myw + float(raper) + 1.499999)
        mx2ph = mxw * 2.0 + 0.49999
        my2ph = myw * 2.0 + 0.49999
        if xmin < 0:
            xmin = 0
            apflag = _OBJ_APERT_PB
        if xmax > w:
            xmax = w
            apflag = _OBJ_APERT_PB
        if ymin < 0:
            ymin = 0
            apflag = _OBJ_APERT_PB
        if ymax > h:
            ymax = h
            apflag = _OBJ_APERT_PB
        tv = dxpos = dypos = mx2 = my2 = mxy = 0.0
        if xmax > xmin and ymax > ymin:
            dxv = (np.arange(xmin, xmax, dtype=np.float64) - mxw).astype(_F32)[None, :]
            dyv = (np.arange(ymin, ymax, dtype=np.float64) - myw).astype(_F32)[:, None]
            r2 = dxv * dxv + dyv * dyv
            sel = r2 < rextlim2
            locarea = np.zeros(r2.shape, dtype=_F32)
            locarea[sel] = _F32(1.0)
            sub = sel & (r2 > rintlim2)
            if np.any(sub):
                zero = np.zeros(r2.shape, dtype=_F32)
                dxs = (dxv + zero)[sub] + offset
                dyy = (dyv + zero)[sub] + offset
                cnt = np.zeros(dxs.shape, dtype=np.int64)
                for _sy in range(nov):
                    dy2 = dyy * dyy
                    dx1 = dxs
                    for _sx in range(nov):
                        cnt += ((dx1 * dx1 + dy2) < raper2)
                        dx1 = dx1 + scale
                    dyy = dyy + scale
                locarea[sub] = areatab[cnt]
            locarea[sel] = locarea[sel] * np.exp(-r2[sel] * invtwosig2)
            pix = img[ymin:ymax, xmin:xmax].astype(np.float64)
            msk = sel & own_blank(ymin, ymax, xmin, xmax)
            if np.any(msk):
                iy, ix = np.nonzero(msk)
                val = np.zeros(ix.shape, dtype=np.float64)
                if corrflag:
                    x2 = np.trunc(mx2ph - (ix + xmin)).astype(np.int64)
                    y2 = np.trunc(my2ph - (iy + ymin)).astype(np.int64)
                    okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
                    if np.any(okm):
                        good = ~blank_fn(y2[okm], x2[okm])
                        idx = np.flatnonzero(okm)[good]
                        val[idx] = img[y2[okm][good], x2[okm][good]]
                pix[iy, ix] = val
            lp = locarea[sel].astype(np.float64) * pix[sel]
            ddx = np.broadcast_to(dxv, r2.shape)[sel].astype(np.float64)
            ddy = np.broadcast_to(dyv, r2.shape)[sel].astype(np.float64)
            tv = float(lp.sum())
            dxpos = float((lp * ddx).sum())
            dypos = float((lp * ddy).sum())
            mx2 = float((lp * ddx * ddx).sum())
            my2 = float((lp * ddy * ddy).sum())
            mxy = float((lp * ddx * ddy).sum())
        if tv > 0.0:
            dxpos /= tv
            dypos /= tv
            mxw += dxpos * _WINPOS_FAC
            myw += dypos * _WINPOS_FAC
        else:
            break
        if dxpos * dxpos + dypos * dypos < _WINPOS_STEPMIN * _WINPOS_STEPMIN:
            break
    with np.errstate(all="ignore"):
        tvv = np.float64(tv)
        mx2 = float(np.float64(mx2) / tvv - dxpos * dxpos)
        my2 = float(np.float64(my2) / tvv - dypos * dypos)
        mxy = float(np.float64(mxy) / tvv - dxpos * dypos)
    temp2 = mx2 * my2 - mxy * mxy
    dx = float(_F32(mxw - float(mx)))
    dy = float(_F32(myw - float(my)))
    flag = 0
    if (dx * dx > 1.0 and dy * dy > 1.0
            and (float(cxx) * dx * dx + float(cyy) * dy * dy + float(cxy) * dx * dy) > 1.0):
        flag |= 8
    if tv <= 0.0:
        flag |= 4
    if mx2 < 0.0 or my2 < 0.0:
        flag |= 2
    if temp2 < 0.0:
        flag |= 1
    if flag:
        return float(mx), float(my), flag, apflag
    return mxw, myw, flag, apflag


_PETRO_NSIG = 6.0          # PETRO_NSIG = 3 * MARGIN_SCALE (photom.h)


def _sex_petroflux(img, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
                   corrflag, mx, my, a, b, cxx, cyy, cxy, dbkg, petroparam, autoaper, w, h):
    """Port of computepetroflux() for one object.

    Returns (flux, fluxerr, petrofactor, flag_bits).
    """
    mx = _F32(mx)
    my = _F32(my)
    a, b = _F32(a), _F32(b)
    flag = 0
    ab = _F32(a * b)

    # ---- first step: Petrosian factor (growth of the ellipse until the mean
    # surface brightness in the outer annulus falls below 0.2 x the inner one)
    if _PETRO_NSIG * math.sqrt(float(ab)) > autoaper[0] / 2.0:
        cx2, cy2, cxy_ = _F32(cxx), _F32(cyy), _F32(cxy)
        dxlim, dylim = _ellipse_extent(cx2, cy2, cxy_, _PETRO_NSIG)
        klim2 = _F32(_PETRO_NSIG * _PETRO_NSIG)
    else:
        cx2 = cy2 = _F32(1.0)
        cxy_ = _F32(0.0)
        dxlim = dylim = _F32(autoaper[0] / 2.0)
        klim2 = _F32(float(dxlim) * float(dxlim))
    (xmin, xmax, ymin, ymax), fl = _sex_boxes(mx, my, dxlim, dylim, w, h)
    flag |= fl

    r2 = blk = pix = None
    if xmax > xmin and ymax > ymin:
        dx = (np.arange(xmin, xmax, dtype=np.float64).astype(_F32) - mx)[None, :]
        dy = (np.arange(ymin, ymax, dtype=np.float64).astype(_F32) - my)[:, None]
        r2 = ((cx2 * dx) * dx + (cy2 * dy) * dy) + (cxy_ * dx) * dy
        blk = own_blank(ymin, ymax, xmin, xmax)
        pix = img[ymin:ymax, xmin:xmax].astype(np.float64)

    klim = _F32(math.sqrt(float(klim2)))
    kstep = _F32(float(klim) / 20.0)
    area = areab = areanum = areaden = 0
    munum = muden = 0.0
    kmea = _F32(0.0)
    kmin = kstep
    while True:
        kmax = _F32(float(kmin) * 1.2)
        if not (kmax < klim):
            break
        kmea = _F32(_F32(kmin + kmax) / 2.0)
        kmea2 = _F32(kmea * kmea)
        kmin2 = _F32(kmin * kmin)
        kmax2 = _F32(kmax * kmax)
        area = areab = areanum = areaden = 0
        munum = muden = 0.0
        if r2 is not None:
            inside = r2 <= kmax2
            good = inside & ~blk
            area = int(good.sum())
            areab = int((inside & blk).sum())
            num = good & (r2 >= kmin2)
            den = good & (r2 < kmea2)
            areanum = int(num.sum())
            areaden = int(den.sum())
            munum = float(pix[num].sum())
            muden = float(pix[den].sum())
        if areanum and areaden:
            munum /= float(areanum)
            muden /= float(areaden)
            if munum < muden * 0.2:
                break
        kmin = _F32(kmin + kstep)

    area += areab
    if not area:
        return 0.0, 0.0, 0.0, flag

    if areanum and areaden and munum and muden:
        petrofactor = _F32(petroparam[0] * float(kmea))
        if float(petrofactor) < petroparam[1]:
            petrofactor = _F32(petroparam[1])
    else:
        petrofactor = _F32(petroparam[1])
    if float(_F32(areab) / _F32(area)) > _CROWD_THRESHOLD:
        flag |= _OBJ_CROWDED

    # ---- second step: integrate within the ellipse (as the Kron second step)
    if float(petrofactor) * math.sqrt(float(ab)) > autoaper[1] / 2.0:
        cx2, cy2, cxy_ = _F32(cxx), _F32(cyy), _F32(cxy)
        dxlim, dylim = _ellipse_extent(cx2, cy2, cxy_, float(petrofactor))
        klim2 = _F32(petrofactor * petrofactor)
        pf_out = petrofactor
    else:
        cx2 = cy2 = _F32(1.0)
        cxy_ = _F32(0.0)
        dxlim = dylim = _F32(autoaper[1] / 2.0)
        klim2 = _F32(float(dxlim) * float(dxlim))
        pf_out = _F32(0.0)
    (xmin, xmax, ymin, ymax), fl = _sex_boxes(mx, my, dxlim, dylim, w, h)
    flag |= fl

    area = areab = 0
    tv = sigtv = 0.0
    if xmax > xmin and ymax > ymin:
        dx = (np.arange(xmin, xmax, dtype=np.float64).astype(_F32) - mx)[None, :]
        dy = (np.arange(ymin, ymax, dtype=np.float64).astype(_F32) - my)[:, None]
        r2 = ((cx2 * dx) * dx + (cy2 * dy) * dy) + (cxy_ * dx) * dy
        ins = r2 <= klim2
        blk = own_blank(ymin, ymax, xmin, xmax)
        area = int(ins.sum())
        msk = ins & blk
        areab = int(msk.sum())
        pixv = img[ymin:ymax, xmin:xmax].astype(np.float64)
        if var_img is not None:
            var = var_img[ymin:ymax, xmin:xmax].astype(np.float64)
        else:
            var = np.full(pixv.shape, backnoise2, dtype=np.float64)
        if areab:
            iy, ix = np.nonzero(msk)
            if corrflag:
                mpix, mvar = _mirror_values(img, blank_fn, var_img, ix + xmin, iy + ymin,
                                            mx, my, w, h)
            else:
                mpix = np.zeros(iy.shape, dtype=np.float64)
                mvar = np.zeros(iy.shape, dtype=np.float64)
            pixv[iy, ix] = mpix
            if var_img is not None:
                var[iy, ix] = mvar
        pi = pixv[ins]
        tv = float(pi.sum())
        sigtv = float(var[ins].sum())
        if gainflag and gain > 0.0:
            pos = pi > 0.0
            sigtv += float(np.sum(pi[pos] / gain * var[ins][pos] / backnoise2))
    if float(areab) > _CROWD_THRESHOLD * area:
        flag |= _OBJ_CROWDED
    tv -= float(_F32(area) * _F32(dbkg))
    if (not gainflag) and gain > 0.0 and tv > 0.0:
        sigtv += tv / gain
    if tv <= 0.0:
        pf_out = _F32(0.0)
    return tv, math.sqrt(sigtv), float(pf_out), flag


def _sex_detection_context(data_sub, extract_kwargs, segmap, objects, max_area, clean):
    """Recover what SExtractor's scan loop knows and SEP does not return.

    * ``det``   - every pixel above the detection threshold (SExtractor blanks
                  all of them, also those of rejected / too small detections);
    * ``parent_ymax`` - last row of the connected detection ("parent") each
                  object comes from; localback() runs when that parent is
                  completed;
    * ``eaten`` - pixels of detections swallowed by CLEAN; SExtractor pastes
                  them back into the image, so they are *not* blanked.

    The three SEP runs share the thresholding code, so they see the same
    pixels as the main extraction.
    """
    kw = dict(extract_kwargs)
    kw["segmentation_map"] = True
    pkw = dict(kw, minarea=1, deblend_cont=1.0, clean=False)
    pobj, pseg = sep.extract(data_sub, **pkw)
    pseg = np.asarray(pseg)
    det = pseg > 0
    nobj = len(objects)
    parent_ymax = np.asarray(objects["ymax"], dtype=np.int64).copy()
    if len(pobj):
        pymax = np.asarray(pobj["ymax"], dtype=np.int64)
        yp = np.clip(np.asarray(objects["ypeak"], dtype=np.int64), 0, data_sub.shape[0] - 1)
        xp = np.clip(np.asarray(objects["xpeak"], dtype=np.int64), 0, data_sub.shape[1] - 1)
        lab = pseg[yp, xp]
        ok = lab > 0
        parent_ymax[ok] = pymax[lab[ok] - 1]
    eaten = np.zeros(data_sub.shape, dtype=bool)
    if clean and nobj:
        nobj_nc, seg_nc = sep.extract(data_sub, **dict(kw, clean=False))
        seg_nc = np.asarray(seg_nc)
        eaten = (seg_nc > 0) & (np.asarray(segmap) == 0)
        if max_area > 0 and len(nobj_nc):
            big = np.flatnonzero(np.asarray(nobj_nc["npix"]) > max_area) + 1
            if big.size:
                eaten &= ~np.isin(seg_nc, big)
    return det, parent_ymax, eaten


def _sex_measure(data_sub, bad, segmap, objects, det, parent_ymax, eaten, background,
                 var_img, backnoise2, threshfac, thresh_const, gain, gainflag, convh,
                 pbs, local_bkg, pearson, blank_flag, corrflag, autoparam, autoaper,
                 apertures, satur_level, det_thr, petroparam=None):
    """Photometry of every object the way SExtractor does it.

    ``det_thr`` is the per-pixel detection threshold (array) or its constant
    value; its minimum over the footprint is the catalogue THRESHOLD.
    Returns a dict of per-object arrays (see the end of the function).
    """
    h, w = data_sub.shape
    nobj = len(objects)
    naper = len(apertures)
    if blank_flag:
        blank_phot = bad | (det & ~eaten)
    else:
        blank_phot = bad
        det = np.zeros_like(det)
    segmap = np.asarray(segmap)
    out = {k: np.zeros(nobj, dtype=np.float64) for k in (
        "flux_iso", "fluxerr_iso", "flux_max", "thresh", "dbkg", "sigbkg", "bkg",
        "flux_auto", "fluxerr_auto", "kron", "dthresh", "fwhm",
        "flux_petro", "fluxerr_petro", "petro")}
    out["isoarea"] = np.zeros(nobj, dtype=np.int64)
    out["isoareaf"] = np.zeros(nobj, dtype=np.int64)
    out["flags"] = np.zeros(nobj, dtype=np.int32)
    out["flux_aper"] = np.zeros((nobj, naper), dtype=np.float64)
    out["fluxerr_aper"] = np.zeros((nobj, naper), dtype=np.float64)
    out["saturated"] = np.zeros(nobj, dtype=bool)

    xmin_a = np.asarray(objects["xmin"], dtype=np.int64)
    xmax_a = np.asarray(objects["xmax"], dtype=np.int64)
    ymin_a = np.asarray(objects["ymin"], dtype=np.int64)
    ymax_a = np.asarray(objects["ymax"], dtype=np.int64)
    ox = np.asarray(objects["x"], dtype=np.float64)
    oy = np.asarray(objects["y"], dtype=np.float64)
    oa = np.asarray(objects["a"], dtype=np.float64)
    ob = np.asarray(objects["b"], dtype=np.float64)
    ocxx = np.asarray(objects["cxx"], dtype=np.float64)
    ocyy = np.asarray(objects["cyy"], dtype=np.float64)
    ocxy = np.asarray(objects["cxy"], dtype=np.float64)
    lag = max(int(convh) // 2, 0)
    gain = float(gain)

    for i in range(nobj):
        oid = i + 1
        xmin, xmax = int(xmin_a[i]), int(xmax_a[i])
        ymin, ymax = int(ymin_a[i]), int(ymax_a[i])

        # ---- local background, evaluated when the parent detection is complete
        dbkg = 0.0
        sigbkg = float(np.sqrt(backnoise2))
        if local_bkg:
            dbkg, sg = _sex_localback(data_sub, bad, det, xmin, xmax, ymin, ymax,
                                      int(parent_ymax[i]) - lag, pbs, pearson)
            if sg is not None:
                sigbkg = sg

        # ---- isophotal quantities (examineiso)
        sl = (slice(ymin, ymax + 1), slice(xmin, xmax + 1))
        m = segmap[sl] == oid
        vals = data_sub[sl][m]
        fdnpix = int(vals.size)
        if var_img is not None:
            vv = var_img[sl][m]
            thr = (threshfac * np.sqrt(vv.astype(np.float64))).astype(_F32)
            var64 = vv.astype(np.float64)
            minthresh = float(thr.min())
        else:
            thr = _F32(thresh_const)
            var64 = np.full(vals.shape, backnoise2, dtype=np.float64)
            minthresh = float(thr)
        v64 = vals.astype(np.float64)
        area = int(np.count_nonzero(vals > thr))
        tv = float(v64.sum())
        sigtv = float(var64.sum())
        if gainflag and gain > 0.0:
            pos = v64 > 0.0
            sigtv += float(np.sum(v64[pos] / gain * var64[pos] / backnoise2))
        peak = float(vals.max())
        tv -= fdnpix * dbkg
        if (not gainflag) and gain > 0.0 and tv > 0.0:
            sigtv += tv / gain
        out["flux_iso"][i] = tv
        out["fluxerr_iso"][i] = math.sqrt(sigtv)
        out["isoarea"][i] = area
        out["isoareaf"][i] = fdnpix
        out["flux_max"][i] = float(_F32(peak - dbkg))
        out["thresh"][i] = float(_F32(minthresh - dbkg))
        # catalogue THRESHOLD is the *detection* threshold (min over the
        # footprint of relthresh*sqrt(convolved variance)), not offset by dbkg
        if isinstance(det_thr, np.ndarray):
            out["dthresh"][i] = float(det_thr[sl][m].min())
        else:
            out["dthresh"][i] = float(det_thr)
        out["dbkg"][i] = dbkg
        out["sigbkg"][i] = sigbkg
        ixb = min(max(int(ox[i] + 0.5), 0), w - 1)
        iyb = min(max(int(oy[i] + 0.5), 0), h - 1)
        mesh_bkg = float(background[iyb, ixb])
        out["bkg"][i] = float(_F32(mesh_bkg + dbkg))
        flag = 0
        if satur_level is not None and float(_F32(_F32(peak) + _F32(mesh_bkg))) >= satur_level:
            out["saturated"][i] = True
            flag |= _OBJ_SATUR

        # ---- FWHM_IMAGE (log-profile fit of examineiso)
        iy_, ix_ = np.nonzero(m)
        sat_above = (float(satur_level) - out["bkg"][i]) if satur_level is not None else float("inf")
        out["fwhm"][i] = _sex_fwhm(vals, ix_ + xmin, iy_ + ymin, ox[i], oy[i], dbkg, peak,
                                   out["thresh"][i], sat_above, oa[i], ob[i])

        # ---- blanked-pixel state seen by this object's photometry
        def own_blank(y0, y1, x0, x1, oid=oid):
            return blank_phot[y0:y1, x0:x1] & (segmap[y0:y1, x0:x1] != oid)

        def blank_fn(yi, xi, oid=oid):
            return blank_phot[yi, xi] & (segmap[yi, xi] != oid)

        # ---- fixed apertures (computeaperflux)
        for j, diam in enumerate(apertures):
            f, fe, fl = _sex_aperflux(
                data_sub, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
                corrflag, ox[i], oy[i], diam, dbkg, w, h)
            out["flux_aper"][i, j] = f
            out["fluxerr_aper"][i, j] = fe
            flag |= fl

        # ---- Kron photometry (computeautoflux)
        f, fe, kron, fl = _sex_autoflux(
            data_sub, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
            corrflag, ox[i], oy[i], oa[i], ob[i], ocxx[i], ocyy[i], ocxy[i], dbkg,
            autoparam, autoaper, w, h)
        out["flux_auto"][i] = f
        out["fluxerr_auto"][i] = fe
        out["kron"][i] = kron
        flag |= fl

        # ---- Petrosian photometry (computepetroflux); like SExtractor it is
        # only run when requested, and then it also contributes to FLAGS
        if petroparam is not None:
            f, fe, pf, fl = _sex_petroflux(
                data_sub, blank_fn, own_blank, var_img, backnoise2, gain, gainflag,
                corrflag, ox[i], oy[i], oa[i], ob[i], ocxx[i], ocyy[i], ocxy[i], dbkg,
                petroparam, autoaper, w, h)
            out["flux_petro"][i] = f
            out["fluxerr_petro"][i] = fe
            out["petro"][i] = pf
            flag |= fl
        out["flags"][i] = flag
    return out


def _sex_winpos_all(data_sub, bad, segmap, det, eaten, blank_flag, corrflag, x, y,
                    hl_radius, cxx, cyy, cxy):
    """Windowed centroids (XWIN/YWIN, FLAGS_WIN) of every object.

    Uses the same blanked-neighbour state as the photometry.  Returns
    (xwin, ywin, win_flags, aperture_flags), 0-based positions.
    """
    h, w = data_sub.shape
    nobj = len(x)
    blank_phot = (bad | (det & ~eaten)) if blank_flag else bad
    segmap = np.asarray(segmap)
    xw = np.zeros(nobj, dtype=np.float64)
    yw = np.zeros(nobj, dtype=np.float64)
    wf = np.zeros(nobj, dtype=np.int32)
    af = np.zeros(nobj, dtype=np.int32)
    for i in range(nobj):
        oid = i + 1

        def own_blank(y0, y1, x0, x1, oid=oid):
            return blank_phot[y0:y1, x0:x1] & (segmap[y0:y1, x0:x1] != oid)

        def blank_fn(yi, xi, oid=oid):
            return blank_phot[yi, xi] & (segmap[yi, xi] != oid)

        xw[i], yw[i], wf[i], af[i] = _sex_winpos(
            data_sub, blank_fn, own_blank, corrflag, x[i], y[i], hl_radius[i],
            cxx[i], cyy[i], cxy[i], w, h)
    return xw, yw, wf, af


def _correlate_same(data, kernel):
    """Zero-padded correlation, identical to SEP's convolve() (float32)."""
    ny, nx = data.shape
    kh, kw = kernel.shape
    out = np.zeros((ny, nx), dtype=np.float32)
    for i in range(kh * kw):
        cy, cx = divmod(i, kw)
        dy = cy - kh // 2
        dx = cx - kw // 2
        y0, y1 = max(0, -dy), min(ny, ny - dy)
        x0, x1 = max(0, -dx), min(nx, nx - dx)
        if y1 > y0 and x1 > x0:
            out[y0:y1, x0:x1] += np.float32(kernel[cy, cx]) * data[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out



def _make_aperture_check(data_shape, objects, kron, min_diameter):
    """Rasterize the Kron apertures (labelled by object number) for the APERTURES check image."""
    out = np.zeros(data_shape, dtype=np.float32)
    ny, nx = data_shape
    for i, obj in enumerate(objects):
        a = max(float(obj["a"]), 0.0)
        b = max(float(obj["b"]), 0.0)
        theta = float(obj["theta"])
        if kron[i] > 0.0:
            aa = a * float(kron[i])
            bb = b * float(kron[i])
        else:
            aa = bb = max(float(min_diameter), 0.0) / 2.0
        x, y = float(obj["x"]), float(obj["y"])
        pad = 1
        xmin = max(0, int(np.floor(x - aa - bb)) - pad)
        xmax = min(nx, int(np.ceil(x + aa + bb)) + pad + 1)
        ymin = max(0, int(np.floor(y - aa - bb)) - pad)
        ymax = min(ny, int(np.ceil(y + aa + bb)) + pad + 1)
        if xmin >= xmax or ymin >= ymax:
            continue
        yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
        dx = xx - x
        dy = yy - y
        ct, st = np.cos(theta), np.sin(theta)
        u = dx * ct + dy * st
        v = -dx * st + dy * ct
        inside = (u / max(aa, 1e-12)) ** 2 + (v / max(bb, 1e-12)) ** 2 <= 1.0
        sub = out[ymin:ymax, xmin:xmax]
        sub[inside] = float(i + 1)
    return out


def _normalise_catalog_column_name(name: str):
    """Return (base column, optional one-based vector element)."""
    text = str(name).strip().upper()
    match = re.fullmatch(r"([A-Z0-9_]+)\((\d+)\)", text)
    if match:
        return match.group(1), int(match.group(2)) - 1
    return text, None


def _make_catalog_column(name, values, element):
    arr = np.asarray(values)
    if element is not None:
        if arr.ndim == 1 and element == 0:
            return arr
        if arr.ndim != 2:
            raise ValueError(f"{name} is not a vector-valued catalogue column.")
        if element < 0 or element >= arr.shape[1]:
            raise ValueError(f"Requested {name}({element + 1}) but only {arr.shape[1]} values exist.")
        arr = arr[:, element]
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------


def sim_SExtractor(
    imagename_input,
    *,
    # Catalog
    CATALOG_NAME=None,
    CATALOG_TYPE="FITS_1.0",
    CATALOG_COLUMNS=None,
    # Extraction
    DETECT_TYPE="CCD",
    DETECT_MINAREA=5,
    DETECT_MAXAREA=0,
    THRESH_TYPE="RELATIVE",
    DETECT_THRESH=1.25,
    ANALYSIS_THRESH=1.25,
    FILTER="Y",
    FILTER_NAME="gauss_2.5_5x5.conv",
    FILTER_KERNEL=None,
    FILTER_FWHM=None,
    FILTER_SIZE=None,
    FILTER_NORM=True,
    FILTER_THRESH=None,
    SEP_FILTER_TYPE="conv",
    DEBLEND_NTHRESH=32,
    DEBLEND_MINCONT=0.005,
    CLEAN="Y",
    CLEAN_PARAM=1.0,
    MASK_TYPE="CORRECT",
    # Weighting and flags
    WEIGHT_TYPE="NONE",
    WEIGHT_IMAGE=None,
    WEIGHT_THRESH=None,
    WEIGHT_GAIN="N",
    FLAG_IMAGE=None,
    FLAG_TYPE="OR",
    # Photometry
    PHOT_APERTURES=(8, 12, 20, 40),
    PHOT_AUTOPARAMS=(2.5, 3.5),
    PHOT_AUTOAPERS=(0.0, 0.0),
    PHOT_FLUXFRAC=(0.5,),
    PHOT_PETROPARAMS=(2.0, 3.5),
    # Detector and photometric calibration
    SATUR_LEVEL=43939.3,
    SATUR_KEY="SATURATE",
    MAG_ZEROPOINT=8.9,
    GAIN=1.1e8,
    GAIN_KEY=None,
    PIXEL_SCALE=0.6,
    SEEING_FWHM=1.66,
    # Background
    BACK_TYPE="AUTO",
    BACK_VALUE=0.0,
    BACK_SIZE=32,
    BACK_FILTERSIZE=3,
    BACK_FILTTHRESH=0.0,
    BACKPHOTO_TYPE="LOCAL",
    BACKPHOTO_THICK=24,
    BACKPHOTO_SIZE=None,
    BACK_PEARSON=2.5,
    # Diagnostic images
    CHECKIMAGE_TYPE="NONE",
    CHECKIMAGE_NAME=None,
):
    """Run SEP with a SExtractor-like parameter interface.

    Parameters are passed directly as keyword arguments, generally retaining
    SExtractor's original names.  ``imagename_input``, ``WEIGHT_IMAGE`` and
    ``FLAG_IMAGE`` can be FITS paths or in-memory 2D NumPy arrays.  No external
    SExtractor configuration, ``.param``, ``.conv`` or ``.nnw`` files are read.

    ``CATALOG_COLUMNS`` is a sequence of SExtractor-style catalogue names.
    Vector columns (for example ``FLUX_APER``) are returned as vector columns;
    a particular component can be selected as ``FLUX_APER(2)`` (one-based,
    as in SExtractor parameter files).

    Detection defaults reproduce the configuration supplied in this project:
    threshold 1.25 sigma, Gaussian 2.5-pixel-FWHM 5x5 filter, 32 deblend
    thresholds, 0.005 minimum contrast, AUTO background with 32x32 meshes,
    and LOCAL photometric background.

    Fidelity to SExtractor 2.28
    ---------------------------
    Detection, deblending and cleaning come from SEP.  What SExtractor does
    afterwards is reproduced by numpy ports of its own code, validated on
    synthetic images against a SExtractor 2.28 binary:

    * LOCAL photometric background (``BACKPHOTO_TYPE='LOCAL'``,
      ``BACKPHOTO_THICK``, ``BACK_PEARSON``): every above-threshold pixel is
      blanked as in SExtractor's scan loop and the clipped-histogram estimate
      (backstat()/backguess()) of the rectangular annulus is used, not a
      mean.  ``BACKPHOTO_TYPE='GLOBAL'`` uses the mesh background only.
    * Isophotal quantities (FLUX_ISO, ISOAREA, ISOAREAF, FLUX_MAX, THRESHOLD,
      MU_THRESHOLD, FLUX_ISOCOR), FWHM_IMAGE (log-profile fit), FLUX_AUTO
      (two-step Kron, ``PHOT_AUTOAPERS`` honoured), FLUX_PETRO/PETRO_RADIUS
      (SExtractor's Petrosian growth), FLUX_APER (5x5
      sub-sampling of the border pixels), XWIN/YWIN (iterated Gaussian
      window) and FLAGS with SExtractor's bit values (1 crowded, 2 merged,
      4 saturated, 8 truncated, 16 aperture truncated).
    * ``MASK_TYPE``: 'CORRECT' replaces pixels of neighbouring detections by
      their mirror pixel (or zero), 'BLANK' by zero, 'NONE' leaves them.
    * ``THRESHOLD`` is the detection threshold of the object (minimum over its
      footprint of ``DETECT_THRESH`` times the local convolved noise), as in
      SExtractor; ``ANALYSIS_THRESH`` only sets ISOAREA, MU_THRESHOLD and the
      FWHM_IMAGE threshold, exactly as in SExtractor.
    * ``WEIGHT_TYPE='NONE'`` uses one global sigma (as SExtractor); with
      ``BACKGROUND`` the local RMS map is the weight.

    Remaining differences are listed in ``SIM_SEXTRACTOR_NOTES``: the main one
    is that SExtractor's CLEAN merges the pixels of the objects it swallows
    into the surviving one, which SEP does not (FLUX_ISO, ISOAREAF,
    FLUX_ISOCOR of those objects).  FLUX_AUTO and FLUX_APER are not affected.

    Other notes
    -----------
    * ``MAP_VAR`` and ``MAP_WEIGHT`` are rescaled as SExtractor does with
      ``RESCALE_WEIGHTS=Y`` (its default): the relative variances are
      multiplied by the squared median of sigma_image/sqrt(variance-map
      background) over the background meshes.  ``MAP_RMS`` is used as is.
    * ``INTERP_TYPE`` is intentionally not emulated: zero-weight pixels are
      masked, not interpolated.
    * ``CLASS_STAR``, PSF/model/SOM fitting, association, and some specialised
      SExtractor catalogue columns are not available from SEP alone.  If a
      requested column is unsupported, a ValueError lists the missing names.

    Returns
    -------
    astropy.table.Table
        The requested catalogue columns.  If ``CATALOG_NAME`` is supplied,
        the table is also written to disk.
    """

    # Parse the requested columns up front so optional measurements are only
    # computed when needed.
    if CATALOG_COLUMNS is None:
        requested_columns = list(DEFAULT_CATALOG_COLUMNS)
    elif isinstance(CATALOG_COLUMNS, str):
        # Accept comma-separated lists or pasted default.param content.
        clean_lines = [line.split("#", 1)[0] for line in CATALOG_COLUMNS.splitlines()]
        clean_text = "\n".join(clean_lines)
        requested_columns = [
            s.strip() for s in re.split(r"[,\s]+", clean_text) if s.strip()
        ]
    else:
        requested_columns = [str(c).strip() for c in CATALOG_COLUMNS]
    requested_bases = {_normalise_catalog_column_name(c)[0] for c in requested_columns}
    compute_petro = bool(requested_bases & {
        "FLUX_PETRO", "FLUXERR_PETRO", "MAG_PETRO", "MAGERR_PETRO", "PETRO_RADIUS"
    })
    compute_fixed_apertures = bool(requested_bases & {
        "FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER"
    }) or ("FLAGS" in requested_bases)

    # Validate parameter combinations early.
    if str(DETECT_TYPE).upper() != "CCD":
        raise NotImplementedError("Only DETECT_TYPE='CCD' is supported by this SEP wrapper.")
    if str(THRESH_TYPE).upper() not in {"RELATIVE", "ABSOLUTE"}:
        raise ValueError("THRESH_TYPE must be RELATIVE or ABSOLUTE.")
    if str(SEP_FILTER_TYPE).lower() not in {"matched", "conv"}:
        raise ValueError("SEP_FILTER_TYPE must be 'matched' or 'conv'.")
    if FILTER_THRESH not in (None, ""):
        warnings.warn("FILTER_THRESH is used by SExtractor artificial-retina filtering; it has no SEP equivalent and is ignored.")

    # Read science image and prepare a native-endian float32 array.
    data0, header = _read_image_or_array(imagename_input, "imagename_input")
    data = _native_float32(data0)
    ny, nx = data.shape

    external_mask = ~np.isfinite(data)
    data[external_mask] = 0.0

    # Gain may be read from the image header if requested.
    gain = float(GAIN) if GAIN is not None else 0.0
    if GAIN_KEY and header is not None and GAIN_KEY in header:
        gain = float(header[GAIN_KEY])
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("GAIN must be a non-negative finite number.")
    sep_gain = gain if gain > 0 else None

    # Optional weight map.  In MAP_WEIGHT, zero is a bad-pixel mask and
    # positive values are relative inverse variances.
    weight_type = str(WEIGHT_TYPE).upper()
    weight_data = None
    weight_bad_mask = np.zeros(data.shape, dtype=bool)
    if weight_type in {"MAP_RMS", "MAP_VAR", "MAP_WEIGHT"}:
        if WEIGHT_IMAGE is None:
            raise ValueError(f"WEIGHT_IMAGE is required for WEIGHT_TYPE={weight_type}.")
        weight_data, _ = _read_image_or_array(WEIGHT_IMAGE, "WEIGHT_IMAGE")
        weight_data = _native_float32(weight_data)
        if weight_data.shape != data.shape:
            raise ValueError("WEIGHT_IMAGE dimensions do not match science image.")
        bad_weight = (~np.isfinite(weight_data)) | (weight_data <= 0) | (weight_data >= 1.0e30)
        weight_bad_mask |= bad_weight
        external_mask |= bad_weight

        # SExtractor WEIGHT_THRESH uses the native units of each map type:
        # low values are rejected for MAP_WEIGHT, high values for MAP_VAR/RMS.
        if WEIGHT_THRESH is not None:
            weight_threshold = float(WEIGHT_THRESH)
            if weight_type == "MAP_WEIGHT":
                threshold_bad = weight_data < weight_threshold
            else:  # MAP_VAR or MAP_RMS
                threshold_bad = weight_data > weight_threshold
            weight_bad_mask |= threshold_bad
            external_mask |= threshold_bad
    elif weight_type not in {"NONE", "BACKGROUND"}:
        raise ValueError(f"Unsupported WEIGHT_TYPE={WEIGHT_TYPE!r}.")

    # A FLAG_IMAGE is catalog metadata, not a detection mask in SExtractor.
    flag_data = None
    if FLAG_IMAGE is not None:
        flag_data, _ = _read_image_or_array(FLAG_IMAGE, "FLAG_IMAGE")
        if flag_data.shape != data.shape:
            raise ValueError("FLAG_IMAGE dimensions do not match science image.")

    if np.all(external_mask):
        raise ValueError("All pixels are masked; SEP cannot estimate a background.")

    # SEP background mesh sizes.
    # NOTE: SExtractor parses BACK_SIZE and BACK_FILTERSIZE as integer (not rounded!) parameters.
    #       Its original parser uses strtol(), which truncates decimal values.
    #       Reproduce the same behaviour in SEP.
    bw, bh = _as_pair(BACK_SIZE, "BACK_SIZE")
    fw, fh = _as_pair(BACK_FILTERSIZE, "BACK_FILTERSIZE")
    # bw, bh, fw, fh = int(round(bw)), int(round(bh)), int(round(fw)), int(round(fh))
    bw, bh, fw, fh = int(bw), int(bh), int(fw), int(fh)
    
    if min(bw, bh, fw, fh) < 1:
        raise ValueError("BACK_SIZE and BACK_FILTERSIZE values must be >= 1.")

    bkg = sep.Background(
        data,
        mask=np.ascontiguousarray(external_mask, dtype=bool),
        bw=bw,
        bh=bh,
        fw=fw,
        fh=fh,
        fthresh=float(BACK_FILTTHRESH),
    )
    bkg_rms = _native_float32(bkg.rms())
    bkg_auto = _native_float32(bkg.back())

    # For WEIGHT_TYPE=BACKGROUND, WEIGHT_THRESH is expressed in ADU RMS.
    # Recompute the background once so rejected pixels do not bias the mesh.
    if weight_type == "BACKGROUND" and WEIGHT_THRESH is not None:
        weight_threshold = float(WEIGHT_THRESH)
        if weight_threshold > 0:
            new_bad = np.isfinite(bkg_rms) & (bkg_rms > weight_threshold)
            if np.any(new_bad & ~external_mask):
                external_mask |= new_bad
                if np.all(external_mask):
                    raise ValueError("WEIGHT_THRESH masks all image pixels.")
                bkg = sep.Background(
                    data,
                    mask=np.ascontiguousarray(external_mask, dtype=bool),
                    bw=bw,
                    bh=bh,
                    fw=fw,
                    fh=fh,
                    fthresh=float(BACK_FILTTHRESH),
                )
                bkg_rms = _native_float32(bkg.rms())
                bkg_auto = _native_float32(bkg.back())

    back_type = str(BACK_TYPE).upper()
    if back_type == "AUTO":
        background = bkg_auto
    elif back_type == "MANUAL":
        background = np.full(data.shape, float(BACK_VALUE), dtype=np.float32)
    else:
        raise ValueError("BACK_TYPE must be AUTO or MANUAL.")

    data_sub = _native_float32(data - background)

    # Convert supported SExtractor weight-map encodings to an absolute RMS
    # image.  Invalid/zero weights remain masked throughout SEP processing.
    good_rms = (~external_mask) & np.isfinite(bkg_rms) & (bkg_rms > 0)
    if not np.any(good_rms):
        raise ValueError("No valid pixels are available for RMS estimation.")
    rms_scale = float(np.nanmedian(bkg_rms[good_rms]))

    if weight_type == "BACKGROUND":
        err_map = bkg_rms.copy()
    elif weight_type == "NONE":
        # Without a weight map SExtractor uses ONE global sigma (the median of
        # the mesh sigmas) for thresholds and errors, not the local RMS map.
        err_map = np.full(data.shape, float(bkg.globalrms), dtype=np.float32)
    elif weight_type == "MAP_RMS":
        err_map = weight_data.copy()
    elif weight_type in {"MAP_VAR", "MAP_WEIGHT"}:
        # SExtractor (RESCALE_WEIGHTS=Y, its default): the relative variances
        # are multiplied by sigfac**2, where sigfac is the median over the
        # background meshes of  sigma_image / sqrt(background of the variance
        # map), and the result is used as the pixel variance.
        wgood = ~weight_bad_mask
        if weight_type == "MAP_VAR":
            var_rel = np.where(wgood, weight_data, 1.0)
        else:
            var_rel = np.where(wgood, 1.0 / np.maximum(weight_data, np.finfo(np.float32).tiny), 1.0)
        var_rel = _native_float32(var_rel)
        wbkg = sep.Background(
            var_rel,
            mask=np.ascontiguousarray(external_mask, dtype=bool),
            bw=bw, bh=bh, fw=fw, fh=fh, fthresh=float(BACK_FILTTHRESH),
        )
        wback = np.asarray(wbkg.back(), dtype=np.float64)
        mesh_y = np.minimum(((np.arange(-(-data.shape[0] // bh)) + 0.5) * bh).astype(np.int64), data.shape[0] - 1)
        mesh_x = np.minimum(((np.arange(-(-data.shape[1] // bw)) + 0.5) * bw).astype(np.int64), data.shape[1] - 1)
        sig_s = np.asarray(bkg_rms, dtype=np.float64)[np.ix_(mesh_y, mesh_x)].ravel()
        wb_s = wback[np.ix_(mesh_y, mesh_x)].ravel()
        okm = (wb_s > 0.0) & (sig_s > 0.0)
        if not np.any(okm):
            raise ValueError("Could not determine a positive weight-map normalization.")
        sigfac = float(np.median(sig_s[okm] / np.sqrt(wb_s[okm])))
        err_map = np.sqrt(var_rel.astype(np.float64)) * sigfac

    err_map = _native_float32(err_map)
    bad_err = (~np.isfinite(err_map)) | (err_map <= 0) | (err_map >= 1.0e30)
    external_mask |= bad_err
    err_map[bad_err] = rms_scale

    external_mask = np.ascontiguousarray(external_mask, dtype=bool)
    if np.all(external_mask):
        raise ValueError("WEIGHT_THRESH masks all image pixels.")

    # Make the detection filter once.  The Gaussian is generated from its
    # descriptor; no external .conv file is read.
    kernel = _make_filter(
        FILTER, FILTER_NAME, FILTER_KERNEL, FILTER_FWHM, FILTER_SIZE, FILTER_NORM
    )

    # Detection threshold and segmentation map.
    extract_kwargs = dict(
        thresh=float(DETECT_THRESH),
        mask=external_mask,
        minarea=max(1, int(round(float(DETECT_MINAREA)))),
        filter_kernel=kernel,
        filter_type=str(SEP_FILTER_TYPE).lower(),
        deblend_nthresh=int(DEBLEND_NTHRESH),
        deblend_cont=float(DEBLEND_MINCONT),
        clean=_yes(CLEAN),
        clean_param=float(CLEAN_PARAM),
        gain=sep_gain,
        segmentation_map=True,
    )
    if str(THRESH_TYPE).upper() == "RELATIVE":
        extract_kwargs["err"] = err_map

    objects, segmap = sep.extract(data_sub, **extract_kwargs)
    segmap = np.ascontiguousarray(segmap, dtype=np.int32)

    # SExtractor's DETECT_MAXAREA=0 means unlimited. SEP has no direct
    # max-area setting, so discard larger detections and relabel the segmap.
    max_area = int(round(float(DETECT_MAXAREA)))
    if max_area > 0 and len(objects):
        keep = np.asarray(objects["npix"]) <= max_area
        if not np.all(keep):
            old_to_new = np.zeros(len(objects) + 1, dtype=np.int32)
            old_ids = np.flatnonzero(keep) + 1
            old_to_new[old_ids] = np.arange(1, len(old_ids) + 1, dtype=np.int32)
            segmap = old_to_new[segmap]
            objects = objects[keep]

    nobj = len(objects)
    ids = np.arange(1, nobj + 1, dtype=np.int32)

    # ------------------------------------------------------------------
    # Measurement stage
    # ------------------------------------------------------------------
    # SEP does the detection, deblending and cleaning (the same algorithms
    # as SExtractor).  Everything measured afterwards -- local background,
    # ISO / APER / AUTO photometry, flags -- is done by numpy ports of
    # SExtractor's own routines (see _sex_measure and the helpers above),
    # because SEP's photometry functions treat neighbours, masks and the
    # background differently from SExtractor.
    # As in SExtractor, the isophotal footprint is the *detection* footprint;
    # ANALYSIS_THRESH only sets ISOAREA, MU_THRESHOLD and the FWHM_IMAGE
    # threshold, so a value below DETECT_THRESH has no further effect.

    backphoto_type = str(BACKPHOTO_TYPE).upper()
    if backphoto_type not in {"LOCAL", "GLOBAL"}:
        raise ValueError("BACKPHOTO_TYPE must be LOCAL or GLOBAL.")
    backphoto_thick = BACKPHOTO_THICK if BACKPHOTO_SIZE is None else BACKPHOTO_SIZE

    # Masking of neighbouring sources during photometry.
    mask_type = str(MASK_TYPE).upper()
    if mask_type not in {"NONE", "BLANK", "CORRECT"}:
        raise ValueError("MASK_TYPE must be NONE, BLANK or CORRECT.")

    # Shared data and masks for photometric measurements.
    phot_data = data_sub
    phot_err = err_map

    # Global sigma and thresholds exactly as SExtractor defines them.
    backsig = float(bkg.globalrms)
    backnoise2 = float(_F32(backsig) * _F32(backsig))
    if str(THRESH_TYPE).upper() == "RELATIVE":
        analysis_threshfac = float(ANALYSIS_THRESH)
        analysis_thresh_const = float(ANALYSIS_THRESH) * backsig
    else:
        analysis_threshfac = float(ANALYSIS_THRESH) / backsig if backsig > 0 else 1.0
        analysis_thresh_const = float(ANALYSIS_THRESH)
    var_img = None
    if weight_type != "NONE":
        var_img = _native_float32(err_map * err_map)
    gainflag = (weight_type != "NONE") and _yes(WEIGHT_GAIN)
    convh = kernel.shape[0] if kernel is not None else 1

    # Per-pixel DETECTION threshold: relthresh * sqrt(variance convolved with the
    # detection filter) for relative thresholds with a weight/RMS map, constant
    # otherwise.  Its minimum over a footprint is the catalogue THRESHOLD.
    if str(THRESH_TYPE).upper() == "RELATIVE":
        if var_img is not None:
            cvar = _correlate_same(var_img, kernel) if kernel is not None else var_img
            detection_thr = (_F32(float(DETECT_THRESH)).astype(np.float64)
                             * np.sqrt(np.asarray(cvar, dtype=np.float64))).astype(_F32)
        else:
            detection_thr = float(_F32(float(DETECT_THRESH) * backsig))
    else:
        detection_thr = float(_F32(float(DETECT_THRESH)))

    saturation_level = SATUR_LEVEL
    if SATUR_KEY and header is not None and SATUR_KEY in header:
        saturation_level = float(header[SATUR_KEY])
    saturation_level = None if saturation_level is None else float(saturation_level)

    # ------------------------------------------------------------------
    # Basic object measurements and windowed centroids
    # ------------------------------------------------------------------
    if nobj:
        x = np.asarray(objects["x"], dtype=np.float64)
        y = np.asarray(objects["y"], dtype=np.float64)
        a = np.asarray(objects["a"], dtype=np.float64)
        b = np.asarray(objects["b"], dtype=np.float64)
        theta = np.asarray(objects["theta"], dtype=np.float64)

        safe_a = np.maximum(a, 1.0e-6)
        safe_b = np.maximum(b, 1.0e-6)

        # Normalize theta to the valid SEP interval.
        # Correct float32 rounding errors around +/- pi/2.
        half_pi = 0.5 * np.pi

        theta = np.asarray(theta, dtype=np.float64)
        theta = np.nan_to_num(
            theta,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        theta = (theta + half_pi) % np.pi - half_pi

        # Keep angles safely inside SEP limits.
        theta = np.clip(
            theta,
            -half_pi + 1.e-7,
            half_pi - 1.e-7
        )

        # Detection geometry and source centroids are 0-based in SEP;
        # SExtractor catalogue image coordinates are 1-based.
        x_image = x + 1.0
        y_image = y + 1.0

        auto_params = _as_pair(PHOT_AUTOPARAMS, "PHOT_AUTOPARAMS")
        auto_apertures = _as_pair(PHOT_AUTOAPERS, "PHOT_AUTOAPERS")
        kron_factor, min_kron_radius = auto_params
        apertures = _as_float_list(PHOT_APERTURES, "PHOT_APERTURES")
        if any(d <= 0 for d in apertures):
            raise ValueError("PHOT_APERTURES must contain positive diameters.")
        naper = len(apertures)

        #-------------------------------------------------------------------
        # SExtractor-faithful measurements: LOCAL background, ISO, APER, AUTO
        #-------------------------------------------------------------------
        det, parent_ymax, eaten = _sex_detection_context(
            data_sub, extract_kwargs, segmap, objects, max_area, _yes(CLEAN)
        )
        meas = _sex_measure(
            data_sub, external_mask, segmap, objects, det, parent_ymax, eaten,
            background, var_img, backnoise2, analysis_threshfac, analysis_thresh_const,
            gain, gainflag, convh, int(float(backphoto_thick)),
            backphoto_type == "LOCAL", float(BACK_PEARSON), mask_type != "NONE",
            mask_type == "CORRECT", auto_params, auto_apertures,
            apertures if compute_fixed_apertures else [], saturation_level, detection_thr,
            petroparam=_as_pair(PHOT_PETROPARAMS, "PHOT_PETROPARAMS") if compute_petro else None,
        )
        # ``det`` and ``eaten`` are kept for the windowed centroids further down.
        local_background = meas["dbkg"]
        flux_iso = meas["flux_iso"]
        fluxerr_iso = meas["fluxerr_iso"]
        isoarea = meas["isoarea"].astype(np.int32)
        isoareaf = meas["isoareaf"].astype(np.int32)
        flux_max = meas["flux_max"]
        threshold_cat = meas["thresh"]            # analysis threshold - dbkg (MU_THRESHOLD)
        dthresh_cat = meas["dthresh"]             # detection threshold  (THRESHOLD)
        fwhm_cat = meas["fwhm"]
        background_cat = meas["bkg"]
        flux_auto = meas["flux_auto"].copy()
        fluxerr_auto = meas["fluxerr_auto"].copy()
        kron_scale = meas["kron"]
        flux_aper = np.zeros((nobj, naper), dtype=np.float64)
        fluxerr_aper = np.zeros((nobj, naper), dtype=np.float64)
        if compute_fixed_apertures:
            flux_aper[:] = meas["flux_aper"]
            fluxerr_aper[:] = meas["fluxerr_aper"]
        saturated = meas["saturated"]
        phot_flags = meas["flags"]

        # Petrosian photometry (port of computepetroflux(), run in _sex_measure
        # only when a Petrosian column is requested; its flags are already in FLAGS).
        if compute_petro:
            flux_petro = meas["flux_petro"]
            fluxerr_petro = meas["fluxerr_petro"]
            petro_radius = meas["petro"]
        else:
            flux_petro = np.full(nobj, np.nan, dtype=np.float64)
            fluxerr_petro = np.full(nobj, np.nan, dtype=np.float64)
            petro_radius = np.full(nobj, np.nan, dtype=np.float64)

        # Flux radii and windowed positions are comparatively expensive and
        # are calculated only when requested in CATALOG_COLUMNS.
        need_winpos = bool(requested_bases & {"XWIN_IMAGE", "YWIN_IMAGE", "FLAGS_WIN"})
        need_flux_radius = ("FLUX_RADIUS" in requested_bases) or need_winpos
        flux_fracs = _as_float_list(PHOT_FLUXFRAC, "PHOT_FLUXFRAC")
        if need_flux_radius:
            if any((f <= 0 or f >= 1) for f in flux_fracs):
                raise ValueError("PHOT_FLUXFRAC values must be strictly between 0 and 1.")
            rmax = np.maximum(
                6.0 * np.maximum(safe_a, safe_b),
                kron_scale * np.maximum(safe_a, safe_b) * 1.05,
            )
            flux_radius = np.full((nobj, len(flux_fracs)), np.nan, dtype=np.float64)
            flux_radius_flags = np.zeros(nobj, dtype=np.int32)
            good_radius = np.isfinite(flux_auto) & (flux_auto > 0)
            if np.any(good_radius):
                fr, frflag = sep.flux_radius(
                    phot_data, x[good_radius], y[good_radius], rmax[good_radius],
                    np.asarray(flux_fracs),
                    normflux=flux_auto[good_radius],
                    mask=external_mask,
                    segmap=segmap if mask_type in {"BLANK", "CORRECT"} else None,
                    seg_id=ids[good_radius] if mask_type in {"BLANK", "CORRECT"} else None,
                    subpix=5,
                )
                flux_radius[good_radius] = np.asarray(fr, dtype=np.float64)
                flux_radius_flags[good_radius] = np.asarray(frflag, dtype=np.int32)
        else:
            flux_radius = np.empty((nobj, 0), dtype=np.float64)
            flux_radius_flags = np.zeros(nobj, dtype=np.int32)
            good_radius = np.zeros(nobj, dtype=bool)
            rmax = np.zeros(nobj, dtype=np.float64)

        if need_winpos:
            # SExtractor's windowed-position sigma is derived from the
            # half-light radius: sigma = (2 / 2.35) * FLUX_RADIUS(0.5).
            half_idx = next((i for i, frac in enumerate(flux_fracs) if np.isclose(frac, 0.5)), None)
            if half_idx is not None:
                r50 = flux_radius[:, half_idx].copy()
            else:
                r50 = np.full(nobj, np.nan, dtype=np.float64)
                if np.any(good_radius):
                    r50_good, _ = sep.flux_radius(
                        phot_data, x[good_radius], y[good_radius], rmax[good_radius],
                        0.5, normflux=flux_auto[good_radius], mask=external_mask,
                        segmap=segmap if mask_type in {"BLANK", "CORRECT"} else None,
                        seg_id=ids[good_radius] if mask_type in {"BLANK", "CORRECT"} else None,
                        subpix=5,
                    )
                    r50[good_radius] = np.asarray(r50_good, dtype=np.float64)

            # Half-light radius as in growth.c: bounded to [0.5 pixel, 6a].
            rlim_hl = np.maximum(6.0 * np.asarray(a, dtype=np.float64), float(auto_apertures[0]))
            hl_rad = np.where(np.isfinite(r50), np.minimum(r50, rlim_hl), 0.5)
            hl_rad = np.maximum(hl_rad, _GROWTH_MINHLRAD)
            xwin, ywin, win_flags, win_ap_flags = _sex_winpos_all(
                phot_data, external_mask, segmap, det, eaten, mask_type != "NONE",
                mask_type == "CORRECT", x, y, hl_rad,
                np.asarray(objects["cxx"], dtype=np.float64),
                np.asarray(objects["cyy"], dtype=np.float64),
                np.asarray(objects["cxy"], dtype=np.float64),
            )
            phot_flags = np.asarray(phot_flags, dtype=np.int32) | win_ap_flags
        else:
            xwin = np.full(nobj, np.nan, dtype=np.float64)
            ywin = np.full(nobj, np.nan, dtype=np.float64)
            win_flags = np.zeros(nobj, dtype=np.int32)
        del det, eaten

        # First-order propagation of SEP's second-moment errors into ellipse
        # axis/angle errors. The moment-error covariance terms are unavailable,
        # so this assumes independent moment errors and remains approximate.
        errx2 = np.asarray(objects["errx2"], dtype=np.float64)
        erry2 = np.asarray(objects["erry2"], dtype=np.float64)
        errxy = np.asarray(objects["errxy"], dtype=np.float64)
        q = np.asarray(objects["x2"], dtype=np.float64) - np.asarray(objects["y2"], dtype=np.float64)
        xy = np.asarray(objects["xy"], dtype=np.float64)
        disc = np.sqrt((0.5 * q) ** 2 + xy ** 2)
        lam_a = 0.5 * (np.asarray(objects["x2"], dtype=np.float64) + np.asarray(objects["y2"], dtype=np.float64)) + disc
        lam_b = 0.5 * (np.asarray(objects["x2"], dtype=np.float64) + np.asarray(objects["y2"], dtype=np.float64)) - disc
        safe_disc = np.maximum(disc, 1.0e-20)
        safe_lam_a = np.maximum(lam_a, 1.0e-20)
        safe_lam_b = np.maximum(lam_b, 1.0e-20)

        da_dx = 0.5 + q / (4.0 * safe_disc)
        da_dy = 0.5 - q / (4.0 * safe_disc)
        da_dxy = xy / safe_disc
        db_dx = 0.5 - q / (4.0 * safe_disc)
        db_dy = 0.5 + q / (4.0 * safe_disc)
        db_dxy = -xy / safe_disc

        sigma_lam_a = np.sqrt(
            (da_dx * errx2) ** 2 + (da_dy * erry2) ** 2 + (da_dxy * errxy) ** 2
        )
        sigma_lam_b = np.sqrt(
            (db_dx * errx2) ** 2 + (db_dy * erry2) ** 2 + (db_dxy * errxy) ** 2
        )
        err_a = safe_a / (2.0 * safe_lam_a) * sigma_lam_a
        err_b = safe_b / (2.0 * safe_lam_b) * sigma_lam_b

        denom_theta = np.maximum(q**2 + (2.0 * xy) ** 2, 1.0e-20)
        dtheta_dx = -xy / denom_theta
        dtheta_dy = xy / denom_theta
        dtheta_dxy = q / denom_theta
        err_theta = np.degrees(np.sqrt(
            (dtheta_dx * errx2) ** 2 +
            (dtheta_dy * erry2) ** 2 +
            (dtheta_dxy * errxy) ** 2
        ))

        # Optional sky coordinates and local pixel-to-world geometry.
        sky_ra = sky_dec = None
        theta_world = theta_deg = np.degrees(theta)
        a_world = b_world = fwhm_world = None
        theta_sky = None
        pixel_area_arcsec2 = np.full(nobj, float(PIXEL_SCALE) ** 2 if float(PIXEL_SCALE) > 0 else np.nan)

        if header is not None and WCS is not None:
            try:
                wcs = WCS(header).celestial
                if wcs.has_celestial:
                    sky_native = wcs.pixel_to_world(x, y)
                    sky_icrs = sky_native.icrs if hasattr(sky_native, "icrs") else sky_native
                    sky_ra = np.asarray(sky_icrs.ra.deg, dtype=np.float64)
                    sky_dec = np.asarray(sky_icrs.dec.deg, dtype=np.float64)

                    # Estimate the local tangent-plane Jacobian (east/north,
                    # degrees per pixel) by finite differences at each source.
                    sky_x = wcs.pixel_to_world(x + 1.0, y)
                    sky_y = wcs.pixel_to_world(x, y + 1.0)
                    ex, nxw = sky_icrs.spherical_offsets_to(
                        sky_x.icrs if hasattr(sky_x, "icrs") else sky_x
                    )
                    ey, nyw = sky_icrs.spherical_offsets_to(
                        sky_y.icrs if hasattr(sky_y, "icrs") else sky_y
                    )
                    ex, nxw = np.asarray(ex.deg), np.asarray(nxw.deg)
                    ey, nyw = np.asarray(ey.deg), np.asarray(nyw.deg)

                    ct, st = np.cos(theta), np.sin(theta)
                    major_e = ex * ct + ey * st
                    major_n = nxw * ct + nyw * st
                    minor_e = -ex * st + ey * ct
                    minor_n = -nxw * st + nyw * ct
                    major_scale = np.hypot(major_e, major_n)
                    minor_scale = np.hypot(minor_e, minor_n)
                    pixel_area_deg2 = np.abs(ex * nyw - ey * nxw)
                    pixel_area_arcsec2 = pixel_area_deg2 * 3600.0**2

                    a_world = a * major_scale
                    b_world = b * minor_scale
                    fwhm_world = np.asarray(fwhm_cat, dtype=np.float64) * np.sqrt(pixel_area_deg2)
                    theta_world = np.degrees(np.arctan2(major_n, major_e))
                    theta_world = (theta_world + 180.0) % 360.0 - 180.0
                    # Position angle east of north.
                    theta_sky = np.degrees(np.arctan2(major_e, major_n))
            except Exception:
                sky_ra = sky_dec = None
                a_world = b_world = fwhm_world = theta_sky = None

        if a_world is None:
            if float(PIXEL_SCALE) > 0:
                scale_deg = float(PIXEL_SCALE) / 3600.0
                a_world = a * scale_deg
                b_world = b * scale_deg
                fwhm_world = np.asarray(fwhm_cat, dtype=np.float64) * scale_deg
            else:
                a_world = np.full(nobj, np.nan)
                b_world = np.full(nobj, np.nan)
                fwhm_world = np.full(nobj, np.nan)

        # FLAG_IMAGE summaries over each object's isophotal footprint.
        # Use indexed reductions instead of scanning the full image per source.
        ima_flags_iso = np.zeros(nobj, dtype=np.int64)
        nima_flags_iso = np.zeros(nobj, dtype=np.int32)
        if flag_data is not None:
            ftype = str(FLAG_TYPE).upper()
            if ftype not in {"OR", "AND", "MIN", "MAX", "MOST"}:
                raise ValueError("FLAG_TYPE must be OR, AND, MIN, MAX or MOST.")

            labels_all = segmap.ravel().astype(np.int64, copy=False)
            values_all = np.asarray(flag_data).ravel()
            selected = (labels_all > 0) & np.isfinite(values_all) & (values_all != 0)
            labels = labels_all[selected] - 1
            values = values_all[selected].astype(np.int64, copy=False)

            if values.size:
                counts_nonzero = np.bincount(labels, minlength=nobj).astype(np.int32)
                if ftype == "OR":
                    np.bitwise_or.at(ima_flags_iso, labels, values)
                    nima_flags_iso = counts_nonzero
                elif ftype == "AND":
                    ima_flags_iso.fill(-1)
                    np.bitwise_and.at(ima_flags_iso, labels, values)
                    ima_flags_iso[counts_nonzero == 0] = 0
                    nima_flags_iso = counts_nonzero
                elif ftype == "MIN":
                    ima_flags_iso.fill(np.iinfo(np.int64).max)
                    np.minimum.at(ima_flags_iso, labels, values)
                    ima_flags_iso[counts_nonzero == 0] = 0
                    # SExtractor counts pixels equal to the selected value.
                    np.add.at(nima_flags_iso, labels[values == ima_flags_iso[labels]], 1)
                elif ftype == "MAX":
                    np.maximum.at(ima_flags_iso, labels, values)
                    np.add.at(nima_flags_iso, labels[values == ima_flags_iso[labels]], 1)
                else:  # MOST: group by label and count non-zero flag values.
                    order = np.argsort(labels, kind="stable")
                    sorted_labels = labels[order]
                    sorted_values = values[order]
                    starts = np.r_[0, np.flatnonzero(np.diff(sorted_labels)) + 1]
                    ends = np.r_[starts[1:], len(sorted_labels)]
                    for start, end in zip(starts, ends):
                        obj_id = sorted_labels[start]
                        unique, counts = np.unique(sorted_values[start:end], return_counts=True)
                        chosen = unique[np.argmax(counts)]
                        ima_flags_iso[obj_id] = chosen
                        nima_flags_iso[obj_id] = np.count_nonzero(sorted_values[start:end] == chosen)


        # Convert the SEP theta to SExtractor's degrees and build columns.
        theta_deg = np.degrees(theta)
        fwhm_image = np.asarray(fwhm_cat, dtype=np.float64)
        elongation = safe_a / safe_b
        ellipticity = 1.0 - safe_b / safe_a
        polar = (safe_a**2 - safe_b**2) / (safe_a**2 + safe_b**2)

        mu_max = np.full(nobj, 99.0, dtype=np.float64)
        mu_threshold = np.full(nobj, 99.0, dtype=np.float64)
        good_area = np.isfinite(pixel_area_arcsec2) & (pixel_area_arcsec2 > 0)
        good_peak = (flux_max > 0) & good_area
        mu_max[good_peak] = (
            float(MAG_ZEROPOINT)
            - 2.5 * np.log10(flux_max[good_peak] * pixel_area_arcsec2[good_peak])
        )
        object_threshold = np.asarray(threshold_cat, dtype=np.float64)
        good_threshold = (object_threshold > 0) & good_area
        mu_threshold[good_threshold] = (
            float(MAG_ZEROPOINT)
            - 2.5 * np.log10(object_threshold[good_threshold] * pixel_area_arcsec2[good_threshold])
        )

        # FLAGS use SExtractor's bit values.  CROWDED (1) and APERTURE_PB (16)
        # come from the photometry port, SATURATED (4) from the peak value,
        # MERGED (2) and TRUNCATED (8) from the detection stage.
        sex_flags = np.asarray(phot_flags, dtype=np.int32).copy()
        sep_obj_flags = np.asarray(objects["flag"], dtype=np.int32)
        sex_flags[(sep_obj_flags & int(getattr(sep, "OBJ_MERGED", 0x0001))) != 0] |= _OBJ_MERGED
        sex_flags[(sep_obj_flags & int(getattr(sep, "OBJ_TRUNC", 0x0002))) != 0] |= _OBJ_TRUNC

        # Gaussian-corrected isophotal flux (SExtractor's computeisocorflux()).
        flux_isocor, fluxerr_isocor, isocor_eta = _isocor_flux(
            flux_iso, fluxerr_iso, isoareaf, dthresh_cat
        )

        # FLUX_BEST: ISOCOR when the object is flagged CROWDED, AUTO otherwise.
        best_uses_isocor = (sex_flags & _OBJ_CROWDED) != 0
        flux_best = np.where(best_uses_isocor, flux_isocor, flux_auto)
        fluxerr_best = np.where(best_uses_isocor, fluxerr_isocor, fluxerr_auto)

        # Weight-map quality flags. Bit 1 indicates a low-weight pixel
        # overlapping the isophotal footprint; bit 2 indicates one touching
        # its boundary. With a single map used for detection and measurement,
        # overlap is normally impossible because bad pixels are masked before
        # extraction, but the calculation is retained for completeness.
        flags_weight = np.zeros(nobj, dtype=np.int32)
        nlowweight_iso = np.zeros(nobj, dtype=np.int32)
        if weight_data is not None and np.any(weight_bad_mask):
            low_labels = segmap[weight_bad_mask]
            low_labels = low_labels[low_labels > 0]
            if low_labels.size:
                nlowweight_iso = np.bincount(
                    low_labels.astype(np.int64) - 1, minlength=nobj
                ).astype(np.int32)
                flags_weight[nlowweight_iso > 0] |= 1

            bad_integral = _integral_image(weight_bad_mask.astype(np.float64))
            for ii, obj in enumerate(objects):
                bx0 = max(0, int(obj["xmin"]) - 1)
                bx1 = min(nx, int(obj["xmax"]) + 2)
                by0 = max(0, int(obj["ymin"]) - 1)
                by1 = min(ny, int(obj["ymax"]) + 2)
                nbad_touch = _rect_sum(bad_integral, bx0, by0, bx1, by1)
                if nbad_touch > 0:
                    flags_weight[ii] |= 2

        column_values = {
            "NUMBER": ids,
            "X_IMAGE": x_image,
            "Y_IMAGE": y_image,
            "X_IMAGE_DBL": x_image,
            "Y_IMAGE_DBL": y_image,
            "X2_IMAGE": objects["x2"],
            "Y2_IMAGE": objects["y2"],
            "XY_IMAGE": objects["xy"],
            "ERRX2_IMAGE": errx2,
            "ERRY2_IMAGE": erry2,
            "ERRXY_IMAGE": errxy,
            "A_IMAGE": a,
            "B_IMAGE": b,
            "THETA_IMAGE": theta_deg,
            "CXX_IMAGE": objects["cxx"],
            "CYY_IMAGE": objects["cyy"],
            "CXY_IMAGE": objects["cxy"],
            "ERRA_IMAGE": err_a,
            "ERRB_IMAGE": err_b,
            "ERRTHETA_IMAGE": err_theta,
            "XWIN_IMAGE": np.asarray(xwin) + 1.0,
            "YWIN_IMAGE": np.asarray(ywin) + 1.0,
            "FWHM_IMAGE": fwhm_image,
            # SExtractor *_WORLD size columns are expressed in degrees.
            "FWHM_WORLD": fwhm_world,
            "A_WORLD": a_world,
            "B_WORLD": b_world,
            "THETA_WORLD": theta_world,
            "THETA_SKY": theta_sky if theta_sky is not None else theta_world,
            "THETA_J2000": theta_sky if theta_sky is not None else theta_world,
            "MU_MAX": mu_max,
            "MU_THRESHOLD": mu_threshold,
            "ELONGATION": elongation,
            "ELLIPTICITY": ellipticity,
            "POLAR_IMAGE": polar,
            "XMIN_IMAGE": np.asarray(objects["xmin"]) + 1,
            "YMIN_IMAGE": np.asarray(objects["ymin"]) + 1,
            "XMAX_IMAGE": np.asarray(objects["xmax"]) + 1,
            "YMAX_IMAGE": np.asarray(objects["ymax"]) + 1,
            # SExtractor reports the peak of the *filtered* detection image.
            "XPEAK_IMAGE": np.asarray(objects["xcpeak"] if "xcpeak" in objects.dtype.names else objects["xpeak"]) + 1,
            "YPEAK_IMAGE": np.asarray(objects["ycpeak"] if "ycpeak" in objects.dtype.names else objects["ypeak"]) + 1,
            "FLUX_ISO": flux_iso,
            "FLUXERR_ISO": fluxerr_iso,
            "MAG_ISO": _mag_from_flux(flux_iso, float(MAG_ZEROPOINT)),
            "MAGERR_ISO": _mag_error(flux_iso, fluxerr_iso),
            "FLUX_ISOCOR": flux_isocor,
            "FLUXERR_ISOCOR": fluxerr_isocor,
            "MAG_ISOCOR": _mag_from_flux(flux_isocor, float(MAG_ZEROPOINT)),
            "MAGERR_ISOCOR": _mag_error(flux_isocor, fluxerr_isocor),
            "FLUX_BEST": flux_best,
            "FLUXERR_BEST": fluxerr_best,
            "MAG_BEST": _mag_from_flux(flux_best, float(MAG_ZEROPOINT)),
            "MAGERR_BEST": _mag_error(flux_best, fluxerr_best),
            "FLUX_APER": flux_aper,
            "FLUXERR_APER": fluxerr_aper,
            "MAG_APER": _mag_from_flux(flux_aper, float(MAG_ZEROPOINT)),
            "MAGERR_APER": _mag_error(flux_aper, fluxerr_aper),
            "FLUX_AUTO": flux_auto,
            "FLUXERR_AUTO": fluxerr_auto,
            "MAG_AUTO": _mag_from_flux(flux_auto, float(MAG_ZEROPOINT)),
            "MAGERR_AUTO": _mag_error(flux_auto, fluxerr_auto),
            "FLUX_PETRO": flux_petro,
            "FLUXERR_PETRO": fluxerr_petro,
            "MAG_PETRO": _mag_from_flux(flux_petro, float(MAG_ZEROPOINT)),
            "MAGERR_PETRO": _mag_error(flux_petro, fluxerr_petro),
            "PETRO_RADIUS": petro_radius,
            "FLUX_RADIUS": flux_radius,
            "KRON_RADIUS": kron_scale,
            "BACKGROUND": background_cat,
            "THRESHOLD": dthresh_cat,
            "FLUX_MAX": flux_max,
            "ISOAREA_IMAGE": isoarea,
            "ISOAREAF_IMAGE": isoareaf,
            "FLAGS": sex_flags,
            "FLAGS_WEIGHT": flags_weight,
            "FLAGS_WIN": np.asarray(win_flags, dtype=np.int32),
            "IMAFLAGS_ISO": ima_flags_iso,
            "NLOWWEIGHT_ISO": nlowweight_iso,
            "NIMAFLAGS_ISO": nima_flags_iso,
            "SATURATED": saturated,
        }
        if sky_ra is not None:
            column_values["ALPHA_J2000"] = sky_ra
            column_values["DELTA_J2000"] = sky_dec
            column_values["X_WORLD"] = sky_ra
            column_values["Y_WORLD"] = sky_dec

        # Preserve scalar columns for single-aperture / single-fraction runs.
        if flux_aper.shape[1] == 1:
            column_values["FLUX_APER"] = flux_aper[:, 0]
            column_values["FLUXERR_APER"] = fluxerr_aper[:, 0]
            column_values["MAG_APER"] = column_values["MAG_APER"][:, 0]
            column_values["MAGERR_APER"] = column_values["MAGERR_APER"][:, 0]
        if flux_radius.ndim == 2 and flux_radius.shape[1] == 1:
            column_values["FLUX_RADIUS"] = flux_radius[:, 0]

    else:
        # Empty catalogue: preserve the requested column schema with empty arrays.
        column_values = {}
        scalar_names = {
            "NUMBER", "X_IMAGE", "Y_IMAGE", "X_IMAGE_DBL", "Y_IMAGE_DBL",
            "X2_IMAGE", "Y2_IMAGE", "XY_IMAGE", "ERRX2_IMAGE", "ERRY2_IMAGE", "ERRXY_IMAGE",
            "A_IMAGE", "B_IMAGE", "THETA_IMAGE", "CXX_IMAGE", "CYY_IMAGE", "CXY_IMAGE",
            "ERRA_IMAGE", "ERRB_IMAGE", "ERRTHETA_IMAGE", "THETA_SKY", "THETA_J2000",
            "XWIN_IMAGE", "YWIN_IMAGE", "FWHM_IMAGE", "FWHM_WORLD", "A_WORLD", "B_WORLD", "THETA_WORLD",
            "MU_MAX", "MU_THRESHOLD", "ELONGATION", "ELLIPTICITY", "POLAR_IMAGE",
            "XMIN_IMAGE", "YMIN_IMAGE", "XMAX_IMAGE", "YMAX_IMAGE", "XPEAK_IMAGE", "YPEAK_IMAGE",
            "FLUX_ISO", "FLUXERR_ISO", "MAG_ISO", "MAGERR_ISO",
            "FLUX_ISOCOR", "FLUXERR_ISOCOR", "MAG_ISOCOR", "MAGERR_ISOCOR",
            "FLUX_BEST", "FLUXERR_BEST", "MAG_BEST", "MAGERR_BEST",
            "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
            "FLUX_PETRO", "FLUXERR_PETRO", "MAG_PETRO", "MAGERR_PETRO",
            "PETRO_RADIUS", "KRON_RADIUS", "BACKGROUND", "THRESHOLD", "FLUX_MAX",
            "ISOAREA_IMAGE", "ISOAREAF_IMAGE", "FLAGS", "FLAGS_WEIGHT", "FLAGS_WIN",
            "IMAFLAGS_ISO", "NIMAFLAGS_ISO", "NLOWWEIGHT_ISO", "SATURATED",
            "ALPHA_J2000", "DELTA_J2000", "X_WORLD", "Y_WORLD",
        }
        for name in scalar_names:
            column_values[name] = np.empty(0, dtype=np.float64)
        na = len(_as_float_list(PHOT_APERTURES, "PHOT_APERTURES"))
        nf = len(_as_float_list(PHOT_FLUXFRAC, "PHOT_FLUXFRAC"))
        column_values["FLUX_APER"] = np.empty((0, na), dtype=np.float64) if na != 1 else np.empty(0)
        column_values["FLUXERR_APER"] = np.empty((0, na), dtype=np.float64) if na != 1 else np.empty(0)
        column_values["MAG_APER"] = np.empty((0, na), dtype=np.float64) if na != 1 else np.empty(0)
        column_values["MAGERR_APER"] = np.empty((0, na), dtype=np.float64) if na != 1 else np.empty(0)
        column_values["FLUX_RADIUS"] = np.empty((0, nf), dtype=np.float64) if nf != 1 else np.empty(0)

    # ------------------------------------------------------------------
    # Optional extra derived columns and catalogue selection
    # ------------------------------------------------------------------
    if not requested_columns:
        raise ValueError("CATALOG_COLUMNS must contain at least one column, or be None.")

    cat = Table()
    missing = []
    for requested in requested_columns:
        base, element = _normalise_catalog_column_name(requested)
        if base not in column_values:
            missing.append(requested)
            continue
        try:
            cat[requested] = _make_catalog_column(base, column_values[base], element)
        except ValueError:
            raise

    if missing:
        raise ValueError(
            "The following requested catalogue columns are not implemented or "
            "not available for this image: " + ", ".join(missing) + ". "
            "Use a supported column name or remove it from CATALOG_COLUMNS."
        )

    # ------------------------------------------------------------------
    # Check images
    # ------------------------------------------------------------------
    if CHECKIMAGE_TYPE is None:
        check_types = ["NONE"]
    elif isinstance(CHECKIMAGE_TYPE, str):
        check_types = [part.strip() for part in CHECKIMAGE_TYPE.split(",") if part.strip()]
    else:
        check_types = list(CHECKIMAGE_TYPE)
    if isinstance(CHECKIMAGE_NAME, str) and "," in CHECKIMAGE_NAME:
        check_names = [part.strip() for part in CHECKIMAGE_NAME.split(",")]
    else:
        check_names = [CHECKIMAGE_NAME] if isinstance(CHECKIMAGE_NAME, (str, os.PathLike)) or CHECKIMAGE_NAME is None else list(CHECKIMAGE_NAME)

    if len(check_types) == 1 and len(check_names) > 1:
        raise ValueError("CHECKIMAGE_NAME must be a single path or match CHECKIMAGE_TYPE length.")
    if len(check_types) > 1 and len(check_names) != len(check_types):
        raise ValueError("For multiple CHECKIMAGE_TYPE values, provide the same number of CHECKIMAGE_NAME paths.")

    # Build Kron radii for APERTURES check image if it is requested.
    kron_for_check = column_values.get("KRON_RADIUS", np.empty(0))
    check_filter = None
    if kernel is not None:
        check_filter = _correlate_same(data_sub, kernel)

    for check_type, check_name in zip(check_types, check_names):
        ctype = check_type.strip().upper()
        image_out = None
        if ctype == "NONE":
            continue
        elif ctype == "BACKGROUND":
            image_out = background
        elif ctype == "BACKGROUND_RMS":
            image_out = bkg_rms
        elif ctype in {"-BACKGROUND", "BACKGROUND_SUBTRACTED"}:
            image_out = data_sub
        elif ctype == "FILTERED":
            image_out = check_filter if check_filter is not None else data_sub
        elif ctype == "SEGMENTATION":
            image_out = segmap.astype(np.float32)
        elif ctype == "OBJECTS":
            image_out = np.where(segmap > 0, data_sub, 0.0).astype(np.float32)
        elif ctype == "-OBJECTS":
            image_out = np.where(segmap == 0, data_sub, 0.0).astype(np.float32)
        elif ctype == "APERTURES":
            if nobj:
                image_out = _make_aperture_check(
                    data.shape, objects, kron_for_check, auto_apertures[1]
                )
            else:
                image_out = np.zeros(data.shape, dtype=np.float32)
        elif ctype in {"MINIBACKGROUND", "MINIBACK_RMS"}:
            raise NotImplementedError(
                f"CHECKIMAGE_TYPE={ctype} is not exposed by SEP's Background API. "
                "Use BACKGROUND or BACKGROUND_RMS."
            )
        else:
            raise ValueError(f"Unsupported CHECKIMAGE_TYPE={check_type!r}.")

        if check_name is not None:
            check_path = os.fspath(check_name)
            parent = os.path.dirname(os.path.abspath(check_path))
            os.makedirs(parent, exist_ok=True)
            fits.writeto(
                check_path,
                np.asarray(image_out, dtype=np.float32),
                header=header,
                overwrite=True,
            )

    # ------------------------------------------------------------------
    # Save catalogue
    # ------------------------------------------------------------------
    catalog_type = str(CATALOG_TYPE).upper()
    if catalog_type not in {"NONE", "FITS", "FITS_1.0", "ASCII", "ASCII_HEAD", "ASCII_HEADER"}:
        raise NotImplementedError(
            f"CATALOG_TYPE={CATALOG_TYPE!r} is not supported. "
            "Supported types are FITS_1.0, ASCII, ASCII_HEAD and NONE."
        )
    if catalog_type == "NONE":
        return cat
    if CATALOG_NAME is not None:
        out_path = os.fspath(CATALOG_NAME)
        parent = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(parent, exist_ok=True)
        if catalog_type in {"FITS", "FITS_1.0"}:
            cat.write(out_path, format="fits", overwrite=True)
        elif catalog_type == "ASCII":
            if any(np.asarray(col).ndim > 1 for col in cat.columns.values()):
                raise NotImplementedError("Vector catalogue columns require FITS_1.0 output.")
            cat.write(out_path, format="ascii.no_header", overwrite=True)
        elif catalog_type in {"ASCII_HEAD", "ASCII_HEADER"}:
            if any(np.asarray(col).ndim > 1 for col in cat.columns.values()):
                raise NotImplementedError("Vector catalogue columns require FITS_1.0 output.")
            cat.write(out_path, format="ascii.basic", overwrite=True)
    return cat


__all__ = [
    "sim_SExtractor",
    "DEFAULT_CATALOG_COLUMNS",
    "SUPPORTED_CATALOG_COLUMNS",
    "SIM_SEXTRACTOR_NOTES",
]
