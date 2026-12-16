###################################################################
Name="NOISEMPIRE"
Version="2.0.1" # Major.Minor.Patch: major = incompatible changes; minor = new backward-compatible functions; patch = backward-compatible bug fixes
Years="2023-2026"
Developer="Ivano Baronchelli"

###################################################################
# NOISEMPIRE simulates an astronomical image (radio interferometric images in particular) using a real image as
# reference.
#
# Usage:
#   $ python noisempire.py config_file.txt
#   $ python noisempire.py config_file.txt --INPUT_IMAGE input_image.fits [--PARAMETER value ...]
# Every parameter of the configuration file (see default_config.txt) can also be given on the command line.
#
# The input image (or flattened cube) is separated into components: pixel-scale noise, large- and small-scale
# backgrounds, high-frequency patterns, radial/elliptical patterns around the bright sources, bowls around the
# sources, sources. Each component is simulated (or copied, if requested in the configuration file) with the
# statistical properties of the original one: flux distribution, power spectrum, correlations with the other
# components, position relative to the sources. Outputs: the simulated image (noise only, or noise plus simulated
# sources), optionally the single components, and a diagnostic report (PS_report_<image>.pdf/.txt) that compares
# original and simulated components.
#
# Requirements: python 3, numpy, scipy, astropy, matplotlib, opencv-python (cv2), scikit-image, sep (used through
# sep_sextractor.py, distributed with this file).
# Source extraction: SEP (Barbary 2016, doi:10.5281/zenodo.159035), the library of the core algorithms of Source
# Extractor (Bertin & Arnouts 1996): please cite both if you use this program in a publication.
#
# Ivano Baronchelli 2023-2026
###################################################################
# Versioning
###################################################################
# V1.0.5 and V2.0.0 were internal versions, not released: the public versions go from V1.0.4 to V2.0.1.
#
# V2.0.0 --> V2.0.1
# - New module sep_sextractor.py (SEP with the behaviour of SExtractor): no external SExtractor
#   configuration files needed (parameter SEX_FOLDER removed).
# - New diagnostic report (parameter PS_REPORT): flux distributions and power spectra of the original
#   and simulated components (PS_report_<image>.pdf/.txt).
# - Power spectra of the simulated noise and backgrounds matched to the original ones; correlations
#   between the two backgrounds and between noise and backgrounds reproduced.
# - Holes left by the removed sources filled with random patches with the measured power spectrum;
#   coherent HF patterns (stripes, fringes) continued inside the holes; border of the science area
#   taken into account.
# - HF patterns simulated (new parameter HFN_TYPE: Simulate or Original).
# - Radial/elliptical patterns measured around each bright source and simulated around its simulated
#   counterpart, proportional to the flux (new parameter REP_TYPE; new outputs IMG_SIM_RAD, IMG_SIM_ELL).
# - Bowls around the sources, uniform part of the patterns and excess of noise around the bright
#   sources reproduced around the simulated sources.
# - Simulated sources: true beam with its position angle; deconvolved intrinsic shapes with their
#   original orientation; sources cut by the border as in the input image (new parameter
#   SIM_SRCS_BORDER_CUT).
# - New parameter SRCS_TYPE (Realistic, Fitted, SimpleGauss, Original): sources not described by the
#   catalog Gaussians reproduced with fitted multi-Gaussian models; Realistic adds random deformations.
# - New parameters SRCS_POSITION (Random, Original, Original_REP) and SIM_SRCS_PSF (Auto, Beam, Image).
# - IMG_PARAMS Image: beam measured on the image; IMG_PARAMS Header: also WCS, other common keywords
#   and AIPS history.
# - MAX_VAL no longer masks the cores of real sources.
# - New parameter END_IN_PDB (stop in pdb at the end; before: always with DEBUG True).
# - Parallel computation of the analysis of the radial/elliptical patterns.
# - NOISE_CONV ACF removed (not working since V2.0.0; the global ACF is reproduced by the
#   power-spectrum matching). WORKDIR created if missing. IMG_FLAT_NOISE and IMG_SRCS2 work also
#   with DEBUG False.
# - Code cleaned for the publication: discarded methods and commented-out code removed.
#
# V1.0.5 --> V2.0.0
# - Source Extractor (SExtractor) replaced by SEP (Python library for Source Extraction and
#   Photometry; https://sep.readthedocs.io/en/stable/). External configuration files still required.
#
# V1.0.4 --> V1.0.5
# - Bugs corrected: source simulation -> improved standard deviation computation (random apertures);
#   AUTO simulation method -> non-scientific image areas excluded with a new weighting map.
# - Output image of the deep extraction (IMG_SRCS_4SIM) corrected (a background-subtracted image was
#   written in place of the sources).
#
# V1.0.3 --> V1.0.4
# - PSF-scale noise and backgrounds simulated from the ACF or PSF of the original image without a
#   convolution of random pixel images (new functions deterministic_stamp_from_acf(),
#   random_stamp_from_acf()).
# - Small-scale background (bck2) computed BEFORE the high-frequency patterns.
# - Very extended sources (low surface brightness) detected as background excesses.
# - fill_image_holes(): holes can also be replaced by patches with the ACF of the surrounding regions.
# - Deeper source extraction (4 sigma -> 2.5 sigma, also on compact sources).
# - New output: image with all the extracted sources (compact, extended, very extended/residuals).
# - Possibility to work on cut-outs of the input image.
# - Better subtraction of sources and source residuals in the backgrounds (large and small scale).
# - Possibility to modify the scale of the background subtraction and the depth of the extraction
#   (internal parameter).
# - Possibility to add point-like sources to the simulated image.
# - Identification of the non-scientific areas of the images.
# - Minor bugs corrected.
#
# V1.0.2 --> V1.0.3
# - Images with odd sizes treated properly (high-frequency patterns were not correctly computed).
# - Rectangular images treated properly.
# - NaN and repeated pixels masked at the beginning ("non problematic" image, IMG_NP); pixels below
#   MIN_VAL or above MAX_VAL masked as problematic.
# - Image parameters (pixel scale, beam) read from the header or provided by the user.
# - Prefix added to all the created images (parameter ALL_IMG_PREFIX); only the selected images saved.
# - Parameters IMG_ELL_PATT and IMG_RAD_PATT replaced by IMG_ELL and IMG_RAD.
# - Execution time printed at the end.
# - Minor bugs corrected.
#
# V1.0.1 --> V1.0.2 (May 3 2024)
# - Corrected bug (flattening of cubes in the extraction of the radial/elliptical patterns).
#
# V1.0.0 --> V1.0.1 (May 2 2024)
# - Removed duplicated import (re) and misleading comments.
###################################################################

import time
start_time = time.time()

print('\n\n              ###################################')
print('              #         '+ Name +' '+ Version+'        #')
print('              #   '+Developer +' '+Years+'   #')
print('              ###################################\n\n')


import numpy as np
from pdb import set_trace as stop # in this way you can just write stop() to stop the program, and "c" or "continue" to continue.
import os
import sys
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clip # From V1.04 on
import matplotlib.pyplot as plt # to show plot and images
import math
import scipy.signal # for image convolution or to create a 2d Gaussian
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from astropy.convolution import Gaussian2DKernel, convolve_fft # for the simulated sources (extended)
from scipy.ndimage import binary_dilation # expand a boolean mask of a few pixels
from scipy.ndimage import label as ndi_label # connected regions (groups of injected sources)
from scipy.ndimage import uniform_filter1d # box filter (strip averages of the radial/elliptical patterns)
import cv2 #("conda install opencv")
from scipy.ndimage import zoom
from scipy.ndimage import gaussian_filter # From V1.04 on
from scipy.ndimage import distance_transform_edt # From V1.04 on
from skimage.transform import resize
import re # used to identify variable types
import collections # cache of the strip geometry (strip_average_polar())
import io, contextlib, atexit # parallel computing (REP_NPROC, par_map())
import argparse # used to pass arguments to main()
from numpy.lib.stride_tricks import sliding_window_view
import tempfile
from sep_sextractor import sim_SExtractor

def measure_sigma_random_apertures(image, psf_sigma_pix, n_apertures=5000, mask=None, aperture_factor=3.0):
    """
    Measure background sigma using random circular apertures with size based on PSF sigma.

    Parameters
    ----------
    image : 2D array
        Input image.
    psf_sigma_pix : float
        PSF sigma in pixels (e.g. FWHM / 2.355).
    n_apertures : int
        Number of random apertures to sample.
    mask : 2D bool array, optional
        True where pixels should be excluded (e.g. bright sources).
    aperture_factor : float
        Radius of aperture in units of PSF sigma (default=3.0 → radius = 3σ).

    Returns
    -------
    sigma_ap : float
        Background sigma measured with circular apertures.
    """

    ny, nx = image.shape
    radius = int(np.ceil(aperture_factor * psf_sigma_pix))  # aperture radius in pixels
    y_grid, x_grid = np.ogrid[-radius:radius+1, -radius:radius+1]
    aperture_mask = (x_grid**2 + y_grid**2) <= radius**2   # circular aperture

    fluxes = []

    for _ in range(n_apertures):
        x0 = np.random.randint(radius, nx - radius)
        y0 = np.random.randint(radius, ny - radius)

        if mask is not None and mask[y0, x0]:
            continue

        stamp = image[y0-radius:y0+radius+1, x0-radius:x0+radius+1]
        if stamp.shape != aperture_mask.shape:
            continue  # skip edges

        flux = np.sum(stamp[aperture_mask])
        fluxes.append(flux)

    if len(fluxes) == 0:
        raise ValueError("No valid apertures found — check mask or image size.")

    fluxes = np.array(fluxes)
    fluxes_clipped = sigma_clip(fluxes, sigma=3.0, maxiters=5)
    sigma_ap = np.std(fluxes_clipped)

    return sigma_ap


def mask_uniform_3x3_members(arr):
    H, W = arr.shape
    out_mask = np.zeros_like(arr, dtype=bool)

    # Create sliding 3x3 windows (shape: H-2, W-2, 3, 3)
    windows = sliding_window_view(arr, (3, 3))
    uniform_blocks = (windows == windows[:, :, 0:1, 0:1]).all(axis=(2, 3))

    # For each True block, mark its 3x3 region in the output mask
    # Vectorized marking
    for i in range(3):
        for j in range(3):
            out_mask[i:H-2+i, j:W-2+j] |= uniform_blocks

    return out_mask


def replace_with_neighbor_average(arr, target_value):
    arr = arr.copy()
    rows, cols = arr.shape

    # Identify pixels to replace
    to_replace = (arr == target_value)
    replace_coords = np.argwhere(to_replace)  # only pixels to replace

    # Neighbor relative positions (8 directions)
    neighbors = np.array([
        [-1, -1], [-1, 0], [-1, 1],
        [ 0, -1],          [ 0, 1],
        [ 1, -1], [ 1, 0], [ 1, 1]
    ])

    result = arr.copy()

    for r, c in replace_coords:
        neighbor_positions = neighbors + np.array([r, c])

        # Filter neighbors that are inside the image
        valid_mask = (
            (neighbor_positions[:,0] >= 0) & (neighbor_positions[:,0] < rows) &
            (neighbor_positions[:,1] >= 0) & (neighbor_positions[:,1] < cols)
        )
        valid_neighbors = neighbor_positions[valid_mask]

        # Filter neighbors that are NOT to be replaced themselves
        valid_neighbors = [
            (nr, nc) for nr, nc in valid_neighbors
            if arr[nr, nc] != target_value
        ]

        if valid_neighbors:
            neighbor_vals = [arr[nr, nc] for nr, nc in valid_neighbors]
            result[r, c] = np.mean(neighbor_vals)
        # else keep original value

    return result


def extract_subimage(data, header, pix_x_min, pix_x_max, pix_y_min, pix_y_max):
    # Extract s sub-image (stamp) from an input image preserving WCS information
    # on single pixels (i.e., preserving the correspondence between pixels and
    # coordinates)

    # Slice the image data
    sub_data = data[pix_y_min:pix_y_max, pix_x_min:pix_x_max]

    # Create WCS from original header
    wcs = WCS(header)

    # Adjust CRPIX to new reference pixel
    wcs.wcs.crpix[0] -= pix_x_min  # CRPIX1
    wcs.wcs.crpix[1] -= pix_y_min  # CRPIX2

    # Create new header from modified WCS
    sub_header = wcs.to_header()

    # Optionally copy over additional metadata
    for key in header:
        if key not in sub_header and key not in ['COMMENT', 'HISTORY', '', ' ']:
            sub_header[key] = header[key]

    return sub_data, sub_header


def replicate_patterns(input_image, ref_image, SCALE_LOW, SCALE_UP, Sampling=32., LOCALITY='Local', NVN=-99.):

    """
    MULTI-SCALE PATTERNS REPLICATOR:
    It simulates an input image replicating patterns at the most important scales.
    - ref_image = an image with whose patterns will be replicated 
    - input_image = an image with same shape as the ref_image but with shuffled pixels
                    (but the position of the non valid pixels must remain the same!) 
    - SCALE_LOW = Smallest scales of the patterns to be replicated [pixels]. Minimum: 1 pixel.
    - SCALE_UP  = Largest scales of the patterns to be replicated [pixels]. It defines the
                  largest box inside which the local Auto correlation function (ACF) is
                  computed. Tha ACF box is sampled with a resolution defined by the "sampling"
                  parameter.
    - Sampling  = use a multiple of 4 (Nyquist limit). Increase for higher resolution (but
                  slower run). Sampling^2 is is the number of pixels used to sample each local
                  ACF box. Local variations of the patterns smaller than this threshold will
                  not be detected and replicated.
    - LOCALITY  = set this parameter as follows:
                  'Local' --> At smaller scales, it keeps the same normalization with respect
                  to the sorrounding background, as in the reference image. Larger scales are
                  globally normalized, while malles scales are locally normalized. SLOWER algorithm
                  'Global'. It normalizes the distribution of the pixels intensities on a global
                  scale. Local variations are not considered. FASTER algorithm
    - NVN       = Value of the pixels that should not be considered in the process.
    -----------------------------------------------------------------------------------------------
    IMPORTANT NOTES:
      1) Corrupted, non valid pixels and pixels that should not be considered, must be set to NVN
         (-99. by default). This includes pixels outside the region of interest in the reference image.
      2) Larger Sampling values imply better precision on larger scales. However, at smaller scales
         larger ACF boxes imply the impossibility to measure local variations of the ACF at smaller
         scales.
    """
    if SCALE_LOW<1:SCALE_LOW=1.

    Mask_P_val=NVN
    working_ref_img=np.copy(ref_image)
    working_ref_img[ref_image==Mask_P_val] = 0. # Set NVN to 0 (but keep track of where they are located!)
    working_img=np.copy(input_image)

    ACF_sampling_box=SCALE_UP #  Initial size of the box (units of original image pixels) where the ACF is computed
    ACF_BOX_SIZE=np.min([Sampling,ACF_sampling_box]) # Size of the box where the ACF is computed (units of NEW pixels). Remains CONSTANT during the process
    New_pix_size=max([1,ACF_sampling_box/ACF_BOX_SIZE]) # ACF_BOX_SIZE x ACF_BOX_SIZE new pixels each of which made by multiple native pixels
    downsamp_fact = 1./New_pix_size # Initial downsampling factor. Original image scaled by this amount to get new pixels.
    max_downsamp_fact=np.min([1.0 , 8./(SCALE_LOW) ])# SMALLEST SCALES (not interested on scales smaller than SCALE_LOW/4 (Nyquist sampling))

    sim1=0.
    Shape_img=np.array(np.shape(ref_image)) # Shape of the original background image

    PATTERN_MIN_SCALE=8. # remove patterns smaller than this scale (IMPORTANT: pixels in the downsampled image!)
    #--------------------------------------
    # Locality:
    # - 'Local'. At smaller scales, it keeps the same normalization with respect to the sorrounding
    #            background, as in the original image. Larger scales are globally normalized. Smaller
    #            scales are locally normalized. SLOWER
    # - 'Global'. It normalizes the distribution of the pixels intensities on a global scale. FASTER
    #--------------------------------------
    while downsamp_fact <= max_downsamp_fact:
    # while downsamp_fact <= np.max([1.0,max_downsamp_fact]):

      # 1) FFT on original bck. Select scale of the patterns (starting from largest ones)
      # --------------------------------------------------
      # Compute patterns at the smallest frequencies considered here (large scales)
      Pattern_scale1 = New_pix_size*8. # 1/4 is the Nyquist sampling limit--> i.e., patterns must be sampled by at least 4 pixels
      # High frequencies
      working_ref_img_HF=get_hf_patterns(working_ref_img,Pattern_scale1, show_imgs=False)
      # re-mask masked values
      working_ref_img_HF[ref_image==Mask_P_val] = 0.
      # Working frequencies
      working_ref_img_WF=working_ref_img-working_ref_img_HF
      # re-mask masked values
      working_ref_img_WF[ref_image==Mask_P_val] = 0.
      # --------------------------------------------------

      # 2) Zoom out (undersample) tmp bck image for faster computation
      # The method based on the "scipy.ndimage.zoom" function uses the (spline-interpolated)
      # average of the pixels in each block. Here It doesn't work properly, because it
      # does not retain zero values as needed for the successive computations. If used,
      # order=0 must be set.
      # This method is based on skimage.transform.rescale

      mask = (working_ref_img_WF == 0)  # Create a mask for zero values


      # Method 1 - ~10 times faster than rescale
      downsamp_bck1 = zoom(working_ref_img_WF, downsamp_fact,order=0)
      # Zoom the mask and reapply it (plus, it sets all values above 0.5 to 1 and to 0 the others)
      zoomed_mask = zoom(mask.astype(float), downsamp_fact,order=0 ) > 0.5
      downsamp_bck1[zoomed_mask] = 0.


      # --------------------------------------------------
      # 3) Zoom out (undersample) random pixel image (to be faster, simply select a small portion of the entire image)
      # Get the dimensions of the downsampled bck:
      ds_bck_height, ds_bck_width = downsamp_bck1.shape
      # Cut out a stamp from the stochastic pixel-by-pixel distrib. Must have the same size of the downsampled bck image
      downsamp_working_img= working_img[0:ds_bck_height,0:ds_bck_width]
      # --------------------------------------------------
      # 4) Convolve with downsampled background ACF

      downsamp_sim1=replicate_image_ACF(downsamp_bck1,box_size=ACF_BOX_SIZE,norm_blocks=LOCALITY,shrink_factor=1.0, exclude_val=0.)
      HFP_downsamp_sim1=get_hf_patterns(downsamp_sim1,np.round(ACF_BOX_SIZE/4.), show_imgs=False)
      downsamp_sim1=downsamp_sim1-HFP_downsamp_sim1

      # --------------------------------------------------
      # 5 Remove high frequency residual patterns due to local convolution
      # Compute and Remove high frequency patterns from simulated background , i.e. the boxy shapes
      # that appear due to small scale used in convolve_local_ACF()
      #      if New_pix_size>=PATTERN_MIN_SCALE:
      HFP_sim=get_hf_patterns(downsamp_sim1,PATTERN_MIN_SCALE, show_imgs=False)
      downsamp_sim1=downsamp_sim1-HFP_sim 
      # --------------------------------------------------
      # 7) Normalize the two distributions (RENORMALIZATION)
      # re-mask values that should be masked
      downsamp_sim1[downsamp_bck1==0.]=0. # REF:downsamp_working_img
      downsamp_sim1=normalize_distribution2(downsamp_sim1,downsamp_bck1, perc1=16, perc2=84, precision=200, exclude_val=0., stepness=0.5)
      # --------------------------------------------------
      # 6) Zoom in (Upsample) the background image just created to the original size
      simx = resize(downsamp_sim1, (Shape_img[0], Shape_img[1]), anti_aliasing=True)
      #----------------------------------------------------------------

      #----------------------------------------------------------------

      # ACF_BOX_SIZE = ACF_BOX_SIZE/2. # DON'T DO IT! DO NOT DIVIDE BY 2. IT MUST BE CONSTANT, as it is in units of new pixels.
      if (downsamp_fact<0.10*max_downsamp_fact and downsamp_fact*2.>max_downsamp_fact): # 10% max residual
          fct=max_downsamp_fact/downsamp_fact
          downsamp_fact = max_downsamp_fact
          New_pix_size = New_pix_size/fct
      else:
          downsamp_fact = downsamp_fact*2.
          New_pix_size = New_pix_size/2.

      sim1=sim1+simx
      # Remove lowest (working) frequecies from tmp bck, before proceding with next cycle
      working_ref_img=working_ref_img-working_ref_img_WF


    return sim1


def find_repeated_floats(arr, Nmin=2):
  """
  This function identifies repeated float numbers in a NumPy array, considering a minimum repetition count (Nmin).

  Args:
      arr: A NumPy array of floats.
      Nmin (int, optional): The minimum number of times a value needs to be repeated to be considered (default 2).

  Returns:
      A tuple containing two elements:
          1. A list of unique floats that appear more than Nmin times in the array.
          2. A list of counts corresponding to the repeated values (same order).
  """
  # Count the occurrences of each unique float in the array
  unique, counts = np.unique(arr, return_counts=True)

  # Identify repeated values based on Nmin threshold
  repeated_mask = counts > Nmin
  repeated_floats = unique[repeated_mask]
  # Corresponding counts for the repeated values
  repeated_counts = counts[repeated_mask]

  return repeated_floats, repeated_counts


def apply_reference_values(input_image, reference_image, target_values, output_values, nan_replacement=np.nan, min_val=None, max_val=None, min_val_replacement=None, max_val_replacement=None):
    """
    Modifies pixels in an input image based on a reference image and specified values.

    This function takes four NumPy arrays and two parameters as input (see docstring above for details).

    It utilizes multiple NumPy where operations for precise value selection.

    Args:
        input_image (numpy.ndarray): The input image to be modified (outputed as output_image)
        reference_image (numpy.ndarray): The reference image of the same size as the input image, where the pixel values are checked.
        target_values (list): A list of values to identify in the reference image.
        output_values (list): A list of values to assign to the corresponding pixels in the input image (outputed as output_image).
        nan_replacement (any, optional): NaNs found in the reference image will be set to this value in the output Defaults is np.nan. None (no replacement option is also available)
        min_val= reference image pixels below this threshold, are set to "min_val_replacement" in the output image. Default is None (no replacement)
        max_val= reference image pixels above this threshold, are set to "max_val_replacement" in the output image. Default is None (no replacement)
        min_val_replacement: The value to replace pixels below this minimum value in the output image. Default is None (no replacement). This parameter has no effect if min_val is set to None
        max_val_replacement: The value to replace pixels above this maximum value in the output image. Default is None (no replacement). This parameter has no effect if max_val is set to None
    
    Raises:
        ValueError: If the lengths of target_values and output_values do not match.
    """

    if len(target_values) != len(output_values):
        raise ValueError("target_values and output_values must have the same length")

    # Create individual masks for each target value
    masks = [np.where(reference_image == value, True, False) for value in target_values]

    # Initialize an empty output image
    output_image = input_image.copy()

    # Apply each mask and assign corresponding output value
    for i, mask in enumerate(masks):
        output_image[mask] = output_values[i]

    # NaN replacement
    if nan_replacement!=None:
        output_image[np.isnan(reference_image)]=nan_replacement

    # Below minimum values:
    if min_val!=None:
        output_image[reference_image<min_val]=min_val_replacement

    # Above maximum values:
    if max_val!=None:
        output_image[reference_image>max_val]=max_val_replacement

    return output_image

def source_like_regions(img, candidates, other_bad, fwhm_pix_min, fwhm_pix_max):
    """
    Connected regions (8-connectivity) of the boolean map `candidates` (e.g. the
    pixels above MAX_VAL) that look like the core of a real source seen through the beam.
    Used to avoid masking the cores of bright sources with MAX_VAL, while still masking the
    problematic pixels (artefacts) above the same threshold.
    A region is source-like when BOTH conditions hold:
     - smooth: the 4 pixels adjacent to its peak are inside the frame, not problematic
       (other_bad=False) and >= 0.5*r^2*peak, where r=exp(-4ln2/FWHM_min^2) is the value at
       1 pixel from the centre of a point source (beam profile; r^2 allows for a peak that is
       not centred on the pixel, 0.5 for the noise). Isolated spikes fail this condition;
     - far from the problematic pixels: all its pixels are farther than 1 beam (FWHM_max)
       from any pixel with other_bad=True (NaN, repeated values, below MIN_VAL, outside the
       science area) and from the frame edge. Transitions/ringing next to bad strips and
       spikes on the border of the science area fail this condition.
    (L24 full image, MAX_VAL=40: 169 regions above threshold, 22 source-like = all the cores
    of real sources, all the others adjacent to strips below MIN_VAL or to the border.)
    Returns: boolean map (True on the pixels of the source-like regions), N regions, N kept.
    """
    from scipy.ndimage import label as _label, distance_transform_edt as _edt
    from scipy.ndimage import maximum_position as _maxpos, minimum as _minimum
    keep = np.zeros(img.shape, dtype=bool)
    candidates = candidates & ~other_bad
    if not np.any(candidates):
        return keep, 0, 0
    lab, n = _label(candidates, structure=np.ones((3, 3)))
    idx = np.arange(1, n + 1)
    # distance from the problematic pixels (frame edge included)
    dist = _edt(np.pad(~other_bad, 1, constant_values=False))[1:-1, 1:-1]
    dmin = np.atleast_1d(_minimum(dist, lab, idx))
    peaks = _maxpos(np.where(candidates, img, -np.inf), lab, idx)
    r_beam = np.exp(-4. * np.log(2.) / max(fwhm_pix_min, 1e-3) ** 2)
    min_ratio = 0.5 * r_beam ** 2
    H, W = img.shape
    ok = np.zeros(n + 1, dtype=bool)
    for i, (y, x) in enumerate(peaks):
        y, x = int(y), int(x)
        pk = img[y, x]
        smooth = True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < H and 0 <= xx < W) or other_bad[yy, xx] or not (img[yy, xx] >= min_ratio * pk):
                smooth = False
                break
        ok[i + 1] = smooth and (dmin[i] > fwhm_pix_max)
    keep = ok[lab] & candidates
    return keep, n, int(np.sum(ok))

def get_type_and_convert(value):
    # Check if an input variable is an integer, float, boolean or a string
    # and returns it in the correct format
    #
    # Check if the value is an integer
    if re.match(r'^[-+]?[0-9]+$', value):
        return int(value)
    # Check if the value is a float
    elif re.match(r'^[-+]?[0-9]*\.[0-9]+$', value):
        return float(value)
    # Check if the value is a boolean True
    elif value.lower() == 'true':
        return True
    # Check if the value is a boolean False
    elif value.lower() == 'false':
        return False
    # Check if the value is None
    elif value.lower() == 'none':
        return None
    # Otherwise, it's likely a string   
    else:
        return value


def get_param_value(PARAMS, VALUES, param_name):
    # inputs:
    # PARAMS --> list of parameters in a string format
    # VALUES --> values for each parameter in PARAMS
    # param_name --> parameter for which we want to get the value (string)
    # convert --> if True (default), the parameter is automatically recognized
    #             and converted to float, integer, boolean or string 
    idx1=np.where(PARAMS==param_name)
    idx1=idx1[0][0]
    PARAMETER=get_type_and_convert(VALUES[idx1])
    return PARAMETER

class Readcol(object):
    ##################################################################################
    # Read specified columns in an ascii file and returns them in the specified format
    # Example of use:
    # cat=Readcol(path0+'fin_F160.cat','f,f,x,x,x,a20',i,skipline=17,skipcol=7)
    # X=cat.col(0)# will be a float numpy array
    # Y=cat.col(1) # will be a float numpy array
    # Z=cat.col(2) # will be a string numpy array
    # K=cat.col(3) # will be an integer numpy array
    # # Note that the first 17 lines (skipline) and the first 7 columns (skipcol) 
    # # are not considered. For the columns skipped using "skipcol", the format should
    # # not be specified. For the other columns, the user can specify if the format 
    # # should be float (f), integer (i), or a string (a). The maximum lenght of the  
    # # strings to be read  should also be specified using the string_length keyword. 
    # # By default, string columns are considered 30 characters long.
    # # The indexes "n" of the output columns, used in col(n), start from 0 and do not 
    # # consider skipped columns (skipcol or 'x').
    ##################################################################################
    def __init__(self, filename, form,skipline=0, skipcol=0, sep='default', skip_sym='#', string_length=30 ):
        self.filename=filename # string containing path+filename
        self.form=form         # format of the elements in the columns. Example:
                               # 'f,f,f,x,a,i' --> first three columns (after the 
                               # skipped ones, specified using skipcol) will be
                               # returned as float, third column is jumped, fourth 
                               # column is returned as a character, fifth as an integer.   
        self.skipline=skipline # number of lines to skip (optional, default=0)
        self.skipcol=skipcol   # number of clumns to skip (optional, default=0)
        self.sep=sep           # Separator. Default are spaces. Other options 
                               # are ',' '\t' (tab). It accepts all the options
                               # allowed in string.split()
        self.skip_sym=skip_sym # skip all lines beginning with the character specified.
                               # Default is lines starting with "#". Void lines are always 
                               # skipped

        if os.path.isfile(filename)==0:
            print ('File '+ filename +' not found')
        if os.path.isfile(filename)==True:
            FILE=open(filename,'r')
            ALL_COL_STR=FILE.readlines()
            FILE.close()
            FORMAT=np.array(form.split(',')) # Must be converted otherwise it doesn't work
            ncol=len(FORMAT[FORMAT != 'x'])  # Number of output columns 
            out_format=['' for x in range(ncol)]   # Format of output columns
            out_format=np.array(out_format, str) # numpy array of strings
            nlines=len(ALL_COL_STR)-skipline # Number of output lines 
            space_string = " " * string_length
            all_col=[[space_string for x in range(ncol)] for x in range(nlines)]
            all_col=np.array(all_col, str) # numpy array of strings
            CN=skipcol # Input Column Number (also 'x' considered here)
            RCN=0      # Real (output) Column Number (no 'x')
            while CN < len(FORMAT)+skipcol:
                if FORMAT[CN-skipcol]!='x':
                    LN=skipline # Input line Number
                    RLN=0       # Real (output) line Number (no 'x')
                    while LN < len(ALL_COL_STR):
                        line=ALL_COL_STR[LN]
                        if line != '\n':
                            # Read line if it doesn't start with the skip symbol
                            if line.split()[0][0] not in self.skip_sym:
                                if self.sep=='default':
                                    linesplit = line.split()
                                if self.sep!='default':
                                    linesplit = line.split(self.sep)
                                #--------------------------------
                                if CN<=np.size(linesplit)-1:
                                    all_col[RLN,RCN]=linesplit[CN]
                                if CN>np.size(linesplit)-1:
                                    all_col[RLN,RCN]=' '
                                #--------------------------------
                                RLN=RLN+1
                        LN=LN+1


                    out_format[RCN]=FORMAT[CN-skipcol]
                    RCN=RCN+1
                CN=CN+1
        self.out_format=out_format
        self.all_col=all_col
        self.nline=RLN
    def col(self,coln):
        ###################################################
        # "coln" corresponds to the column number on the ascii
        # file (start from 0) minus "skipcol", minus the number
        # of "x" indicated in the input format string "form"  
        ###################################################
        if self.out_format[coln].lower()=='a':
            OUTCOL=np.array(self.all_col[:self.nline,coln], str)
        if self.out_format[coln].lower()=='i':
            OUTCOL=np.array(self.all_col[:self.nline,coln], int)
        if self.out_format[coln].lower()=='f':
            OUTCOL=np.array(self.all_col[:self.nline,coln], float)
        return OUTCOL

def GET_LOCAL_ACF(image_block, mask_block, shrink_factor=1.0):

    # mask block must be set to 1 where valid pixels are located and to 0 where non valid pixels are located
    LOCAL_ACF=image_block
    LOCAL_BIAS=mask_block


    # Subtract bias (local background):
    LOCAL_ACF[LOCAL_ACF!=0.]=LOCAL_ACF[LOCAL_ACF!=0.]-np.mean(LOCAL_ACF[LOCAL_ACF!=0.]) 
    # Compute local ACF
    LOCAL_ACF = scipy.signal.fftconvolve(LOCAL_ACF, np.flip(LOCAL_ACF), mode='same')
    LOCAL_BIAS= scipy.signal.fftconvolve(LOCAL_BIAS, np.flip(LOCAL_BIAS), mode='same')

    #--------------------------------------

    # Remove bias due to pixels set to 0.
    LOCAL_BIAS=LOCAL_BIAS/np.max(LOCAL_BIAS) # Normalize BIAS to 1
    LOCAL_BIAS[LOCAL_BIAS<=0.05]=0.05 # replace small values to prevent noise "explosion" for BIAS<<
    LOCAL_ACF[LOCAL_BIAS!=0.]=LOCAL_ACF[LOCAL_BIAS!=0.]/LOCAL_BIAS[LOCAL_BIAS!=0.]


    #+++++++++++++++++++++++++++++++++++++++++
    LOCAL_ACF = zoom(LOCAL_ACF, shrink_factor)
    #+++++++++++++++++++++++++++++++++++++++++

    return LOCAL_ACF


def replicate_image_ACF(ref_image_in, box_size=32, norm_blocks="Global", shrink_factor=1.0, exclude_val=None):

    """
    It returns an image with same size as the reference image given
    in input and characterized the same Auto-Correlation Function (ACF).
    The ACF is computed on a local scale,
    by dividing the image in boxes whose size (in pixels)
    is set by the user using the "box_size" parameter.
    The function Returns the input image convolved as described
    - If norm_blocks is set to None or 'No', boxes are not normalized 
      after the convolution process
    - If norm_blocks is set to "Global" (default), the distribution
      of the pixel values inside the boxes are normalized to the same 
      (percentile-based) stdv and median values measured in the
      overall ref_image. 
    - If norm_blocks is set to "Local", the distribution of the 
      pixel values inside the boxes are normalized to the same 
      (percentile-based) stdv and median measured in the same box
      of the reference image
    
    Setting shrink_factor, the ACF can be shrinked 
    (from scipy.ndimage import zoom) to reach
    the desired granularity of the final image
     - Set "exclude_val" to the value(s) that should not be
    included in the computation (such as extreme values that
    should not be included or repeated non valid values like
    -99 or 0). For example: exclude_val=(0,-99).
    NaN values are automatically excluded.
    - "algorithm" can be used to select the algorithm to be used
     for computing the autocorrelation function. It can be
     "CORR", for scipy.signal.correlate2d(), that is more precise
     but slower, or "FFTC", based on  "scipy.signal.fftconvolve",
     that is faster but less precise in some cases.
     FFTC might introduce slight edge effects,
    - if Return_AVERAGE_ACF is set to True (Default is False), an
    average ACF is returned as a second output

    """


    ref_image=np.copy(ref_image_in)    
    ref_mask =np.copy(ref_image_in)
    ref_mask[:,:]=1

    NVN=0
    # Set all the NaN and all the other values to be excluded to 0.
    # In this way the autocorrelation function will simply ignore them
    ref_image[np.isnan(ref_image)]=NVN
    for i in range(np.size(exclude_val)):
      if np.size(exclude_val)==1:
        ref_image[ref_image==exclude_val]=NVN
      if np.size(exclude_val)>1:
        ref_image[ref_image==exclude_val[i]]=NVN

    ref_mask[ref_image==NVN]=0.

    if norm_blocks == "Global":
        Global_ref_stdv=(np.percentile(ref_image[ref_image!=NVN],[84]) - np.percentile(ref_image[ref_image!=NVN],[16])) /2.
        Global_ref_med=np.percentile(ref_image[ref_image!=NVN],[50])

    # Create temporary working images
    tmp_img=np.copy(ref_image)
    tmp_img[:,:]=0.
    tmp_img_shy=np.copy(tmp_img)
    tmp_img_shx=np.copy(tmp_img)
    tmp_img_shxy=np.copy(tmp_img)
    map_weights_y=np.copy(tmp_img)
    map_weights_x=np.copy(tmp_img)
    x_strip=np.copy(tmp_img[0,:]) # o ne-dimensional weights (along x)
    y_strip=np.copy(tmp_img[:,0]) # one-dimensional weights (along y)

    # Get image dimensions
    img_height, img_width = ref_image.shape[0:2]

    # Number of sectors along each axis
    N_SECT_axis = round(img_width/box_size)

    # Actual size of the blocks in pixels
    SECT_Npix_x = round(img_width / N_SECT_axis)
    SECT_Npix_y = round(img_height / N_SECT_axis)

    # shifts along x and y
    shift_x = round(0.5*img_width / N_SECT_axis)
    shift_y = round(0.5*img_height / N_SECT_axis)

    # Define triangular function (0-to-1) for the 
    # amplitude of the weights
    amp=1.0
    # period
    per_x=SECT_Npix_x # Triangular Period along x 
    per_y=SECT_Npix_y # Triangular Period along y 
    indices_x = np.arange(len(x_strip))
    indices_y = np.arange(len(y_strip))
    x_strip=1.0 - np.abs((indices_x % per_x) - per_x/2)
    x_strip=x_strip-np.min(x_strip)
    x_strip=amp*x_strip/np.max(x_strip)
    y_strip=1.0 - np.abs((indices_y % per_y) - per_y/2)
    y_strip=y_strip-np.min(y_strip)
    y_strip=amp*y_strip/np.max(y_strip)

    # Compute weighting maps
    map_weights_x[:,:]=x_strip
    # set x extremes to 1 (image borders must be kept into account)
    map_weights_x[:,0:per_x//2]=amp # to keep the borders into account
    map_weights_x[:,(img_width-1)-per_x//2 : img_width] = amp

    map_weights_y.T[:,:]=y_strip # WARNING: must be transposed (.T), to fill it with the 1D strip!
    # set y extremes to 1 (image borders must be kept into account)
    map_weights_y[0:per_y//2 , :]=amp # to keep the borders into account
    map_weights_y[(img_height-1)-per_y//2 : img_height , :] = amp


    pix_start_y = 0
    pix_stop_y = SECT_Npix_y
    borrow_y=0
    additive_pix_y=0
    additive_pix_y_tot=0
    cnt=0

    for i in range(N_SECT_axis):

        pix_start_x = 0
        pix_stop_x = SECT_Npix_x
        borrow_x=0
        additive_pix_x=0
        additive_pix_x_tot=0
        for j in range(N_SECT_axis):

            LOCAL_ACF=ref_image[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x] # Initialize with the image itself
            LOCAL_BIAS=ref_mask[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]

            N_valid_pix=np.size(LOCAL_ACF[LOCAL_ACF!=0]) # Keep this form. "N_valid_pix" is needed (and can't be computed) below.
            if N_valid_pix>0:
              LOCAL_ACF=GET_LOCAL_ACF(LOCAL_ACF,LOCAL_BIAS, shrink_factor=shrink_factor)


            # Compute local ACF + shift y
            if (pix_start_y+shift_y < img_height and pix_stop_y+shift_y <= img_height):
              LOCAL_ACF_shy = ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x] # Initialize with the image itself
              LOCAL_BIAS_shy = ref_mask[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]
              if np.size(LOCAL_ACF_shy[LOCAL_ACF_shy!=0])>0:
                LOCAL_ACF_shy=GET_LOCAL_ACF(LOCAL_ACF_shy,LOCAL_BIAS_shy, shrink_factor=shrink_factor)

            # Compute local ACF + shift x
            if (pix_start_x+shift_x < img_width and pix_stop_x+shift_x <= img_width):
              LOCAL_ACF_shx =ref_image[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x] # Initialize with the image itself
              LOCAL_BIAS_shx =ref_mask[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]
              if np.size(LOCAL_ACF_shx[LOCAL_ACF_shx!=0])>0:
                LOCAL_ACF_shx=GET_LOCAL_ACF(LOCAL_ACF_shx,LOCAL_BIAS_shx, shrink_factor=shrink_factor)

            # Compute local ACF + shift x &  + shift y
            if (pix_start_y+shift_y < img_height and pix_stop_y+shift_y <= img_height and pix_start_x+shift_x < img_width and pix_stop_x+shift_x <= img_width):
              LOCAL_ACF_shxy = ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x] # Initialize with the image itself
              LOCAL_BIAS_shxy = ref_mask[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]
              if np.size(LOCAL_ACF_shxy[LOCAL_ACF_shxy!=0])>0:
                LOCAL_ACF_shxy=GET_LOCAL_ACF(LOCAL_ACF_shxy,LOCAL_BIAS_shxy, shrink_factor=shrink_factor)


            # Convolve img with local ACF (mode=same to obtain the same image size)
            #----------------------------------------------------------------------
            #
            # SAME POSITION ############################################    


            tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x] = random_stamp_from_acf(LOCAL_ACF,ref_image[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x].shape)


            # -- Normalization
            if (norm_blocks!='No' and norm_blocks!=None):
                block_img=tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]
                if np.size(np.unique(block_img[block_img!=NVN]))>=3:
                    Local_img_stdv=(np.percentile(block_img[block_img!=NVN],[84]) - np.percentile(block_img[block_img!=NVN],[16])) /2.
                else:
                    Local_img_stdv=[0]

                if (norm_blocks=='Local' and Local_img_stdv[0]!=0):
                    block_ref=ref_image[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]
                    if np.size(np.unique(block_ref[block_ref!=NVN]))>=3:
                        Local_ref_stdv=(np.percentile(block_ref[block_ref!=NVN],[84]) - np.percentile(block_ref[block_ref!=NVN],[16])) /2.
                        tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]=(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]/Local_img_stdv)*Local_ref_stdv

                        tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]=(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]-np.percentile(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x][tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x] != NVN],[50]))+np.percentile(block_ref[block_ref!=NVN],[50])
                        # added end
                    else:
                        Local_ref_stdv=[0]

                if (norm_blocks=='Global' and Local_img_stdv[0]!=0):
                    tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]=(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]/Local_img_stdv)*Global_ref_stdv
                    tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]=(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]-np.percentile(tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x][tmp_img[pix_start_y:pix_stop_y, pix_start_x:pix_stop_x]!=NVN],[50]))+Global_ref_med
                    # added end


            # POSITION + shift y ############################################
            if (pix_start_y+shift_y < img_height and pix_stop_y+shift_y <= img_height):

                tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x] = random_stamp_from_acf(LOCAL_ACF_shy,ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x].shape)

                # -- Normalization
                if (norm_blocks!='No' and norm_blocks!=None):
                    block_img_shy=tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]
                    if np.size(np.unique(block_img_shy[block_img_shy!=NVN]))>=3:
                        Local_img_stdv_shy=(np.percentile(block_img_shy[block_img_shy!=NVN],[84]) - np.percentile(block_img_shy[block_img_shy!=NVN],[16])) /2.
                    else:
                        Local_img_stdv_shy=[0]

                    if (norm_blocks=='Local' and Local_img_stdv_shy[0]!=0):
                        block_ref_shy=ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]
                        if np.size(np.unique(block_ref_shy[block_ref_shy!=NVN]))>=3:
                            Local_ref_stdv_shy=(np.percentile(block_ref_shy[block_ref_shy!=NVN],[84]) - np.percentile(block_ref_shy[block_ref_shy!=NVN],[16])) /2.
                            tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]=(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]/Local_img_stdv_shy)*Local_ref_stdv_shy
                            tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]=(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]-np.percentile(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x][tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]!=NVN],[50]))+np.percentile(block_ref_shy[block_ref_shy!=NVN],[50])
                            # added end
                        else:
                            Local_ref_stdv_shy=[0]

                    if (norm_blocks=='Global' and Local_img_stdv_shy[0]!=0):
                      tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]=(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]/Local_img_stdv_shy)*Global_ref_stdv
                      tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]=(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]-np.percentile(tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x][tmp_img_shy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x:pix_stop_x]!=NVN],[50]))+Global_ref_med
                    # added end


            # POSITION + shift x ############################################
            if (pix_start_x+shift_x < img_width and pix_stop_x+shift_x <= img_width):


                tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x] = random_stamp_from_acf(LOCAL_ACF_shx,ref_image[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x].shape)

                # -- Normalization
                if (norm_blocks!='No' and norm_blocks!=None):
                    block_img_shx=tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]
                    if np.size(np.unique(block_img_shx[block_img_shx!=NVN]))>=3:
                        Local_img_stdv_shx=(np.percentile(block_img_shx[block_img_shx!=NVN],[84]) - np.percentile(block_img_shx[block_img_shx!=NVN],[16])) /2.
                    else:
                        Local_img_stdv_shx=[0]

                    if (norm_blocks=='Local' and Local_img_stdv_shx[0]!=0):
                        block_ref_shx=ref_image[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]
                        if np.size(np.unique(block_ref_shx[block_ref_shx!=NVN]))>=3:
                            Local_ref_stdv_shx=(np.percentile(block_ref_shx[block_ref_shx!=NVN],[84]) - np.percentile(block_ref_shx[block_ref_shx!=NVN],[16])) /2.
                            tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]/Local_img_stdv_shx)*Local_ref_stdv_shx
                            tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]-np.percentile(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x][tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]!=NVN],[50]))+np.percentile(block_ref_shx[block_ref_shx!=NVN],[50])
                            # added end
                        else:
                            Local_ref_stdv_shx=[0]

                    if (norm_blocks=='Global' and Local_img_stdv_shx[0]!=0):
                        tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]/Local_img_stdv_shx)*Global_ref_stdv
                        tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]-np.percentile(tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x][tmp_img_shx[pix_start_y:pix_stop_y, pix_start_x+shift_x:pix_stop_x+shift_x]!=NVN],[50]))+Global_ref_med
                        # added end

            # POSITION + shift x + shift y ############################################
            if (pix_start_y+shift_y < img_height and pix_stop_y+shift_y <= img_height and pix_start_x+shift_x < img_width and pix_stop_x+shift_x <= img_width):
                tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x] = random_stamp_from_acf(LOCAL_ACF_shxy,ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x].shape)

                # -- Normalization
                if (norm_blocks!='No' and norm_blocks!=None):
                    block_img_shxy=tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]
                    if np.size(np.unique(block_img_shxy[block_img_shxy!=NVN]))>=3:
                        Local_img_stdv_shxy=(np.percentile(block_img_shxy[block_img_shxy!=NVN],[84]) - np.percentile(block_img_shxy[block_img_shxy!=NVN],[16])) /2.
                    else:
                        Local_img_stdv_shxy=[0]

                    if (norm_blocks=='Local' and Local_img_stdv_shxy[0]!=0):
                        block_ref_shxy=ref_image[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]
                        if np.size(np.unique(block_ref_shxy[block_ref_shxy!=NVN]))>=3:
                            Local_ref_stdv_shxy=(np.percentile(block_ref_shxy[block_ref_shxy!=NVN],[84]) - np.percentile(block_ref_shxy[block_ref_shxy!=NVN],[16])) /2.
                            tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]/Local_img_stdv_shxy)*Local_ref_stdv_shxy
                            tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]-np.percentile(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x][tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]!=NVN],[50]))+np.percentile(block_ref_shxy[block_ref_shxy!=NVN],[50])
                            # added end
                        else:
                            Local_ref_stdv_shxy=[0]

                    if (norm_blocks=='Global' and Local_img_stdv_shxy[0]!=0):
                        tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]/Local_img_stdv_shxy)*Global_ref_stdv
                        tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]=(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]-np.percentile(tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x][tmp_img_shxy[pix_start_y+shift_y:pix_stop_y+shift_y, pix_start_x+shift_x:pix_stop_x+shift_x]!=NVN],[50]))+Global_ref_med
                        # added end


            # When the approximate size of the boxes does not perfectly fit the image size...
            # ...along x
            borrow_x=(j+1)*(img_width/N_SECT_axis - round(img_width/N_SECT_axis)) - additive_pix_x_tot
            additive_pix_x=round(borrow_x - int(borrow_x))
            additive_pix_x_tot=additive_pix_x_tot+additive_pix_x
            pix_start_x = pix_stop_x
            pix_stop_x = pix_stop_x + SECT_Npix_x + additive_pix_x

        # When the approximate size of the boxes does not perfectly fit the image size...
        # ...along y
        borrow_y=(i+1)*(img_height/N_SECT_axis - round(img_height/N_SECT_axis)) - additive_pix_y_tot
        additive_pix_y=round(borrow_y - int(borrow_y))
        additive_pix_y_tot=additive_pix_y_tot+additive_pix_y
        pix_start_y = pix_stop_y
        pix_stop_y = pix_stop_y + SECT_Npix_y + additive_pix_y


    # COMPUTE MERGED IMAGE  -----------------------------------------------
    tmp_x=tmp_img*map_weights_x + tmp_img_shx*(amp-map_weights_x)
    tmp_y=tmp_img*map_weights_y + tmp_img_shy*(amp-map_weights_y)
    tmp_xy=tmp_img_shxy*(amp-map_weights_x)*(amp-map_weights_y)
    output_image=tmp_x*map_weights_y + tmp_y*map_weights_x + tmp_xy*2


    # FLAT FIELDING -------------------------------------------------------
    # IMPORTANT NOTE: the same weights used above, for computing the merged 
    #                 image, must be used using the same order

    Flat_img_ref=np.copy(map_weights_x) 
    Flat_img_ref[:]=1.
    Flat_img=np.copy(Flat_img_ref)
    Flat_img[tmp_img==0]=0.
    Flat_img_shx=np.copy(Flat_img_ref)
    Flat_img_shy=np.copy(Flat_img_ref)
    Flat_img_shxy=np.copy(Flat_img_ref)
    Flat_img_shx[tmp_img_shx==0]=0.
    Flat_img_shy[tmp_img_shy==0]=0.
    Flat_img_shxy[tmp_img_shxy==0]=0.

    Flat_tmp_x=Flat_img*map_weights_x+Flat_img_shx*(amp-map_weights_x)
    Flat_tmp_y=Flat_img*map_weights_y+Flat_img_shy*(amp-map_weights_y)
    Flat_tmp_xy=Flat_img_shxy*(amp-map_weights_x)*(amp-map_weights_y)

    Flat_main=Flat_tmp_x*map_weights_y+Flat_tmp_y*map_weights_x+Flat_tmp_xy*2

    output_image[output_image!=0]=output_image[output_image!=0]/Flat_main[output_image!=0]

    return output_image#*0.5


_STRIP_GEOM = collections.OrderedDict()
_STRIP_GEOM_MAX = 6


def _strip_geometry(shape, center, axes_ratio, pa_deg, half_rho, half_arc, rmax, drho, darc, chunk_cells):
    """Geometry of strip_average_polar() (elliptical coordinates of the pixels, bins of the
    (rho, u) grid, box widths along u per row, groups of rows with the same width), kept for the last
    _STRIP_GEOM_MAX geometries: the isolation of the patterns
    around a source calls the strip averages ~40 times per kind of pattern with the same geometry (4
    averages x 2 iterations x the image and 4 noise copies)."""
    key = (tuple(shape), float(center[0]), float(center[1]), float(axes_ratio), float(pa_deg), float(half_rho), float(half_arc),
           None if rmax is None else float(rmax), float(drho), float(darc), int(chunk_cells))
    g = _STRIP_GEOM.get(key)
    if g is not None:
        _STRIP_GEOM.move_to_end(key)
        return g
    cx, cy = center
    yy, xx = np.indices(shape, dtype=float)
    dx, dy = xx - cx, yy - cy
    ang = np.deg2rad(pa_deg + 90.)
    xr = dx * np.cos(ang) + dy * np.sin(ang)
    yr = -dx * np.sin(ang) + dy * np.cos(ang)
    q = float(axes_ratio)
    rho = np.hypot(xr / q, yr)
    phi = np.mod(np.arctan2(yr, xr / q), 2. * np.pi)
    ph = np.linspace(0., 2. * np.pi, 4097)
    dsd = np.sqrt((q * np.sin(ph)) ** 2 + np.cos(ph) ** 2)
    S = np.concatenate([[0.], np.cumsum(0.5 * (dsd[1:] + dsd[:-1]) * np.diff(ph))])
    P = S[-1]
    u = np.interp(phi, ph, S) / P
    inside = np.ones(shape, dtype=bool) if rmax is None else (rho <= rmax)
    g = dict(inside=inside)
    if np.any(inside):
        rho_max = rho[inside].max()
        Nr = int(np.ceil(rho_max / drho)) + 2
        Nu = max(16, int(np.ceil(P * rho_max / darc)))
        k = np.rint(rho / drho).astype(np.int64)
        j = np.floor(u * Nu).astype(np.int64) % Nu
        circ = np.maximum(np.arange(Nr) * drho, 0.5 * drho) * P
        W = np.floor(half_arc * Nu / circ + 0.5).astype(np.int64)
        full = (2 * W + 1) >= Nu
        rows = np.where(~full)[0]
        step = max(1, chunk_cells // (3 * Nu + 1))
        groups = []
        for w in np.unique(W[rows]):
            rw = rows[W[rows] == w]
            for r0 in range(0, rw.size, step):
                groups.append((int(w), rw[r0:r0 + step]))
        g.update(Nr=Nr, Nu=Nu, k=k, j=j, idx=k * Nu + j, full=full, any_full=bool(np.any(full)), groups=groups)
    _STRIP_GEOM[key] = g
    while len(_STRIP_GEOM) > _STRIP_GEOM_MAX:
        _STRIP_GEOM.popitem(last=False)
    return g


def _filt_u_fast(A, g):
    """Periodic box sums along u (row half widths W) of strip_average_polar(): cumulative sums of
    [0, A, A, A] and their differences, read by slices on groups of rows with the same width, without the
    part of the third copy that is never read."""
    Nu = g['Nu']
    R = np.empty_like(A)
    if g['any_full']:
        R[g['full']] = A[g['full']].sum(axis=1, keepdims=True)
    for w, rr in g['groups']:
        Ar = A[rr]
        T = np.concatenate([np.zeros((rr.size, 1)), Ar, Ar, Ar[:, :w + 1]], axis=1)
        cs = np.cumsum(T, axis=1)
        R[rr] = cs[:, Nu + w + 1:2 * Nu + w + 1] - cs[:, Nu - w:2 * Nu - w]
    return R


def strip_average_polar(img, valid=None, center=None, axes_ratio=1., pa_deg=0., half_rho=1., half_arc=1.,
                        rmax=None, drho=None, darc=1.0, chunk_cells=4000000, out_mask=None):
    """
    Strip averages for the radial/elliptical patterns: average of the image in strips elongated along
    the radius (radial patterns) or along the ellipses around the centre (elliptical patterns). The geometry
    is computed once per box/centre/strip shape (_strip_geometry()), the periodic box filter reads the
    cumulative sums by slices (_filt_u_fast()), and the ratio sums/counts is computed only in the cells that
    are read back.
    """
    img = np.asarray(img, dtype=float)
    ny, nx = img.shape
    if valid is None:
        valid = np.ones(img.shape, dtype=bool)
    valid = valid & np.isfinite(img)
    if center is None:
        center = (nx // 2, ny // 2)
    if drho is None:
        drho = min(1.0, max(half_rho, 0.25) / 2.)
    g = _strip_geometry(img.shape, center, axes_ratio, pa_deg, half_rho, half_arc, rmax, drho, darc, chunk_cells)
    inside = g['inside']
    use = valid & inside
    put = (valid if out_mask is None else out_mask) & inside
    out = np.zeros(img.shape)
    if not np.any(use):
        return out
    Nr, Nu, k, j, idx = g['Nr'], g['Nu'], g['k'], g['j'], g['idx']
    iu = idx[use]
    Ssum = np.bincount(iu, weights=img[use], minlength=Nr * Nu).reshape(Nr, Nu)
    Ccnt = np.bincount(iu, minlength=Nr * Nu).reshape(Nr, Nu).astype(float)
    Su, Cu = _filt_u_fast(Ssum, g), _filt_u_fast(Ccnt, g)
    Wr = int(np.floor(half_rho / drho + 0.5))
    if Wr > 0:
        Su = uniform_filter1d(Su, 2 * Wr + 1, axis=0, mode='constant')
        Cu = uniform_filter1d(Cu, 2 * Wr + 1, axis=0, mode='constant')
    kp, jp = k[put], j[put]
    cu, su = Cu[kp, jp], Su[kp, jp]
    with np.errstate(invalid='ignore', divide='ignore'):
        out[put] = np.where(cu > 0.5 / (2 * Wr + 1), su / cu, 0.)
    return out


def _smooth_large(a, sigma):
    """Gaussian smoothing (zero padding, as gaussian_filter(mode='constant')) of
    maps that are smooth on scales >> 1 pixel (REP significance maps, sigma ~ 3 strip lengths):
    for large sigma the map is block-averaged by f ~ sigma/4, smoothed with sigma/f and
    interpolated back (bilinear): ~100x faster, differences << 1%."""
    if sigma < 12:
        return gaussian_filter(a, sigma, mode='constant')
    from scipy.ndimage import zoom as _zoom
    f = int(sigma // 4)
    ny, nx = a.shape
    py, px = (-ny) % f, (-nx) % f
    b = np.pad(a, ((0, py), (0, px)))
    small = b.reshape(b.shape[0] // f, f, b.shape[1] // f, f).mean(axis=(1, 3))
    small = gaussian_filter(small, sigma / f, mode='constant')
    big = _zoom(small, f, order=1, mode='nearest', grid_mode=True)
    return big[:ny, :nx]


def strip_patterns_significant(img, valid, strip_kw, smooth_pix, snr0=2., snr1=4., n_ref=2, rng=None, verbose_label=None,
                               iso_sigma=None, out_mask=None, n_pass=2):
    """
    Strip averages (strip_average_polar(**strip_kw)) weighted by their local
    significance.
    Problem: the strip average of pure noise is not zero; it is coherent along the strips, so it
    looks like a pattern. Without a significance criterion (REP_THRESH=0, default) the
    "patterns" isolated from the original image were mostly noise averaged along the strips
    (synthetic test without patterns: 36% of the image variance), and this noise was copied
    into the simulation.
    Method:
      m       = strip averages of img;
      sig2    = expected variance of m for noise only = G x local variance of the residual
                img - m, where G = <m_r^2>/<(r - m_r)^2> (locally smoothed) is measured on n_ref
                copies r of the residual with randomized Fourier phases (same power spectrum and
                correlation of the noise, no coherent patterns);
      Pm      = local mean of m^2 (Gaussian smoothing, smooth_pix);
      SNR     = Pm / sig2;  weight w = 0 for SNR <= snr0, 1 for SNR >= snr1, linear in between;
      output  = w x m.
    Synthetic test (rings + spokes, beam-correlated noise): noise only -> 0.1% of the image
    variance (instead of 36%); strong patterns recovered with the same amplitude as without the
    weighting (0.86); patterns weaker than the noise of a single strip are mostly discarded.
    iso_sigma: if set, the local ISOTROPIC mean (Gaussian of iso_sigma pixels,
    valid pixels only) is subtracted from the strip averages: only the anisotropic part (along
    the strips) is a pattern; smooth isotropic structures (backgrounds, residuals of extended
    sources) are not.
    out_mask: pixels where the patterns are returned (default: valid pixels), e.g. including the
    masked sources (value of the strips through them).
    """
    rng = np.random.default_rng() if rng is None else rng
    v = valid.astype(float)
    put = valid if out_mask is None else out_mask
    if iso_sigma:
        nrm_iso = np.maximum(gaussian_filter(v, iso_sigma), 1e-6)
        iso = lambda a: gaussian_filter(np.where(valid, a, 0.), iso_sigma) / nrm_iso
        strip = lambda a: strip_average_polar(a, valid=valid, out_mask=put, **strip_kw) - np.where(put, iso(a), 0.)
    else:
        strip = lambda a: strip_average_polar(a, valid=valid, out_mask=put, **strip_kw)
    m = strip(img)
    sm = lambda a: _smooth_large(a, smooth_pix)
    nrm = np.maximum(sm(v), 1e-6)
    return _strip_patterns_power(img, valid, put, m, strip, sm, nrm, rng, n_ref, snr0, snr1, n_pass, verbose_label)


def _strip_patterns_power(img, valid, put, m, strip, sm, nrm, rng, n_ref, snr0, snr1, n_pass, verbose_label):
    """
    Power-preserving significance weighting of the strip averages m
    (strip_patterns_significant()): the patterns are not attenuated when their power is comparable to
    the noise of a strip average, and the noise level is measured on img - pat (it contains the
    strip-coherent part of the noise). n_pass times (pat = 0 at the first pass):
      sig2  = G x local variance of (img - pat): expected local power of the strip averages for
              noise only; G = local <m_r^2>/<r^2> on n_ref copies r of (img - pat) with random
              Fourier phases (same power spectrum and correlation, no coherent patterns);
      R     = Pm / sig2 (Pm = local mean of m^2); delta = rms of R for the noise-only copies
              (fluctuation of the estimate);
      gate  = 0 for R < 1 + snr0*delta, 1 above 1 + snr1*delta, linear in between;
      w     = gate x sqrt((Pm - sig2) / Pm): the local power of w*m equals the estimated power of
              the pattern (Pm - sig2), i.e. the patterns are not attenuated;
      pat   = w * m.
    Synthetic rings+spokes (amplitude 0.15 / 0.25 / 0.5 x noise): recovered at 40% / 61% / 79%,
    closure test (patterns re-measured in a simulation) 0.97 / 1.07 / 1.02; noise only: 5% of the
    variance taken as pattern.
    """
    v = valid.astype(float)
    Pm = sm(np.where(valid, m, 0.) ** 2) / nrm
    pat = np.zeros(img.shape)
    w = np.zeros(img.shape)
    for ip in range(max(1, int(n_pass))):
        base = np.where(valid, img - pat, 0.)
        loc_var = sm(base ** 2) / nrm
        G = np.zeros(img.shape)
        refs = []
        for _ in range(max(1, int(n_ref))):
            d = np.where(valid, base - np.mean(base[valid]), 0.)
            F = np.fft.rfft2(d)
            r = np.fft.irfft2(np.abs(F) * np.exp(2j * np.pi * rng.random(F.shape)), s=img.shape)
            r = np.where(valid, r, 0.)
            mr = strip(r)
            Pr = sm(np.where(valid, mr, 0.) ** 2) / nrm
            Vr = sm(r ** 2) / nrm
            G += Pr / np.maximum(Vr, 1e-300)
            refs.append((Pr, Vr))
        G /= max(1, int(n_ref))
        sig2 = G * loc_var
        with np.errstate(invalid='ignore', divide='ignore'):
            R = np.where(sig2 > 0, Pm / sig2, 0.)
            Rr = np.concatenate([(Pr / np.maximum(G * Vr, 1e-300))[valid] for Pr, Vr in refs])
        delta = max(np.std(Rr), 1e-3)
        gate = np.clip((R - 1. - snr0 * delta) / ((snr1 - snr0) * delta), 0., 1.)
        with np.errstate(invalid='ignore', divide='ignore'):
            w = gate * np.where(Pm > 0, np.sqrt(np.clip((Pm - sig2) / Pm, 0., 1.)), 0.)
        pat = np.where(put, w * m, 0.)
    if verbose_label is not None and np.any(valid):
        print(' [REP] %s: significant on %.1f%% of the valid area (noise fluctuation of the power ratio %.3f), mean weight %.2f; variance of the patterns %.3g (%.1f%% of the image), before the weighting %.3g'
              % (verbose_label, 100. * np.mean(w[valid] > 0), delta, np.mean(w[valid]), np.var(pat[valid]),
                 100. * np.var(pat[valid]) / max(np.var(img[valid]), 1e-300), np.var(m[valid])))
    return pat


def rep_ring_mean(img, valid, center, axes_ratio, pa_deg):
    """Map of the mean of the rings (1 pixel wide) around center = (x, y), ellipses with the
    axes ratio and position angle of the beam (as in strip_average_polar()): mean of img on the valid pixels of each ring,
    linear between the rings. Uniform part of the structure around a source: it belongs to the bowl, not to the patterns."""
    yy, xx = np.indices(img.shape, dtype=float)
    dx, dy = xx - center[0], yy - center[1]
    ang = np.deg2rad(pa_deg + 90.)
    rho = np.hypot((dx * np.cos(ang) + dy * np.sin(ang)) / float(axes_ratio), -dx * np.sin(ang) + dy * np.cos(ang))
    k = np.rint(rho).astype(np.int64); n = int(k.max()) + 1
    c = np.bincount(k[valid], minlength=n); t = np.bincount(k[valid], weights=np.asarray(img, dtype=float)[valid], minlength=n)
    has = np.nonzero(c > 0)[0]
    if has.size == 0:
        return np.zeros(img.shape)
    return np.interp(rho, has, t[has] / c[has])


def rep_strip_stat(sub, v, om, cen, r_core, do_r, do_e, half_len, fwhm_x, fwhm_y, pa, psf, rmax, rc_annuli, rc_sectors=1):
    """Detection statistic of the radial/elliptical patterns around a position (used by
    rep_isolate_on_sources()._detect()): raw strip averages (radial, elliptical on the residual of
    the radial ones, radial again), taper, band limit; rms in annuli from the edge of the core
    (median of the rms of the angular sectors). sub, v, om: box, valid pixels, output mask; cen:
    (x, y) of the centre in the box. Returns dict(ann_r=..., ann_e=...)."""
    fw = max(fwhm_x, fwhm_y)
    rmax = int(np.ceil(rmax))
    yy, xx = np.indices(sub.shape, dtype=float)
    dist = np.hypot(xx - cen[0], yy - cen[1])
    kr_ = dict(center=cen, axes_ratio=1., pa_deg=0., half_rho=half_len, half_arc=1.)
    ke_ = dict(center=cen, axes_ratio=fwhm_x / fwhm_y, pa_deg=pa, half_rho=1., half_arc=half_len)
    sub = sub - rep_ring_mean(sub, v, cen, fwhm_x / fwhm_y, pa)
    x_ = np.where(v, sub, 0.)
    z_ = np.zeros(sub.shape)
    mr_ = strip_average_polar(x_, valid=v, out_mask=om, **kr_) if do_r else z_
    me_ = strip_average_polar(np.where(v, x_ - mr_, 0.), valid=v, out_mask=om, **ke_) if do_e else z_
    if do_r and do_e:
        mr_ = strip_average_polar(np.where(v, x_ - me_, 0.), valid=v, out_mask=om, **kr_)
    mr_ = mr_ - rep_ring_mean(mr_, om, cen, fwhm_x / fwhm_y, pa) if do_r else mr_
    me_ = me_ - rep_ring_mean(me_, om, cen, fwhm_x / fwhm_y, pa) if do_e else me_
    taper = np.clip((dist - r_core) / fw, 0., 1.)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    t_out = np.clip((rmax - dist) / (3. * fw), 0., 1.)
    taper = taper * (0.5 - 0.5 * np.cos(np.pi * t_out))
    mr_ = rep_band_limit(np.where(om, mr_, 0.) * taper, om, psf) if do_r else z_
    me_ = rep_band_limit(np.where(om, me_, 0.) * taper, om, psf) if do_e else z_
    edges_ = [r_core] + [min(r_core + a_ * fw, rmax) for a_ in rc_annuli] + [rmax + 1.]
    # rc_sectors > 1: each annulus divided into rc_sectors angular sectors; value of
    # the annulus = MEDIAN of the rms of the sectors with enough pixels in the image (>= 25% of
    # the sector, >= 25 pix; at least half of the sectors): the patterns of a source surround it
    # in all the directions, a structure in one sector only (J1229: background streaks in one
    # corner of the image, 'detected' as radial patterns in the outer annulus) is not enough
    n_sec = max(1, int(rc_sectors))
    if n_sec > 1:
        sec_ = (np.floor((np.arctan2(yy - cen[1], xx - cen[0]) + np.pi) / (2. * np.pi) * n_sec).astype(int)) % n_sec
    ann_r, ann_e = [], []
    for e1_, e2_ in zip(edges_[:-1], edges_[1:]):
        a_m = om & (dist >= e1_) & (dist < e2_)
        ok_ = (np.sum(a_m) >= 100) and (np.sum(a_m) >= 0.25 * np.pi * (e2_ ** 2 - e1_ ** 2))
        if not ok_ or n_sec <= 1:
            ann_r.append(np.std(mr_[a_m]) if (ok_ and do_r) else np.nan)
            ann_e.append(np.std(me_[a_m]) if (ok_ and do_e) else np.nan)
            continue
        a_sec = np.pi * (e2_ ** 2 - e1_ ** 2) / n_sec
        vr_, ve_ = [], []
        for k_ in range(n_sec):
            m_k = a_m & (sec_ == k_)
            if np.sum(m_k) >= max(25, 0.25 * a_sec):
                vr_.append(np.std(mr_[m_k]))
                ve_.append(np.std(me_[m_k]))
        use_ = len(vr_) >= max(2, n_sec // 2)
        ann_r.append(np.median(vr_) if (use_ and do_r) else np.nan)
        ann_e.append(np.median(ve_) if (use_ and do_e) else np.nan)
    return dict(ann_r=np.array(ann_r), ann_e=np.array(ann_e))


def isolate_rep_patterns(img, valid, out_mask, do_rad, do_ell, half_len, fwhm_x, fwhm_y, pa, center=None,
                         n_iter=2, iso_sigma=None, snr0=2., snr1=4., verbose=True, n_avg=1, rng=None):
    """
    Radial and elliptical patterns (REP) isolated with the fast strip averages
    (strip_average_polar()) weighted by their significance (strip_patterns_significant()),
    alternating radial and elliptical estimates on the residual of the other (n_iter times).
      radial strips    : along the rays from 'center', half length half_len, half width 1 pix;
      elliptical strips: along ellipses with the beam axes ratio and position angle, half
                         length half_len (arc), half width 1 pix.
    valid   : pixels used in the averages (e.g. masked sources excluded);
    out_mask: pixels where the patterns are returned (e.g. also the masked sources).
    n_avg: the whole procedure is repeated n_avg times (independent
    noise-only copies in the significance weighting) and the patterns are averaged: the weighting
    uses random copies, so a single isolation varied from run to run (scatter 5-30%, J1229
    elliptical x2-3); averaging 4 isolations: 1-7% (17% for weak, borderline patterns), same mean
    (synthetic J1319_REP: recovered 0.70-0.72 / 1.18-1.19 of the true radial / elliptical rms).
    rng: random generator of the copies (None -> new one at each call).
    The n_avg repetitions are computed in parallel (par_map()) when worker
    processes are available: each repetition receives the random numbers it would draw in the
    sequential computation (PCG64 generator advanced by the draws of the previous repetitions: the
    number of draws is fixed, rfft2 size x n_pass x n_ref per weighting; checked on the final state of
    each repetition, otherwise sequential computation), and the results are summed in the same order:
    the same patterns, bit by bit, and the same state of rng at the end.
    Returns (radial, elliptical) pattern images.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_avg = max(1, int(n_avg))
    cen_rm_ = center if center is not None else (img.shape[1] // 2, img.shape[0] // 2)
    img = np.where(valid, img - rep_ring_mean(img, valid, cen_rm_, fwhm_x / fwhm_y, pa), img)
    args = (img, valid, out_mask, do_rad, do_ell, half_len, fwhm_x, fwhm_y, pa, center, n_iter, iso_sigma, snr0, snr1, verbose)
    res = None
    if n_avg > 1 and _PAR['n'] > 1 and type(rng.bit_generator) is np.random.PCG64 and (do_rad or do_ell):
        n_k = int(bool(do_rad)) + int(bool(do_ell))
        per_call = 4     # n_pass x n_ref, defaults of strip_patterns_significant()
        D = max(1, int(n_iter)) * n_k * per_call * img.shape[0] * (img.shape[1] // 2 + 1)
        states = []
        for ia in range(n_avg + 1):
            bg = np.random.PCG64()
            bg.state = rng.bit_generator.state
            bg.advance(ia * D)
            states.append(bg.state)
        out = par_map(_iso_rep_task, [(args + (ia == n_avg - 1,), states[ia]) for ia in range(n_avg)])
        if all(out[ia][2] == states[ia + 1] for ia in range(n_avg)):
            for o in out:
                if o[3]:
                    print(o[3], end='')
            rng.bit_generator.state = states[n_avg]
            res = [(o[0], o[1]) for o in out]
        elif not _PAR.get('warned_draws'):
            _PAR['warned_draws'] = True
            print(' [parallel] WARNING: unexpected number of random draws in the isolation of the patterns: sequential computation')
    if res is None:
        res = [_iso_rep_one(*(args + (ia == n_avg - 1, rng))) for ia in range(n_avg)]
    rad_sum = np.zeros(img.shape)
    ell_sum = np.zeros(img.shape)
    for rad, ell in res:
        rad_sum += rad
        ell_sum += ell
    rad_sum, ell_sum = rad_sum / n_avg, ell_sum / n_avg
    rad_sum = rad_sum - rep_ring_mean(rad_sum, out_mask, cen_rm_, fwhm_x / fwhm_y, pa)
    ell_sum = ell_sum - rep_ring_mean(ell_sum, out_mask, cen_rm_, fwhm_x / fwhm_y, pa)
    return rad_sum, ell_sum


def _iso_rep_one(img, valid, out_mask, do_rad, do_ell, half_len, fwhm_x, fwhm_y, pa, center, n_iter, iso_sigma, snr0, snr1,
                 verbose, last_avg, rng):
    """One repetition of isolate_rep_patterns() (moved unchanged out of its loop over n_avg)."""
    kr = dict(center=center, axes_ratio=1., pa_deg=0., half_rho=half_len, half_arc=1.)
    ke = dict(center=center, axes_ratio=fwhm_x / fwhm_y, pa_deg=pa, half_rho=1., half_arc=half_len)
    rad = np.zeros(img.shape)
    ell = np.zeros(img.shape)
    for it in range(max(1, int(n_iter))):
        lab = '' if it == 0 else ' (iteration %d)' % (it + 1)
        last = (it == max(1, int(n_iter)) - 1) and last_avg
        if do_rad:
            rad = strip_patterns_significant(img - ell, valid, kr, 3. * half_len, snr0=snr0, snr1=snr1, iso_sigma=iso_sigma,
                                             out_mask=out_mask, rng=rng, verbose_label=('radial patterns' + lab) if (verbose and last) else None)
        if do_ell:
            ell = strip_patterns_significant(img - rad, valid, ke, 3. * half_len, snr0=snr0, snr1=snr1, iso_sigma=iso_sigma,
                                             out_mask=out_mask, rng=rng, verbose_label=('elliptical patterns' + lab) if (verbose and last) else None)
    return rad, ell


def _iso_rep_task(a):
    """Worker task: one repetition of isolate_rep_patterns() with the given generator state;
    returns the patterns, the final state of the generator and the printed text."""
    args, state = a
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = state
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rad, ell = _iso_rep_one(*(args + (rng,)))
    return rad, ell, rng.bit_generator.state, buf.getvalue()


def _rep_strip_stat_task(a):
    """Worker task: rep_strip_stat(*a)."""
    return rep_strip_stat(*a)


# ---------------------------------------------------------------------------------------------
# parallel computing (worker processes), used by the analysis of the
# radial/elliptical patterns. The number of workers is deduced at run time from the machine that
# runs the code (available_workers()); nothing is assumed about it.
_PAR = {'n': 1, 'pool': None, 'flags': {}}


def available_workers(request='AUTO', mem_per_worker_gb=1.):
    """Number of worker processes for the parallel parts, deduced from the machine that runs
    the code: CPUs usable by this process (os.process_cpu_count() in Python >= 3.13; else the CPU affinity
    mask, Linux; else os.cpu_count()), limited by the CPU quota of a container (cgroup v2 cpu.max or v1
    cpu.cfs_quota_us, Linux) and by the memory available (MemAvailable of /proc/meminfo, Linux) at
    mem_per_worker_gb per worker. request: 'AUTO', or an integer = upper limit. Returns (n, description)."""
    txt = []
    n = None
    src = ''
    try:
        n = os.process_cpu_count()
        src = 'process_cpu_count'
    except AttributeError:
        pass
    if not n:
        try:
            n = len(os.sched_getaffinity(0))
            src = 'CPU affinity mask'
        except (AttributeError, OSError):
            n = os.cpu_count() or 1
            src = 'cpu_count'
    txt.append('%d CPUs usable by this process (%s)' % (n, src))
    quota = None
    try:
        with open('/sys/fs/cgroup/cpu.max') as f_:
            a_, b_ = f_.read().split()[:2]
        if a_ != 'max':
            quota = float(a_) / float(b_)
    except Exception:
        try:
            with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us') as f_:
                a_ = float(f_.read())
            with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us') as f_:
                b_ = float(f_.read())
            if a_ > 0 and b_ > 0:
                quota = a_ / b_
        except Exception:
            pass
    if quota is not None and quota > 0:
        n = max(1, min(n, int(quota)))
        txt.append('CPU quota %.1f' % quota)
    try:
        with open('/proc/meminfo') as f_:
            mem = {l_.split(':')[0]: float(l_.split()[1]) for l_ in f_ if ':' in l_ and len(l_.split()) > 1}
        avail_gb = mem.get('MemAvailable', mem.get('MemFree', 0.)) / 1024. ** 2
        if avail_gb > 0:
            n = max(1, min(n, int(avail_gb / mem_per_worker_gb)))
            txt.append('%.1f GB of memory available (%.1f GB per worker)' % (avail_gb, mem_per_worker_gb))
    except Exception:
        pass
    if str(request).strip().upper() != 'AUTO':
        try:
            n = max(1, min(n, int(request)))
            txt.append('limit %d' % int(request))
        except (TypeError, ValueError):
            pass
    return int(n), ', '.join(txt)


def _par_watch_parent(ppid, period=2.):
    """Worker side: the worker process ends (os._exit) when its parent, the main program
    (process id ppid), no longer exists, checked every period seconds by a daemon thread. Without it, the
    workers of a ProcessPoolExecutor whose main program is killed abruptly (e.g. by the system for lack of
    memory, SIGKILL) stay alive, blocked on their task queue, and keep their memory (seen: 7 workers x
    ~350 MB for 16 h). Test: a process whose parent has ended is adopted by another process, so its
    parent process id changes (POSIX); where this does not happen (Windows) the check never fires."""
    import threading

    def _run():
        while True:
            time.sleep(period)
            if os.getppid() != ppid:
                os._exit(1)
    threading.Thread(target=_run, name='parent_watch', daemon=True).start()


def _par_init(flags, ppid=None):
    globals().update(flags)
    _PAR['n'] = 1           # no nested pools in the workers
    _PAR['pool'] = None
    if ppid is not None:
        _par_watch_parent(ppid)


def par_setup(n, flags=None):
    """Number of worker processes (the pool is created at the first use) and module flags
    copied into the workers (e.g. _STRIP_FAST)."""
    par_shutdown()
    _PAR['n'] = max(1, int(n))
    _PAR['flags'] = dict(flags or {})


def par_shutdown():
    p_ = _PAR.get('pool')
    _PAR['pool'] = None
    if p_ is not None:
        try:
            p_.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass


atexit.register(par_shutdown)


def _par_pool():
    if _PAR['n'] <= 1:
        return None
    if _PAR['pool'] is None:
        try:
            import concurrent.futures
            import multiprocessing
            _PAR['pool'] = concurrent.futures.ProcessPoolExecutor(max_workers=_PAR['n'], mp_context=multiprocessing.get_context(),
                                                                  initializer=_par_init, initargs=(_PAR['flags'], os.getpid()))
        except Exception as err:
            print(' [parallel] WARNING: worker processes not available (%r): sequential computation' % (err,))
            _PAR['n'] = 1
            return None
    return _PAR['pool']


def par_map(fn, items):
    """[fn(a) for a in items] computed in the worker processes (order kept). Sequential with
    one worker or one item, or if the parallel computation fails (then from that point on; an error of a
    task is raised again by the sequential computation)."""
    items = list(items)
    pool = _par_pool() if len(items) > 1 else None
    if pool is None:
        return [fn(a) for a in items]
    try:
        return list(pool.map(fn, items))
    except Exception as err:
        print(' [parallel] WARNING: parallel computation failed (%r): sequential computation from now on' % (err,))
        par_shutdown()
        _PAR['n'] = 1
        return [fn(a) for a in items]


def rep_zone_weight(shape, centres, r_core, r_lim, fw, r_max=None):
    """Weight of the ZONE where the radial/elliptical patterns of a source are
    defined, around each of the given centres (x, y): 0 in the core (closer than r_core - 1 FWHM), 1 from
    r_core out to the outer end of the isolated patterns (r_lim + 3 FWHM: end of their outer taper), 0 beyond
    r_lim + 4 FWHM. The cosine transitions (1 FWHM) lie OUTSIDE the zone of the isolated patterns, so the
    patterns are not tapered a second time. r_lim None (extent not measured): outer end at r_max (radius of
    the pattern kernel), or no outer limit. Several centres: maximum of the weights.
    The isolated patterns are zero in the core of the source and beyond their extent; the simulated ones
    must be zero there too: the Fourier filters applied to them (power-spectrum match, gains per band of
    the calibration) are convolutions and spread part of them there (MKAT cutout 4500-5500: 2-4% of the
    power, but about twice as many weak pixels as the zone itself, a bump around zero in the flux
    distribution of the report)."""
    ny, nx = shape
    W = np.zeros((ny, nx))
    if r_lim is not None and np.isfinite(r_lim):
        r_out = float(r_lim) + 3. * fw
    elif r_max is not None and np.isfinite(r_max):
        r_out = float(r_max)
    else:
        r_out = None
    R = int(np.ceil(r_out + fw + 1.)) if r_out is not None else max(ny, nx)
    for xc, yc in centres:
        xc, yc = float(xc), float(yc)
        ya, yb = max(0, int(np.floor(yc)) - R), min(ny, int(np.floor(yc)) + R + 2)
        xa, xb = max(0, int(np.floor(xc)) - R), min(nx, int(np.floor(xc)) + R + 2)
        if yb <= ya or xb <= xa:
            continue
        yy_, xx_ = np.ogrid[ya:yb, xa:xb]
        r = np.hypot(xx_ - xc, yy_ - yc)
        w = 0.5 - 0.5 * np.cos(np.pi * np.clip((r - (float(r_core) - fw)) / fw, 0., 1.))
        if r_out is not None:
            w = w * (0.5 + 0.5 * np.cos(np.pi * np.clip((r - r_out) / fw, 0., 1.)))
        np.maximum(W[ya:yb, xa:xb], w, out=W[ya:yb, xa:xb])
    return W


def rep_visible_fraction(done, cp_pos, kind, key, valid):
    """For each source of done with a simulated counterpart (cp_pos[j] = (x, y)) and a pattern kernel of
    this kind (done[j][key][kind], per unit flux, centred as in scipy.signal.fftconvolve(mode='same')): fraction of
    the power (sum of kernel^2) of its patterns that falls on the valid pixels of the image, around the original
    source and around the counterpart. Returns a list of (j, fraction around the source, fraction around the
    counterpart)."""
    out = []
    ny, nx = valid.shape
    for j, (xc, yc) in cp_pos.items():
        d = done[j]
        K = d.get(key, {}).get(kind)
        if K is None or not np.any(K):
            continue
        K2 = np.asarray(K, float)**2
        tot = float(np.sum(K2))
        if not tot > 0:
            continue
        cy, cx = (K2.shape[0] - 1) // 2, (K2.shape[1] - 1) // 2
        fr = []
        for (x0, y0) in ((int(d['x']), int(d['y'])), (int(xc), int(yc))):
            ya, yb = y0 - cy, y0 - cy + K2.shape[0]
            xa, xb = x0 - cx, x0 - cx + K2.shape[1]
            ia, ib, ja, jb = max(ya, 0), min(yb, ny), max(xa, 0), min(xb, nx)
            if ia >= ib or ja >= jb:
                fr.append(0.); continue
            fr.append(float(np.sum(K2[ia - ya:ib - ya, ja - xa:jb - xa] * valid[ia:ib, ja:jb])) / tot)
        out.append((j, fr[0], fr[1]))
    return out


def rep_zone_overlap(valid, xo, yo, xn, yn, r_core, r_lim, fw, r_max=None):
    """Fraction of the zone of the patterns of a source (rep_zone_weight())
    available (valid pixels) around its original position (xo, yo) that is available around (xn, yn) as well,
    in coordinates relative to the two positions (1 if nothing is available around the original position).
    A source cut by the left border shows the right half of its patterns: around a counterpart placed on
    the right border the fraction is a few % (the other half), on the bottom border ~50%, on the left border
    at the same depth ~100%."""
    if r_lim is not None and np.isfinite(r_lim):
        r_out = float(r_lim) + 3. * fw
    elif r_max is not None and np.isfinite(r_max):
        r_out = float(r_max)
    else:
        return 1.
    R = int(np.ceil(r_out + fw + 1.))
    W = rep_zone_weight((2 * R + 1, 2 * R + 1), [(R, R)], r_core, r_lim, fw, r_max=r_max)
    ny, nx = valid.shape

    def box(xc, yc):
        out = np.zeros((2 * R + 1, 2 * R + 1), dtype=bool)
        xc, yc = int(round(xc)), int(round(yc))
        ya, yb, xa, xb = max(0, yc - R), min(ny, yc + R + 1), max(0, xc - R), min(nx, xc + R + 1)
        if yb > ya and xb > xa:
            out[ya - (yc - R):yb - (yc - R), xa - (xc - R):xb - (xc - R)] = valid[ya:yb, xa:xb]
        return out
    bo = box(xo, yo)
    den = float(np.sum(W * bo))
    if not den > 0:
        return 1.
    return float(np.sum(W * (bo & box(xn, yn))) / den)


def _rep_iso_box(sub, v, om, cen, r_core, rlim, R, fw, half_len, fwhm_x, fwhm_y, pa, psf, n_avg, seed):
    """The measurement of rep_iso_calibrate() in one box (moved unchanged out of its
    meas_one(), to be applied also to shifted copies of the original image): patterns isolated around cen on the
    pixels v (core r < r_core excluded), core and outer (R) tapers, band limit, extent rlim[k] of the patterns of
    the original source. Returns {'RAD': ..., 'ELL': ...} (box arrays, 0 outside om) or None (< 100 valid pixels)."""
    yb_, xb_ = np.indices(sub.shape, dtype=float)
    dist = np.hypot(xb_ - cen[0], yb_ - cen[1])
    v = v & (dist >= r_core)
    if np.sum(v) < 100:
        return None
    rr, ee = isolate_rep_patterns(np.where(v, sub, 0.), v, om, True, True, half_len, fwhm_x, fwhm_y, pa, center=cen,
                                  verbose=False, n_avg=n_avg, rng=np.random.default_rng(seed))
    taper = 0.5 - 0.5 * np.cos(np.pi * np.clip((dist - r_core) / fw, 0., 1.))
    taper = taper * (0.5 - 0.5 * np.cos(np.pi * np.clip((R - dist) / (3. * fw), 0., 1.)))
    out = {}
    for k, p in (('RAD', rr), ('ELL', ee)):
        p = rep_band_limit(p * taper, om, psf)
        rl = (rlim or {}).get(k)
        if rl is not None and np.isfinite(rl):
            p = p * (0.5 + 0.5 * np.cos(np.pi * np.clip((dist - rl) / (3. * fw), 0., 1.)))
        out[k] = np.where(om, p, 0.)
    return out


def _rep_iso_box_task(a):
    """Worker task: _rep_iso_box(*a)."""
    return _rep_iso_box(*a)


def rep_iso_calibrate(X, valid_s, out_mask, done, own, pos, parts, fwhm_x, fwhm_y, pa, psf, rmax, half_len,
                      oth=None, w_bg=None, n_iter=3, c_lim=(0.5, 3.), iso_navg=4, seed=None,
                      oth_pos=None, min_common=0., orig_res=None, valid_o=None,
                      leak_n=8, leak_min=(0.3, 0.5), leak_sim='DIFF'):
    """Per-image calibration of the simulated radial/elliptical
    patterns ON THE ISOLATED PATTERNS. Around each simulated counterpart the patterns are isolated from the
    simulated image with the same procedure used on the original image in rep_isolate_on_sources() (strip
    averages, significance weighting averaged iso_navg times, core and outer tapers, band limit, extent of
    the patterns of the original source; no significance decision, so that a measurement exists also for
    weak patterns), and the injected patterns of the counterpart are multiplied by
      - a GAIN PER SCALE BAND (> 8, 4-8, 2-4, 1-2 beams: linear Fourier filter, log-interpolated between the
        band centres; scales < 1 beam: the gain of the 1-2 beam band; the patterns are band-limited there),
      - a RADIAL AMPLITUDE PROFILE around the counterpart (annuli 3-10, 10-30, 30-60 FWHM, log-interpolated,
        normalized so that the power of the injected patterns does not change: it only moves amplitude
        between the annuli),
    until the power per band and the rms per annulus of the re-isolated patterns equal those of the patterns
    isolated around the original source (power spectrum and flux distribution of the PS report pages).
    The isolation recovers only part of the patterns, with a different fraction at each scale and distance,
    so the injected patterns must be stronger than the detected ones; the factors are measured on the image
    itself (closure: the same measurement on the original and on the simulation), not taken from a table.
    Update: secant in log-log (exponent of the response measured from the last two iterations, between 1
    and 6, first step with 2: weak patterns respond more than proportionally to the factor and the plain
    ratio oscillated, J0442), steps limited to x/2.5, n_iter updates, gains within c_lim, profile within
    1/3-3. Comparisons made on the pixels available around BOTH the original source and its counterpart
    (relative coordinates, boxes of half size rmax): moved counterparts near a border are not penalized.
    Counterparts measured in the order of the detection, each on the image minus the patterns isolated
    around the previous ones (as in the original image). The patterns of the OTHER simulated sources made
    with the pattern kernel of the same source (oth[k][j]) receive the same gains per band (not the
    profile, which is centred on the counterpart).
    Not calibratable: if, at the end, the factors are at the lower limit and the re-isolated power is still
    > 1.5 x the original one (median over the bands with >= 5% of the power: the simulation contains around
    the counterpart structures that are not patterns, e.g. a noise halo, FIRST295 elliptical patterns),
    the patterns are restored as injected (factors 1) and the case is reported.
    After the gains per band (a Fourier filter, which spreads the
    patterns) the patterns of the counterpart are multiplied by the zone of the patterns of its original
    source around it (rep_zone_weight(): zero in the core and beyond the extent), those of the other
    simulated sources (positions oth_pos[k][j]) by the same zone around each of them, the detected patterns
    x factors (report) by the zone around the original source.
    min_common > 0: a counterpart is not calibrated (factors 1, reported) if
    the pixels available around both positions cover less than this fraction of the zone of the patterns
    around the original source (MKAT cutout 4500-5500: source on the left border, counterpart on the
    right one, a strip 23 pixels wide = 19% of the zone; radial profile 0.48/2.10 in one run, 3.00/0.33
    in another, elliptical patterns 'not calibratable' in both).
    Leakage: the isolation returns, besides the recovered part of the patterns,
    noise and other structures that pass through the strip averages ('leakage'). Factors that made the
    TOTAL re-isolated power equal to the original one would absorb any difference of the simulation
    around the source that is not a pattern (LOTSS280: a ring of +1-2 sigma, 8-25 FWHM from the simulated
    source, without patterns already 0.93 x the detected elliptical power above 8 beams; MKAT cutout
    4500-5500: elliptical patterns not convergent above 8 beams even with the factors at 0.5). Only the
    part of the patterns is compared: power per band (variance per annulus) of the DIFFERENCE between the
    patterns re-isolated from the simulation with and without the injected patterns = power of the detected
    patterns minus the leakage of the original:
      - simulation without the injected patterns: X minus parts x w_bg (exact; measured once). Its isolated
        patterns are the leakage of the simulation; the difference of the maps (not of the powers) removes
        also the cross term between the patterns and structures of the simulation at the same place and
        scale (LOTSS280: with the difference of the powers the response to the factors was not monotonic
        and the factors did not converge);
      - leakage of the original (where the patterns cannot be removed exactly): median of the same
        measurement, at the position of the source (same box, same mask), on leak_n copies of the original
        minus the detected patterns (orig_res, pixels valid_o) shifted cyclically by a random amount between
        1/4 and 3/4 of the image size in each axis: the real structures of the image in the geometry of the
        source. (Copies with random Fourier phases contain only Gaussian noise and underestimate the
        leakage up to x20: simulation of the MKAT cutout, elliptical patterns above 8 beams, 0.15 against
        1.08 measured exactly; the shifted copies, tested on the simulations where the exact value is known,
        agree within x1-3 where the leakage matters.)
    A band (annulus) is calibrated only if the detected patterns exceed the leakage of the original by at
    least leak_min of their power (variance); the gains of the other bands are interpolated (log) from the
    calibrated ones. If no band qualifies, the counterpart is not calibrated (factors 1, reported). What
    is left of the difference between the simulation and the original (leakage of the simulation minus
    leakage of the original, per band) is written in the log and in the notes of the report: it is not a
    property of the patterns and has to be corrected in the component that produces it.
    leak_sim: 'DIFF' (default) -> the part of the patterns of the simulation is the difference of the maps
    described above; 'SHIFT' -> the leakage of the simulation is measured as that of the original (median over
    the same shifts of the isolation, at the position of the counterpart, on the simulation without the
    injected patterns shifted cyclically; pixels valid_s), and the part of the patterns of the simulation is the
    re-isolated power minus it (difference of powers, as in the original); a collection of indices of done ->
    'SHIFT' for those counterparts only (used for the sources copied with their original pixels, SRCS_TYPE
    Original, whose copy already contains the original patterns next to the source). The difference
    'simulation without the injected patterns - original' stays in the log (information).
    X: final simulated image without the large-scale background (patterns included), updated in place
    (contributions x w_bg if given); own[k][j], oth[k][j] and parts[k] updated in place.
    Returns (lines, info): log lines; info[k] = dict(det_delta=(detected patterns x factors) - detected
    patterns (original frame), redet=patterns re-isolated around the counterparts in the final simulation,
    notes=[text per counterpart], status=[...])."""
    KINDS = ('RAD', 'ELL')
    fw = max(fwhm_x, fwhm_y)
    R = int(np.ceil(rmax))
    ny_, nx_ = X.shape
    seed_ = 12345 if seed is None else int(seed) % (2 ** 32)
    lines = []
    info = {k: dict(det_delta=np.zeros((ny_, nx_)), redet=np.zeros((ny_, nx_)), notes=[], status=[]) for k in KINDS}
    js = [j for j in sorted(pos) if any(j in own.get(k, {}) for k in KINDS)]
    if not js:
        return lines, info
    t_start = time.time()
    kb = 1. / fw
    edges_b = [(0., kb / 8.), (kb / 8., kb / 4.), (kb / 4., kb / 2.), (kb / 2., kb)]
    lkc = np.log(np.array([kb / 8. / np.sqrt(2.), kb / 8. * np.sqrt(2.), kb / 4. * np.sqrt(2.), kb / 2. * np.sqrt(2.)]))
    ANN = ((3., 10.), (10., 30.), (30., 60.))
    lac = np.log(np.array([np.sqrt(a_ * b_) for a_, b_ in ANN]))
    S = 2 * R + 1
    yr_, xr_ = np.indices((S, S))
    drel = np.hypot(xr_ - R, yr_ - R) / fw
    Kb = np.hypot(np.fft.fftfreq(S)[:, None], np.fft.fftfreq(S)[None, :])
    bsel = [(Kb > lo_) & (Kb <= hi_) for lo_, hi_ in edges_b]
    asel = [(drel >= lo_) & (drel < hi_) for lo_, hi_ in ANN]
    lKf = np.log(np.maximum(np.hypot(np.fft.fftfreq(ny_)[:, None], np.fft.fftfreq(nx_)[None, :]), 1e-9))
    yy_f, xx_f = np.indices((ny_, nx_))

    def gain(C):
        G = np.exp(np.interp(lKf.ravel(), lkc, np.log(C))).reshape(lKf.shape)
        G[0, 0] = 1.
        return G

    def rel(a, xc, yc):
        out = np.zeros((S, S), dtype=a.dtype)
        ya, yb, xa, xb = max(0, yc - R), min(ny_, yc + R + 1), max(0, xc - R), min(nx_, xc + R + 1)
        if yb > ya and xb > xa:
            out[ya - (yc - R):yb - (yc - R), xa - (xc - R):xb - (xc - R)] = a[ya:yb, xa:xb]
        return out

    def bstats(a, common, win):
        mu = np.mean(a[common]) if np.any(common) else 0.
        A = np.abs(np.fft.fft2(np.where(common, a - mu, 0.) * win)) ** 2
        P = np.array([float(np.sum(A[s_])) for s_ in bsel])
        an = np.array([float(np.std(a[common & s_])) if np.sum(common & s_) > 50 else 0. for s_ in asel])
        return P, an

    def meas_one(Y, j):
        # the measurement in the box moved to _rep_iso_box() (same operations)
        d = done[j]
        xc, yc = pos[j]
        ya, yb, xa, xb = max(0, yc - R), min(ny_, yc + R + 1), max(0, xc - R), min(nx_, xc + R + 1)
        res_ = _rep_iso_box(Y[ya:yb, xa:xb], valid_s[ya:yb, xa:xb], out_mask[ya:yb, xa:xb], (xc - xa, yc - ya), d['r_core'], d.get('rlim'),
                            R, fw, half_len, fwhm_x, fwhm_y, pa, psf, iso_navg, seed_)
        if res_ is None:
            return None
        out = {}
        for k in KINDS:
            full = np.zeros((ny_, nx_))
            full[ya:yb, xa:xb] = res_[k]
            out[k] = full
        return out

    def meas_all(Y):
        res, M = Y.copy(), {}
        for j in js:
            m = meas_one(res, j)
            if m is None:
                continue
            M[j] = m
            res -= m['RAD'] + m['ELL']
        return M

    def secant(hh, r, g0, glo, ghi, smax):
        g = np.full(len(r), g0)
        if len(hh) >= 2:
            (Ca, ra), (Cb, rb) = hh[-2], hh[-1]
            with np.errstate(invalid='ignore', divide='ignore'):
                dl = np.log(Cb / Ca)
                gm = np.log(rb / ra) / dl
            g = np.where((np.abs(dl) > 0.02) & np.isfinite(gm), np.clip(gm, glo, ghi), g0)
        return np.clip(-np.log(np.maximum(r, 1e-6)) / g, -np.log(smax), np.log(smax))

    def det_full(j, k):
        d = done[j]
        ya, yb, xa, xb = d['box']
        Df = np.zeros((ny_, nx_))
        Df[ya:yb, xa:xb] = np.where(d['om'], d['rad' if k == 'RAD' else 'ell'], 0.)
        return Df

    def zone_at(j, k, centres):
        # zone of the patterns of source j (kind k) around the given centres
        d = done[j]
        return rep_zone_weight((ny_, nx_), centres, d['r_core'], (d.get('rlim') or {}).get(k), fw, r_max=rmax)

    # targets: patterns isolated around the original sources, on the pixels available around both positions
    tgt = {}
    skipped = {}     # counterparts not calibrated: fraction of the zone in common
    for j in js:
        d = done[j]
        xo, yo = int(d['x']), int(d['y'])
        xc, yc = pos[j]
        common = rel(out_mask, xo, yo) & rel(out_mask, xc, yc)
        win = _apodization_window(common, max(3., 2. * fw)) if np.sum(common) >= 100 else None
        for k, key_, sk_ in (('RAD', 'rad', 'sig_r'), ('ELL', 'ell', 'sig_e')):
            if j not in own.get(k, {}) or not d.get(sk_) or d.get(key_) is None:
                continue
            if min_common > 0:
                # fraction of the zone of the patterns (available around the original source) that is
                # available around the counterpart too
                zr_ = rel(zone_at(j, k, [(xo, yo)]) * out_mask, xo, yo)
                fc_ = float(np.sum(zr_ * common) / max(np.sum(zr_), 1e-300))
                if fc_ < min_common or win is None:
                    skipped[(j, k)] = fc_
                    continue
            if win is None:
                continue
            Po, Ao = bstats(rel(det_full(j, k), xo, yo), common, win)
            if not np.sum(Po) > 0:
                continue
            tgt[(j, k)] = dict(Po=Po, Ao=Ao, common=common, win=win, own0=own[k][j].copy(),
                               oth0=(oth[k][j].copy() if (oth is not None and j in oth.get(k, {})) else None))
    if not tgt and not skipped:
        lines.append('no counterpart with patterns available for the calibration')
        return lines, info
    # leakage of the isolation in the original (shifted copies) and in the simulation
    # (without the injected patterns); per band (power) and per annulus (variance)
    leak_t = {}
    no_band = {}     # counterparts not calibrated: the detected patterns do not exceed the leakage in any band
    tgt_po = {}
    t_leak = 0.
    if tgt and orig_res is not None:
        t_l0 = time.time()
        valid_o_ = valid_s if valid_o is None else valid_o
        rng_l = np.random.default_rng((seed_ + 0x1EA4) % (2 ** 32))
        shifts = [(int(rng_l.integers(ny_ // 4, 3 * ny_ // 4 + 1)), int(rng_l.integers(nx_ // 4, 3 * nx_ // 4 + 1)))
                  for _ in range(max(1, int(leak_n)))]
        Lo_ = {}
        for j in sorted(set(j_ for (j_, _) in tgt)):
            d = done[j]
            xo, yo = int(d['x']), int(d['y'])
            ya, yb, xa, xb = max(0, yo - R), min(ny_, yo + R + 1), max(0, xo - R), min(nx_, xo + R + 1)
            tasks = []
            for (sy_, sx_) in shifts:
                iy_ = (np.arange(ya, yb) - sy_) % ny_
                ix_ = (np.arange(xa, xb) - sx_) % nx_
                v_ = valid_o_[ya:yb, xa:xb] & valid_o_[np.ix_(iy_, ix_)]
                tasks.append((np.where(v_, orig_res[np.ix_(iy_, ix_)], 0.), v_, out_mask[ya:yb, xa:xb], (xo - xa, yo - ya), d['r_core'],
                              d.get('rlim'), R, fw, half_len, fwhm_x, fwhm_y, pa, psf, iso_navg, seed_))
            for r_ in par_map(_rep_iso_box_task, tasks):
                if r_ is None:
                    continue
                for k in KINDS:
                    if (j, k) in tgt:
                        full = np.zeros((ny_, nx_))
                        full[ya:yb, xa:xb] = r_[k]
                        Lo_.setdefault((j, k), []).append(bstats(rel(full, xo, yo), tgt[(j, k)]['common'], tgt[(j, k)]['win']))
            del tasks
        inj = np.zeros((ny_, nx_))
        for p_ in parts.values():
            inj = inj + p_
        Xs0_ = X - (inj if w_bg is None else inj * w_bg)
        ML = meas_all(Xs0_)
        del inj
        # leakage of the simulation measured as that of the original
        LsS_ = {}
        # leak_sim: 'SHIFT' (all the counterparts), 'DIFF' (none) or a collection of indices of done
        # (SHIFT for those only: counterparts copied with their own original pixels, whose copy
        # already contains the original patterns next to the source)
        if isinstance(leak_sim, str):
            shift_js = set(j_ for (j_, _) in tgt) if leak_sim.upper() == 'SHIFT' else set()
        else:
            shift_js = set(int(j_) for j_ in leak_sim)
        if shift_js:
            for j in sorted(set(j_ for (j_, _) in tgt) & shift_js):
                if j not in pos:
                    continue
                d = done[j]
                xc_, yc_ = int(pos[j][0]), int(pos[j][1])
                ya, yb, xa, xb = max(0, yc_ - R), min(ny_, yc_ + R + 1), max(0, xc_ - R), min(nx_, xc_ + R + 1)
                tasks = []
                for (sy_, sx_) in shifts:
                    iy_ = (np.arange(ya, yb) - sy_) % ny_
                    ix_ = (np.arange(xa, xb) - sx_) % nx_
                    v_ = valid_s[ya:yb, xa:xb] & valid_s[np.ix_(iy_, ix_)]
                    tasks.append((np.where(v_, Xs0_[np.ix_(iy_, ix_)], 0.), v_, out_mask[ya:yb, xa:xb], (xc_ - xa, yc_ - ya), d['r_core'],
                                  d.get('rlim'), R, fw, half_len, fwhm_x, fwhm_y, pa, psf, iso_navg, seed_))
                for r_ in par_map(_rep_iso_box_task, tasks):
                    if r_ is None:
                        continue
                    for k in KINDS:
                        if (j, k) in tgt:
                            full = np.zeros((ny_, nx_))
                            full[ya:yb, xa:xb] = r_[k]
                            LsS_.setdefault((j, k), []).append(bstats(rel(full, xc_, yc_), tgt[(j, k)]['common'], tgt[(j, k)]['win']))
                del tasks
        del Xs0_
        for q in list(tgt):
            j, k = q
            if q not in Lo_ or j not in ML:
                continue
            T = tgt[q]
            Lo_P = np.median(np.array([p_ for p_, _ in Lo_[q]]), axis=0)
            Lo_A = np.median(np.array([a_ for _, a_ in Lo_[q]]) ** 2, axis=0)
            Ls_P, Ls_a = bstats(rel(ML[j][k], *pos[j]), T['common'], T['win'])
            okb = (T['Po'] > 0) & (T['Po'] - Lo_P >= leak_min[0] * T['Po'])
            oka = (T['Ao'] > 0) & (T['Ao'] ** 2 - Lo_A >= leak_min[0] * T['Ao'] ** 2)
            f_pat = float(np.sum(np.maximum(T['Po'] - Lo_P, 0.)) / max(np.sum(T['Po']), 1e-300))
            leak_t[q] = dict(Lo=Lo_P, Ls=Ls_P, LoA=Lo_A, LsA=Ls_a ** 2, okb=okb, oka=oka, n=len(Lo_[q]), MLrel=rel(ML[j][k], *pos[j]), f_pat=f_pat)
            if q in LsS_:
                leak_t[q]['LsS'] = np.median(np.array([p_ for p_, _ in LsS_[q]]), axis=0)
                leak_t[q]['LsSA'] = np.median(np.array([a_ for _, a_ in LsS_[q]]) ** 2, axis=0)
            # not calibrated if less than leak_min[1] of the detected power is above the leakage (weak patterns: the
            # response of the isolation to the factors is strongly non-linear and the factors did not converge,
            # MKAT cutout 4500-5500 elliptical patterns, 10-41% above the leakage), or if no band qualifies
            if not np.any(okb) or f_pat < leak_min[1]:
                no_band[q] = leak_t[q]
                tgt_po[q] = T['Po']
                tgt.pop(q)
        del ML
        t_leak = time.time() - t_l0
    C = {q: np.ones(4) for q in tgt}
    Aa = {q: np.ones(3) for q in tgt}
    hC = {q: [] for q in tgt}
    hA = {q: [] for q in tgt}
    hist = {q: [] for q in tgt}
    M0 = None

    def profile(q, xc, yc):
        dist = np.hypot(xx_f - xc, yy_f - yc) / fw
        Ar = np.exp(np.interp(np.log(np.maximum(dist, 1e-3)), lac, np.log(Aa[q])))
        w = tgt[q]['own0'] ** 2
        nrm = np.sqrt(np.sum(w * Ar ** 2) / max(np.sum(w), 1e-300))
        return Ar, (nrm if nrm > 0 else 1.)

    def put(q, new_own, new_oth):
        j, k = q
        delta = new_own - own[k][j]
        if new_oth is not None:
            delta = delta + (new_oth - oth[k][j])
            oth[k][j] = new_oth
        X[...] += delta if w_bg is None else delta * w_bg
        parts[k] = parts[k] + delta
        own[k][j] = new_own

    # (with only counterparts not calibrated: one measurement, for the re-isolated patterns of the report)
    n_meas = n_iter + 1 if tgt else 1
    for it in range(n_meas):
        M = meas_all(X)
        if it == 0:
            M0 = M
        for q in tgt:
            j, k = q
            if j not in M:
                continue
            T = tgt[q]
            xc, yc = pos[j]
            Ps, As = bstats(rel(M[j][k], xc, yc), T['common'], T['win'])
            with np.errstate(invalid='ignore', divide='ignore'):
                r = np.where((Ps > 0) & (T['Po'] > 0), Ps / np.where(T['Po'] > 0, T['Po'], 1.), 1.)
                ra0 = np.where((As > 0) & (T['Ao'] > 0), As / np.where(T['Ao'] > 0, T['Ao'], 1.), np.nan)
            r_tot = r
            Lq = leak_t.get(q)
            if Lq is not None:
                # only the part of the patterns. Original: power (variance) of the detected
                # patterns minus the leakage; simulation: power of the DIFFERENCE between the patterns re-isolated with
                # and without the injected patterns (the subtraction of the powers left the cross term between the
                # patterns and structures of the simulation at the same place and scale: LOTSS280, a ring around the
                # simulated source, response to the factors not monotonic). Floor 5% of the original part; bands/
                # annuli without enough patterns: ratio 1 (not used)
                Ro, RoA = T['Po'] - Lq['Lo'], T['Ao'] ** 2 - Lq['LoA']
                if 'LsS' in Lq:
                    # as in the original: re-isolated power minus the leakage
                    # measured on shifted copies of the simulation without the injected patterns
                    Rs, RsA = Ps - Lq['LsS'], As ** 2 - Lq['LsSA']
                    As_p = np.sqrt(np.maximum(RsA, 0.))
                else:
                    Rs, As_p = bstats(rel(M[j][k], xc, yc) - Lq['MLrel'], T['common'], T['win'])
                    RsA = As_p ** 2
                with np.errstate(invalid='ignore', divide='ignore'):
                    r = np.where(Lq['okb'], np.maximum(Rs, 0.05 * Ro) / np.where(Lq['okb'], Ro, 1.), 1.)
                    ra0 = np.where(Lq['oka'] & (As_p > 0), np.sqrt(np.maximum(RsA, 0.05 * RoA) / np.where(Lq['oka'], RoA, 1.)), np.nan)
            if hist[q]:
                hist[q][-1]['M'] = None     # memory: only the last measured map is kept (and M0)
            hist[q].append(dict(C=C[q].copy(), A=Aa[q].copy(), r=r, ra=ra0, M=M[j][k], r_tot=r_tot))
            if it == n_iter:
                continue
            hC[q].append((C[q].copy(), r))
            C[q] = np.clip(C[q] * np.exp(secant(hC[q], r, 2., 1., 6., 2.5)), c_lim[0], c_lim[1])
            if Lq is not None and not np.all(Lq['okb']):
                # gains of the bands without enough patterns: interpolated (log) from the others
                ib_ = np.where(Lq['okb'])[0]
                C[q] = np.exp(np.interp(np.arange(4), ib_, np.log(C[q][ib_])))
            okA = (As > 0) & (T['Ao'] > 0.05 * np.max(T['Ao']))
            if Lq is not None:
                okA = okA & Lq['oka'] & (As_p > 0)
            if np.sum(okA) >= 2:
                ra = np.where(okA, ra0, 1.)
                ra = ra / np.exp(np.mean(np.log(ra[okA])))
                hA[q].append((Aa[q].copy(), ra))
                Aa[q] = np.where(okA, np.clip(Aa[q] * np.exp(secant(hA[q], ra, 1., 0.5, 3., 1.5)), 1. / 3., 3.), Aa[q])
                Aa[q] = Aa[q] / np.exp(np.mean(np.log(Aa[q][okA])))
        if it < n_iter:
            for q in tgt:
                j, k = q
                Ar, nrm = profile(q, *pos[j])
                G = gain(C[q])
                new_own = np.where(out_mask, fft_filter_linear(tgt[q]['own0'], G) * Ar / nrm, 0.)
                new_oth = np.where(out_mask, fft_filter_linear(tgt[q]['oth0'], G), 0.) if tgt[q]['oth0'] is not None else None
                # back into the zone of the patterns
                new_own = new_own * zone_at(j, k, [pos[j]])
                if new_oth is not None:
                    op_ = (oth_pos or {}).get(k, {}).get(j)
                    if op_:
                        new_oth = new_oth * zone_at(j, k, op_)
                put(q, new_own, new_oth)
    for Lq_ in leak_t.values():
        Lq_.pop('MLrel', None)
    # results, 'not calibratable' cases, maps for the report
    lab_b = '>8/4-8/2-4/1-2 beams'
    lab_a = '3-10/10-30/30-60 FWHM'
    # amplitude of the patterns relative to the noise in their zone, original vs simulation: the
    # quantity that matters for the image (a scale band outside +-25% that carries a small part of the power
    # changes it little; J0442, 5 runs: 26-31% vs 28-31% also in the runs 'not converged' in one band)
    Xn_ = None
    if orig_res is not None:
        inj_ = np.zeros((ny_, nx_))
        for p_ in parts.values():
            inj_ = inj_ + p_
        Xn_ = X - (inj_ if w_bg is None else inj_ * w_bg)     # simulation without the injected patterns
        del inj_
    vo_amp = out_mask if valid_o is None else valid_o

    def amp_txt(j, k, redet_):
        if Xn_ is None or redet_ is None:
            return None
        d = done[j]
        zo = (zone_at(j, k, [(int(d['x']), int(d['y']))]) > 0.5) & out_mask
        zs = (zone_at(j, k, [tuple(pos[j])]) > 0.5) & out_mask
        no_, ns_ = zo & vo_amp, zs & valid_s
        if np.sum(no_) < 100 or np.sum(ns_) < 100:
            return None
        rr_ = lambda a_: 1.4826 * float(np.median(np.abs(a_ - np.median(a_))))
        n_o, n_s = rr_(orig_res[no_]), rr_(Xn_[ns_])
        if not (n_o > 0 and n_s > 0):
            return None
        return ('amplitude of the patterns relative to the noise in their zone (rms of the patterns / robust rms, 1.4826 x median absolute '
                'deviation, of the image minus large-scale background and patterns, bright sources masked): original (detected patterns) %.1f%%, '
                'simulation (patterns re-isolated with the same '
                'procedure) %.1f%%, patterns injected in the simulation %.1f%%'
                % (100. * np.std(det_full(j, k)[zo]) / n_o, 100. * np.std(redet_[zs]) / n_s, 100. * np.std(own[k][j][zs]) / n_s))

    for q in tgt:
        j, k = q
        d = done[j]
        T = tgt[q]
        if not hist[q]:
            continue
        hf = hist[q][-1]
        sigb = T['Po'] >= 0.05 * np.sum(T['Po'])
        Lq = leak_t.get(q)
        if Lq is not None:
            sigb = sigb & Lq['okb']     # only the calibrated bands
        # the scale bands outside +-25% are named, with their ratio
        bad_ = [(b_, r_) for b_, s_, r_ in zip(('> 8', '4-8', '2-4', '1-2'), sigb, hf['r']) if s_ and not (0.8 <= r_ <= 1.25)]
        if not bad_:
            status = 'converged (re-isolated / original power within +-25% in every calibrated scale band with >= 5% of the power)'
        else:
            status = ('not converged in the scale band%s %s (re-isolated / original power %s, outside +-25%%)%s'
                      % ('s' if len(bad_) > 1 else '', ', '.join('%s beams' % b_ for b_, _ in bad_), ', '.join('%.2f' % r_ for _, r_ in bad_),
                         '; the other calibrated scale bands with >= 5% of the power within +-25%' if len(bad_) < int(np.sum(sigb)) else ''))
        Cf, Af = hf['C'], hf['A']
        redet = hf['M']
        if np.median(Cf[sigb]) <= 1.05 * c_lim[0] and np.median(hf['r'][sigb]) > 1.5:
            status = ('NOT CALIBRATABLE (the simulation contains around the counterpart more power than the original even with the patterns '
                      'reduced to x%.2f: structures that are not patterns, e.g. a noise halo): patterns restored as injected (factors 1)' % c_lim[0])
            put(q, T['own0'].copy(), (T['oth0'].copy() if T['oth0'] is not None else None))
            Cf, Af = np.ones(4), np.ones(3)
            redet = M0[j][k] if (M0 is not None and j in M0) else redet
            hf = hist[q][0]
        # detected patterns x the same factors (original frame): the injected patterns divided by the factors
        # are compared with the detected ones, the detected ones x factors with the injected ones
        Aa_keep = Aa[q]
        Aa[q] = Af
        Ar_o, _ = profile(q, int(d['x']), int(d['y']))
        _, nrm = profile(q, *pos[j])
        Aa[q] = Aa_keep
        Df = det_full(j, k)
        D_cal = np.where(out_mask, fft_filter_linear(Df, gain(Cf)) * Ar_o / nrm, 0.)
        D_cal = D_cal * zone_at(j, k, [(d['x'], d['y'])])     #
        info[k]['det_delta'] += D_cal - Df
        info[k]['redet'] += redet
        txt = ('counterpart of (x=%d, y=%d) at (x=%d, y=%d): injected = detected x factors per band (%s) %s, x radial profile (%s) %s; '
               're-isolated / isolated in the original: power per band %s, rms per annulus %s -> %s'
               % (d['x'], d['y'], pos[j][0], pos[j][1], lab_b, '/'.join('%.2f' % c_ for c_ in Cf), lab_a, '/'.join('%.2f' % a_ for a_ in Af),
                  '/'.join('%.2f' % r_ for r_ in hf['r']), '/'.join(('%.2f' % r_) if np.isfinite(r_) else '-' for r_ in hf['ra']), status))
        info[k]['notes'].append(txt)
        info[k]['status'].append(status)
        lines.append('%s patterns, %s' % ('radial' if k == 'RAD' else 'elliptical', txt))
        lines.append('   iterations (power per band re-isolated/original%s): ' % (', patterns only' if Lq is not None else '')
                     + ' -> '.join('/'.join('%.2f' % r_ for r_ in h_['r']) for h_ in hist[q]))
        if Lq is not None:
            #
            ltxt = ('leakage of noise and other structures into the isolated patterns (power per band / power of the detected patterns, %s): '
                    'original %s (median of %d shifted copies), simulation %s (simulation without the injected patterns) -> difference not due to '
                    'the patterns, simulation - original: %s; total re-isolated / original power (leakage included) %s; part of the detected power '
                    'above the leakage %.0f%%%s%s'
                    % (lab_b, '/'.join('%.2f' % (a_ / b_) for a_, b_ in zip(Lq['Lo'], T['Po'])), Lq['n'],
                       '/'.join('%.2f' % (a_ / b_) for a_, b_ in zip(Lq['Ls'], T['Po'])),
                       '/'.join('%+.2f' % ((a_ - c_) / b_) for a_, c_, b_ in zip(Lq['Ls'], Lq['Lo'], T['Po'])),
                       '/'.join('%.2f' % r_ for r_ in hf['r_tot']), 100. * Lq['f_pat'],
                       ('' if np.all(Lq['okb']) else '; bands not calibrated (less than %.0f%% of the detected power above the leakage, gains interpolated): %s'
                        % (100. * leak_min[0], ', '.join(b_ for b_, o_ in zip(('>8', '4-8', '2-4', '1-2'), Lq['okb']) if not o_))),
                       ('' if 'LsS' not in Lq else '; leakage of the simulation measured as in the original (shifted copies, used for the factors) %s'
                        % '/'.join('%.2f' % (a_ / b_) for a_, b_ in zip(Lq['LsS'], T['Po'])))))
            lines.append('   ' + ltxt)
            info[k]['notes'].append('   ' + ltxt)
        a_ = amp_txt(j, k, redet)
        if a_:
            lines.append('   ' + a_)
            info[k]['notes'].append('   ' + a_)
    # counterparts not calibrated: too little of the zone of the patterns in common
    for q, fc_ in skipped.items():
        j, k = q
        d = done[j]
        status = ('NOT CALIBRATED (the pixels available around both the original source and its counterpart cover only %.0f%% of the zone of '
                  'the patterns, minimum %.0f%%: the comparison would rest on a strip of the zone): patterns injected without factors (factors 1)'
                  % (100. * fc_, 100. * min_common))
        if M0 is not None and j in M0:
            info[k]['redet'] += M0[j][k]
        txt = 'counterpart of (x=%d, y=%d) at (x=%d, y=%d): %s' % (d['x'], d['y'], pos[j][0], pos[j][1], status)
        info[k]['notes'].append(txt)
        info[k]['status'].append(status)
        lines.append('%s patterns, %s' % ('radial' if k == 'RAD' else 'elliptical', txt))
        a_ = amp_txt(j, k, M0[j][k] if (M0 is not None and j in M0) else None)
        if a_:
            lines.append('   ' + a_)
            info[k]['notes'].append('   ' + a_)
    # counterparts not calibrated: the detected patterns do not exceed the leakage in any band
    for q, Lq in no_band.items():
        j, k = q
        d = done[j]
        status = ('NOT CALIBRATED (patterns too weak: only %.0f%% of the detected power is above the leakage of noise and other structures of '
                  'the original, minimum %.0f%%; leakage / detected power per band %s, %s): patterns injected without factors (factors 1)'
                  % (100. * Lq['f_pat'], 100. * leak_min[1], '/'.join('%.2f' % (a_ / b_) if b_ > 0 else '-' for a_, b_ in zip(Lq['Lo'], tgt_po[q])), lab_b))
        if M0 is not None and j in M0:
            info[k]['redet'] += M0[j][k]
        txt = 'counterpart of (x=%d, y=%d) at (x=%d, y=%d): %s' % (d['x'], d['y'], pos[j][0], pos[j][1], status)
        info[k]['notes'].append(txt)
        info[k]['status'].append(status)
        lines.append('%s patterns, %s' % ('radial' if k == 'RAD' else 'elliptical', txt))
        a_ = amp_txt(j, k, M0[j][k] if (M0 is not None and j in M0) else None)
        if a_:
            lines.append('   ' + a_)
            info[k]['notes'].append('   ' + a_)
    lines.append('%d measurements of the simulated patterns, %.1f s%s' % (n_meas, time.time() - t_start,
                 (' (leakage: %d shifted copies of the original per source + the simulation without the patterns, %.1f s)' % (int(leak_n), t_leak)) if (t_leak > 0) else ''))
    return lines, info


def rep_band_limit(pat, out_mask, psf):
    """Radial/elliptical patterns convolved with the (unit-sum) beam: like any real
    structure of the image they are band-limited by the beam; the strip averages (strips 2 pixels
    wide) also contain noise at sub-beam scales, which in the original image is compensated by the
    rest of the image but not in the simulation (MKAT final image x138 below the beam)."""
    if psf is None or not np.any(pat):
        return pat
    k = np.asarray(psf, dtype=float)
    k = k / np.sum(k)
    out = scipy.signal.fftconvolve(np.where(out_mask, pat, 0.), k, mode='same')
    nrm = scipy.signal.fftconvolve(out_mask.astype(float), k, mode='same')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(out_mask & (nrm > 0.05), out / np.maximum(nrm, 1e-6), 0.)


def _polar_coords(shape, center, axes_ratio=1., pa_deg=0.):
    """Elliptical polar coordinates used by the REP functions (same geometry as
    strip_average_polar()): rho (semi-minor axis of the ellipse through each pixel), u (arc
    length / circumference, 0-1), perimeter P of the ellipse with b=1."""
    ny, nx = shape
    cx, cy = center
    yy, xx = np.indices(shape, dtype=float)
    dx, dy = xx - cx, yy - cy
    ang = np.deg2rad(pa_deg + 90.)
    xr = dx * np.cos(ang) + dy * np.sin(ang)
    yr = -dx * np.sin(ang) + dy * np.cos(ang)
    q = float(axes_ratio)
    rho = np.hypot(xr / q, yr)
    phi = np.mod(np.arctan2(yr, xr / q), 2. * np.pi)
    ph = np.linspace(0., 2. * np.pi, 4097)
    dsd = np.sqrt((q * np.sin(ph)) ** 2 + np.cos(ph) ** 2)
    S = np.concatenate([[0.], np.cumsum(0.5 * (dsd[1:] + dsd[:-1]) * np.diff(ph))])
    P = S[-1]
    u = np.interp(phi, ph, S) / P
    return rho, u, P


def rep_select_sources(srcs_map, img, noise_mask, snr_min=100., n_max=5, fwhm=1., beam_area=1.):
    """Candidate 'cause' sources of the radial/elliptical patterns: connected regions
    of the source map with peak > snr_min x noise sigma (robust, on noise_mask), the n_max
    brightest. Returns a list of dicts: x, y (peak position), peak, flux_sum (sum of the source
    map), flux_norm = peak x beam_area (normalization of the pattern kernel: the source maps of the
    first extraction also contain the peaks of the rings around the bright sources, which inflate
    flux_sum; the cause sources are compact), r_core (radius where the beam profile of the source
    falls to 3 x noise, + 0.5 FWHM)."""
    from scipy.ndimage import maximum as _max, maximum_position as _maxpos, sum as _sum
    lab, n = ndi_label(srcs_map != 0)
    if n == 0 or not np.any(noise_mask):
        return [], np.nan
    v = img[noise_mask]
    sig = 1.4826 * np.median(np.abs(v - np.median(v)))
    idx = np.arange(1, n + 1)
    peak = np.atleast_1d(_max(srcs_map, lab, idx))
    pos = _maxpos(srcs_map, lab, idx)
    fsum = np.atleast_1d(_sum(srcs_map, lab, idx))
    area = np.atleast_1d(_sum(np.ones(srcs_map.shape), lab, idx))
    out = []
    for i in np.argsort(-peak):
        if peak[i] < snr_min * sig or len(out) >= n_max or fsum[i] <= 0:
            break
        # core radius: where the beam profile of the source falls to 3 x noise, + 0.5
        # FWHM. Before: equivalent radius of its segment + 1 FWHM, but the segment of a bright
        # source also contains the inner rings (MKAT: ~30 px instead of ~15): no pattern was
        # isolated/subtracted inside, the inner rings remained in the image (-> bck2, sources,
        # flat noise)
        r_core = 0.5 * fwhm + fwhm * np.sqrt(max(np.log(peak[i] / (3. * sig)), 0.) / (4. * np.log(2.)))
        out.append(dict(x=int(pos[i][1]), y=int(pos[i][0]), peak=float(peak[i]), flux_sum=float(fsum[i]), flux_norm=float(peak[i] * beam_area),
                        r_core=float(r_core), label=int(i + 1)))
    return out, sig


def rep_random_positions(allowed, n, spacing, rng, exclude=(), excl_radius=0.):
    """Up to n random positions (x, y) inside the boolean map
    allowed, at least spacing pixels apart from each other and farther than excl_radius from the
    positions in exclude (list of (x, y))."""
    ok = np.array(allowed, dtype=bool, copy=True)
    ny_, nx_ = ok.shape
    def _block(xc, yc, r):
        r_ = int(np.ceil(r))
        y1, y2, x1, x2 = max(0, yc - r_), min(ny_, yc + r_ + 1), max(0, xc - r_), min(nx_, xc + r_ + 1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        ok[y1:y2, x1:x2] &= ((xx - xc) ** 2 + (yy - yc) ** 2) > r ** 2
    if excl_radius > 0:
        for (xe, ye) in exclude:
            _block(int(xe), int(ye), excl_radius)
    pts = []
    for _ in range(int(n)):
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            break
        k = int(cand[rng.integers(cand.size)])
        yc, xc = divmod(k, nx_)
        pts.append((xc, yc))
        _block(xc, yc, spacing)
    return pts


def rep_isolate_on_sources(img, valid, out_mask, sources, do_rad, do_ell, half_len, fwhm_x, fwhm_y, pa, psf,
                           rmax, factor=1.5, rng=None, n_stop=2, amp_tol=3., n_rc=20, n_rc_min=10, rc_spacing=6., rc_excl=10., rc_allowed=None,
                           n_null_fb=10, rc_annuli=(10., 20., 40.), iso_navg=1, rc_sectors=1, null_debias_nrc=None, null_debias_navg=None):
    """
    Radial/elliptical patterns centred on the bright sources.
    For each source (brightest first) the patterns are isolated (isolate_rep_patterns()) in a
    box of half size rmax around it, on the residual of the patterns of the previous sources,
    with all the sources masked (valid=False); they are band-limited (rep_band_limit()), set to 0
    inside the core of the source (r < r_core, cosine edge of 1 FWHM) and beyond rmax, and kept
    only if significant (separately for radial and elliptical patterns; reference: see below).
    The sources are examined in order of
    decreasing peak until the patterns are no longer detected: a detection must be significant
    (as above) and CONSISTENT with the patterns of the brighter sources: amplitude per unit flux
    within a factor amp_tol of that of the kernel measured so far (rms of the patterns / rms of
    the prediction kernel x flux of the source, in the same pixels) and, scaled to the flux of the
    brighter sources examined WITHOUT detected patterns, below the detection threshold measured
    there. The pixel-by-pixel shape is NOT required to be the same (correlation
    only printed): on real images the patterns of different sources differ in detail
    (direction-dependent errors; MKAT: correlation ~0 between the patterns of different sources,
    amplitude per unit flux within a factor ~2); after n_stop consecutive sources without a
    (consistent) detection, that kind of pattern is no longer searched (radial and elliptical
    independently); sources with too few valid pixels in the box are skipped (not counted).
    Inconsistent patterns are treated as not detected (not subtracted here: if the source is
    above the final threshold its patterns are predicted with the kernel, as for the other
    non-detections).
    Reference for the significance: the SAME measurement centred on
    n_rc random positions of the same image (at least rc_spacing FWHM apart, inside rc_allowed:
    far from the sources; farther than rc_excl FWHM from the other candidate cause sources, whose
    patterns would enter the reference; the exclusion is reduced to rc_excl/2 and 3 FWHM if there
    is no room), on the image after the subtraction of the candidate patterns of the first
    (brightest) examined source (in small images its real patterns would otherwise enter the
    measurements at the random positions), with a core of radius r_core masked as for the source.
    Patterns significant if rms > the MAXIMUM rms at the random positions (false positives ~1 in
    n_rc+1 by construction); the median is the noise level (consistency check (a)). Noise-only copies
    of the box with random Fourier phases are not used as reference (except as fallback, below): they
    are Gaussian, stationary noise: the real structures of the images
    (residuals of sources, faint extended emission, uneven noise, mask edges, artefacts of distant
    sources) enter the strip averages wherever the centre is, but not in the copies; at random
    positions WITHOUT sources the copies gave 'significant patterns' in 19-69% of the cases (J1427,
    MKAT, NVSS, LoTSS), and with 3 copies the decision changed from run to run (J1229: real
    radial patterns of 3C273 rejected in 2 runs of 5). Computed once (at the first measured
    source). If fewer than n_rc_min positions are available (small or mostly masked images):
    fallback to the phase-randomized copies, n_null_fb of them, significant above factor x their
    median (message printed).
    The rms is measured in ANNULI (edges rc_annuli, in FWHM, plus r_core and
    rmax): the rms over the whole box (60 beams) would dilute the patterns concentrated near the source
    in the large outer area of noise (MKAT region, source at x=1666 with clear rings: 3-10 beams
    x2.7 the maximum of the random positions, whole box x1.03 -> 'not detected'). Statistic T = the
    largest ratio over the annuli between the rms and the median rms of the random positions in
    the same annulus, computed in the same way for each random position: significant if T > the
    maximum T of the random positions (the choice of the annulus is included in the reference, so
    the false positives stay ~1 in n_rc+1). The annuli are measured on the RAW strip averages
    (_detect(): no significance weighting, which zeroes many strips with internal random copies and
    makes the statistic unstable), for the sources and for the random positions alike; the isolated
    (weighted) patterns are used only for the subtraction and the kernels.
    """
    rng = np.random.default_rng() if rng is None else rng
    ny, nx = img.shape
    res = np.where(out_mask, img, 0.)
    rad_tot = np.zeros(img.shape)
    ell_tot = np.zeros(img.shape)
    fw = max(fwhm_x, fwhm_y)
    rmax = int(np.ceil(rmax))
    done = []
    examined = []
    active = {'RAD': bool(do_rad), 'ELL': bool(do_ell)}
    miss = {'RAD': 0, 'ELL': 0}

    def _measure(src_img, x0, y0, r_core, do_r, do_e, core_mask=False, rng_=None, navg_=None):
        # patterns isolated in the box of half size rmax around (x0, y0): strip averages, core
        # (r < r_core) and outer edge tapered, band-limited; rms in the box. core_mask=True: disc
        # r < r_core excluded from the averages (random positions: as the masked core of a source)
        ya, yb, xa, xb = max(0, y0 - rmax), min(ny, y0 + rmax + 1), max(0, x0 - rmax), min(nx, x0 + rmax + 1)
        sub = src_img[ya:yb, xa:xb]
        v = valid[ya:yb, xa:xb]
        om = out_mask[ya:yb, xa:xb]
        cen = (x0 - xa, y0 - ya)
        yy, xx = np.indices(sub.shape, dtype=float)
        dist = np.hypot(xx - cen[0], yy - cen[1])
        if core_mask:
            v = v & (dist >= r_core)
        if np.sum(v) < 100:
            return None
        rr, ee = isolate_rep_patterns(np.where(v, sub, 0.), v, om, do_r, do_e, half_len, fwhm_x, fwhm_y, pa,
                                      center=cen, verbose=False, n_avg=(iso_navg if navg_ is None else navg_), rng=(rng if rng_ is None else rng_))
        taper = np.clip((dist - r_core) / fw, 0., 1.)
        taper = 0.5 - 0.5 * np.cos(np.pi * taper)
        # smooth outer edge (3 FWHM): a sharp cut at rmax adds power at sub-beam scales to the
        # pattern-subtracted image (MKAT: x300 below the beam)
        t_out = np.clip((rmax - dist) / (3. * fw), 0., 1.)
        taper = taper * (0.5 - 0.5 * np.cos(np.pi * t_out))
        rr = rep_band_limit(rr * taper, om, psf)
        ee = rep_band_limit(ee * taper, om, psf)
        return dict(box=(ya, yb, xa, xb), sub=sub, v=v, om=om, cen=cen, rr=rr, ee=ee, taper=taper,
                    rms_r=np.std(rr[om]), rms_e=np.std(ee[om]))

    def _detect(src_img, x0, y0, r_core, do_r, do_e, core_mask=False):
        # detection statistic: RAW strip averages (radial, elliptical on the residual
        # of the radial ones, radial again on the residual of the elliptical ones), without the
        # significance weighting of the isolation (which zeroes many strips with internal random
        # copies: sparse, unstable maps; the inner annulus of the random positions varied by x10
        # between similar images); same taper and band limit; rms in annuli measured from the edge
        # of the core: r_core + (0, rc_annuli[0], ...) FWHM up to rmax (the inner annulus is never
        # thin, also around large cores); nan if less than 25% of the area of the annulus is in
        # the image (corners of small images)
        a_ = _detect_args(src_img, x0, y0, r_core, do_r, do_e, core_mask)
        return None if a_ is None else rep_strip_stat(*a_)

    def _detect_args(src_img, x0, y0, r_core, do_r, do_e, core_mask=False):
        # arguments of rep_strip_stat() for _detect() (None: too few valid pixels)
        ya, yb, xa, xb = max(0, y0 - rmax), min(ny, y0 + rmax + 1), max(0, x0 - rmax), min(nx, x0 + rmax + 1)
        sub = src_img[ya:yb, xa:xb]
        v = valid[ya:yb, xa:xb]
        om = out_mask[ya:yb, xa:xb]
        cen = (x0 - xa, y0 - ya)
        yy, xx = np.indices(sub.shape, dtype=float)
        dist = np.hypot(xx - cen[0], yy - cen[1])
        if core_mask:
            v = v & (dist >= r_core)
        if np.sum(v) < 100:
            return None
        return (sub, v, om, cen, r_core, do_r, do_e, half_len, fwhm_x, fwhm_y, pa, psf, rmax, rc_annuli, rc_sectors)

    def _detect_many(calls):
        # the same as [_detect(*c) for c in calls], computed in the worker processes
        # (deterministic: identical results)
        out_, args_, slot_ = [None] * len(calls), [], []
        for i_, c_ in enumerate(calls):
            a_ = _detect_args(*c_)
            if a_ is not None:
                args_.append(a_)
                slot_.append(i_)
        for i_, r_ in zip(slot_, par_map(_rep_strip_stat_task, args_)):
            out_[i_] = r_
        return out_

    def _tstat(ann, med):
        # largest ratio over the annuli between the rms and the median rms of the random positions;
        # annuli with a (numerically) null median are ignored (inside the masked core of the cause
        # source for most random positions, or outside the image: J1229, ratios ~1e15)
        med = np.asarray(med, dtype=float)
        ok_ = np.isfinite(med) & (med > 1e-3 * np.nanmax(np.where(np.isfinite(med), med, 0.)))
        with np.errstate(invalid='ignore', divide='ignore'):
            q_ = np.where(ok_, ann / np.where(ok_, med, 1.), np.nan)
        return float(np.nanmax(q_)) if np.any(np.isfinite(q_)) else 0.

    rc_ref = None   # reference at random positions (null_ref='RANDOM'): None = not computed yet, False = fallback
    for s_ in sources:
        if not (active['RAD'] or active['ELL']):
            break
        y0, x0 = s_['y'], s_['x']
        do_rad_s, do_ell_s = active['RAD'], active['ELL']
        meas_ = _measure(res, x0, y0, s_['r_core'], do_rad_s, do_ell_s)
        if meas_ is None:
            continue
        ya, yb, xa, xb = meas_['box']
        sub, v, om, cen, rr, ee, taper = meas_['sub'], meas_['v'], meas_['om'], meas_['cen'], meas_['rr'], meas_['ee'], meas_['taper']
        rms_r, rms_e = meas_['rms_r'], meas_['rms_e']
        det_ = _detect(res, x0, y0, s_['r_core'], do_rad_s, do_ell_s)
        if det_ is not None:
            meas_.update(det_)
        else:
            meas_.update(ann_r=np.full(len(rc_annuli) + 1, np.nan), ann_e=np.full(len(rc_annuli) + 1, np.nan))
        # reference at random positions of the image (null_ref='RANDOM'), computed once
        if rc_ref is None:
            rc_ref = False
            res_ref = res.copy()
            res_ref[ya:yb, xa:xb] -= np.where(om, rr + ee, 0.)
            allowed = (rc_allowed if rc_allowed is not None else valid) & out_mask
            others = [(c_['x'], c_['y']) for c_ in sources if c_ is not s_]
            pts, ex_used = [], rc_excl
            for ex_used in (rc_excl, 0.5 * rc_excl, 3.):
                pts = rep_random_positions(allowed, n_rc, rc_spacing * fw, rng, others, ex_used * fw)
                if len(pts) >= n_rc_min:
                    break
            if len(pts) >= n_rc_min:
                ref_ = {'RAD': [], 'ELL': []}
                for mc_ in _detect_many([(res_ref, xc_, yc_, s_['r_core'], active['RAD'], active['ELL'], True) for (xc_, yc_) in pts]):
                    if mc_ is not None:
                        ref_['RAD'].append(mc_['ann_r'])
                        ref_['ELL'].append(mc_['ann_e'])
                if len(ref_['RAD']) >= n_rc_min:
                    rc_ref = {}
                    for kind in ('RAD', 'ELL'):
                        A_ = np.array(ref_[kind])
                        with np.errstate(all='ignore'):
                            med_ = np.nanmedian(A_, axis=0)
                        # annuli available at fewer than half of the random positions: not used
                        med_ = np.where(np.sum(np.isfinite(A_), axis=0) >= 0.5 * len(A_), med_, np.nan)
                        T_ = [_tstat(a_, med_) for a_ in A_]
                        # largest ratio of EACH annulus over the random positions (extent of the patterns)
                        with np.errstate(all='ignore'):
                            thr_a_ = np.nanmax(np.where(np.isfinite(med_) & (med_ > 0), A_ / np.where(med_ > 0, med_, 1.), np.nan), axis=0)
                        rc_ref[kind] = dict(med=med_, T=T_, thr=max(T_) if T_ else np.inf, thr_ann=thr_a_)
            # null_debias: the reference is measured on the image minus the
            # patterns isolated around the first source (so that they do not inflate it: in small images
            # they cover all the random positions); the isolated patterns contain also part of the noise,
            # so the reference is biased low. The bias is measured with the SAME operation on a noise-only
            # copy of the image (random Fourier phases: same power spectrum, no coherent patterns):
            # b = median at the random positions of (copy - its isolated patterns) / median of (copy),
            # per annulus; the reference is divided by b (the thresholds, ratios among the random
            # positions, do not change). Separate random generator (seeded from the image): the rest of
            # the analysis is unchanged. Tests (33 images, 13 toys without errors): b = 0.91-0.99 in most
            # images (0.73-0.83 with very strong patterns); detections in the toys without errors 2 of 52
            # (5 without the correction), all the clear detections kept
            deb_txt = ''
            if rc_ref:
                import zlib as _zl
                rng_b = np.random.default_rng(_zl.crc32(np.ascontiguousarray(np.where(valid, res, 0.).astype(np.float32)).tobytes()) ^ 0x5EED)
                x_b = np.where(valid, res - np.mean(res[valid]), 0.)
                ph_b = np.angle(np.fft.fft2(rng_b.standard_normal(x_b.shape)))
                cp_b = np.real(np.fft.ifft2(np.abs(np.fft.fft2(x_b)) * np.exp(1j * ph_b)))
                cp_b = np.where(valid, cp_b, 0.) * np.std(x_b[valid]) / max(np.std(cp_b[valid]), 1e-300)
                # null_debias_nrc / null_debias_navg (REP_NULL_DEBIAS_NRC / _NAVG): fewer random
                # positions and isolations for the factor (a ratio of medians, stable): computing time
                m_b = _measure(cp_b, x0, y0, s_['r_core'], active['RAD'], active['ELL'], rng_=rng_b, navg_=null_debias_navg)
                pts_b = pts[:int(null_debias_nrc)] if null_debias_nrc else pts
                if m_b is not None:
                    cps_b = cp_b.copy()
                    yb1, yb2, xb1, xb2 = m_b['box']
                    cps_b[yb1:yb2, xb1:xb2] -= np.where(m_b['om'], m_b['rr'] + m_b['ee'], 0.)
                    vals_b = {'raw': {'RAD': [], 'ELL': []}, 'sub': {'RAD': [], 'ELL': []}}
                    calls_b = [(lab_b, (im_b, xc_, yc_, s_['r_core'], active['RAD'], active['ELL'], True))
                               for (xc_, yc_) in pts_b for lab_b, im_b in (('raw', cp_b), ('sub', cps_b))]
                    for (lab_b, _), mc_ in zip(calls_b, _detect_many([c_ for _, c_ in calls_b])):
                        if mc_ is not None:
                            vals_b[lab_b]['RAD'].append(mc_['ann_r'])
                            vals_b[lab_b]['ELL'].append(mc_['ann_e'])
                    b_all = {}
                    for kind in ('RAD', 'ELL'):
                        if len(vals_b['raw'][kind]) < min(n_rc_min, len(pts_b)) or len(vals_b['sub'][kind]) < min(n_rc_min, len(pts_b)):
                            continue
                        with np.errstate(all='ignore'):
                            b_ = np.nanmedian(np.array(vals_b['sub'][kind]), axis=0) / np.nanmedian(np.array(vals_b['raw'][kind]), axis=0)
                        b_ = np.where(np.isfinite(b_), np.clip(b_, 0.5, 1.05), 1.)
                        rc_ref[kind]['med'] = rc_ref[kind]['med'] / b_
                        rc_ref[kind]['b'] = b_
                        b_all[kind] = b_
                    if b_all:
                        deb_txt = ('; reference corrected for the noise removed with the patterns (factor per annulus measured on a noise-only copy: radial %s, elliptical %s)'
                                   % ('/'.join('%.2f' % t for t in b_all.get('RAD', [])), '/'.join('%.2f' % t for t in b_all.get('ELL', []))))
            if rc_ref:
                lab_ = ', '.join('%s-%s' % (a_, b_) for a_, b_ in zip(['0'] + ['%g' % t for t in rc_annuli], ['%g' % t for t in rc_annuli] + ['end']))
                print(' [REP] significance reference: the same measurement centred on %d random positions of the image (at least %.0f FWHM apart, '
                      '> %.0f FWHM from the other candidate sources, candidate patterns of the first source subtracted), rms in annuli (%s FWHM from the edge of the core): '
                      'radial median %s, elliptical median %s; statistic T = largest ratio rms / median over the annuli: radial max %.2f, elliptical max %.2f '
                      '(patterns significant if T is above the maximum)'
                      % (len(ref_['RAD']), rc_spacing, ex_used, lab_, ' '.join('%.2g' % t for t in rc_ref['RAD']['med']),
                         ' '.join('%.2g' % t for t in rc_ref['ELL']['med']), rc_ref['RAD']['thr'], rc_ref['ELL']['thr']))
                if deb_txt:
                    print(' [REP]' + deb_txt[1:] + ' (medians above already corrected)')
            else:
                print(' [REP] significance reference: only %d random positions available (< %d; small or mostly masked image) -> '
                      'noise-only copies with random Fourier phases used instead (%d copies)' % (len(pts), n_rc_min, n_null_fb))
        # noise-only copies of the box (random phases of box/local rms, local rms restored)
        sig_r, sig_e = (rms_r > 0) and do_rad_s, (rms_e > 0) and do_ell_s
        nr, ne = [], []
        thr_now = {'RAD': None, 'ELL': None}
        noise_now = {'RAD': 0., 'ELL': 0.}
        t_now = {'RAD': 0., 'ELL': 0.}
        if rc_ref:
            for kind, searched, ann_ in (('RAD', do_rad_s, meas_['ann_r']), ('ELL', do_ell_s, meas_['ann_e'])):
                if searched:
                    thr_now[kind] = rc_ref[kind]['thr']
                    t_now[kind] = _tstat(ann_, rc_ref[kind]['med'])
            sig_r = sig_r and thr_now['RAD'] is not None and t_now['RAD'] > thr_now['RAD']
            sig_e = sig_e and thr_now['ELL'] is not None and t_now['ELL'] > thr_now['ELL']
        elif sig_r or sig_e:
            vv = v.astype(float)
            sl = 2. * fw
            x = np.where(v, sub, 0.)
            # the copies are made from the box after the subtraction of the STRONG
            # patterns (|pattern| > ~0.5 x local rms, soft transition 0.3-0.7): otherwise the power
            # of strong inner rings, spread by the phase randomization, inflates the noise
            # reference and the patterns of the brightest sources are judged not significant
            # (MKAT); weak patterns are not subtracted (conservative reference)
            loc0 = np.sqrt(gaussian_filter(x ** 2, sl) / np.maximum(gaussian_filter(vv, sl), 1e-6))
            pat_ = rr + ee
            with np.errstate(invalid='ignore', divide='ignore'):
                wst = np.clip((np.abs(pat_) / np.maximum(loc0, 1e-300) - 0.3) / 0.4, 0., 1.)
            x = np.where(v, x - wst * pat_, 0.)
            rms_loc = np.sqrt(gaussian_filter(x ** 2, sl) / np.maximum(gaussian_filter(vv, sl), 1e-6))
            rms_loc = np.where(rms_loc > 0, rms_loc, np.median(rms_loc[v]))
            z = np.where(v, x / rms_loc, 0.)
            z = np.where(v, z - np.mean(z[v]), 0.)
            F = np.fft.rfft2(z)
            n_tot = max(1, int(n_null_fb))
            und = {'RAD': sig_r, 'ELL': sig_e}    # still undecided
            for i_c in range(n_tot):
                r = np.fft.irfft2(np.abs(F) * np.exp(2j * np.pi * rng.random(F.shape)), s=sub.shape)
                r = np.where(v, r * rms_loc, 0.)
                r = r * (np.std(x[v]) / max(np.std(r[v]), 1e-300))
                a_, b_ = isolate_rep_patterns(r, v, om, und['RAD'], und['ELL'], half_len, fwhm_x, fwhm_y, pa,
                                              center=cen, verbose=False)
                for kind, lst, pat_c, rms_k in (('RAD', nr, a_, rms_r), ('ELL', ne, b_, rms_e)):
                    if not und[kind]:
                        continue
                    lst.append(np.std(rep_band_limit(pat_c * taper, om, psf)[om]))
                    # bounds of the final median given the copies done so far
                    srt = sorted(lst); m_left = n_tot - len(srt); j_ = n_tot // 2
                    lo_ = srt[j_ - m_left] if j_ - m_left >= 0 else -np.inf
                    hi_ = srt[j_] if j_ < len(srt) else np.inf
                    if rms_k <= factor * lo_:
                        und[kind] = False
                        if kind == 'RAD':
                            sig_r = False
                        else:
                            sig_e = False
                    elif rms_k > factor * hi_:
                        und[kind] = False
                if not (und['RAD'] or und['ELL']):
                    break
        # consistency with the patterns of the brighter sources (sequential mode): amplitude of
        # the measured patterns / amplitude of the prediction of the kernel per unit flux measured
        # so far (x flux of this source), in the pixels where the kernel is measured, within a
        # factor amp_tol; correlation printed (diagnostic)
        cons = {'RAD': [], 'ELL': []}
        for kind, sig, pat, rms_k, nul in (('RAD', sig_r, rr, rms_r, nr), ('ELL', sig_e, ee, rms_e, ne)):
            if not sig:
                continue
            ok = True
            # (a) brighter sources examined WITHOUT detected patterns of this kind: the patterns of
            # this source scaled to their flux (noise-debiased rms x flux ratio) must not exceed
            # the detection threshold measured there (they would have been detected; TGSS:
            # patterns 'detected' around a 135 sigma source, not around the 2700 sigma one)
            rms_db = np.sqrt(max(rms_k ** 2 - (float(np.median(nul)) if nul else 0.) ** 2, 0.))
            for e_ in examined:
                thr_b = e_['thr'][kind]
                if e_[kind][0] and not e_[kind][1] and thr_b is not None and thr_b > 0 and e_['flux_norm'] > s_['flux_norm']:
                    if rc_ref:
                        # statistic T of the patterns of this source scaled to the flux of the
                        # brighter source (noise-debiased amplitude in each annulus x flux ratio)
                        med_ = rc_ref[kind]['med']; ann_ = meas_['ann_r'] if kind == 'RAD' else meas_['ann_e']
                        f_ = e_['flux_norm'] / s_['flux_norm']
                        with np.errstate(invalid='ignore'):
                            sc_ = np.sqrt(med_ ** 2 + f_ ** 2 * np.clip(ann_ ** 2 - med_ ** 2, 0., None))
                        q_ = _tstat(sc_, med_) / thr_b
                    else:
                        q_ = rms_db * e_['flux_norm'] / s_['flux_norm'] / thr_b
                    if q_ > 1.:
                        ok = False
                        cons[kind].append('scaled to the brighter source at (x=%d, y=%d) without detection: x%.1f its detection threshold -> inconsistent' % (e_['x'], e_['y'], q_))
                        break
            # (b) brighter sources WITH detected patterns: amplitude per unit flux within a factor
            # amp_tol of the prediction of the kernel measured so far (correlation: diagnostic)
            if ok and any(d_['sig_r' if kind == 'RAD' else 'sig_e'] for d_ in done):
                k_, cov_, _ = rep_build_kernel(done, kind, rmax)
                sl_ = (slice(ya - y0 + rmax, yb - y0 + rmax), slice(xa - x0 + rmax, xb - x0 + rmax))
                pred = k_[sl_] * s_['flux_norm']
                m_ = om & cov_[sl_] & (taper > 0)
                if np.sum(m_) >= 100 and np.std(pred[m_]) > 0:
                    c_ = np.corrcoef(pat[m_], pred[m_])[0, 1]
                    a_ = np.std(pat[m_]) / np.std(pred[m_])
                    ok = (1. / amp_tol <= a_ <= amp_tol)
                    cons[kind].append('vs brighter sources: amplitude per unit flux ratio %.2f%s, corr %.2f' % (a_, '' if ok else ' -> inconsistent', c_))
            if not ok:
                if kind == 'RAD':
                    sig_r = False
                else:
                    sig_e = False
        if not sig_r:
            rr[:] = 0.
        if not sig_e:
            ee[:] = 0.
        # The patterns of a source are kept only out
        # to the outer edge of the outermost annulus where they are significant (rms / median of the
        # random positions above the threshold), with a smooth taper over 3 FWHM beyond it. Farther
        # structures (J1229: background streaks in one corner of the image, 90-150 pix from the source)
        # are not patterns of the source: they stay in the image (background, simulated statistically);
        # isolated as patterns, the simulation would spread them into a ring around the source
        ext_txt = {'RAD': '', 'ELL': ''}
        rlim_src = {'RAD': None, 'ELL': None}   # extent of the patterns (pix), None = whole box
        ext_q = {'RAD': '', 'ELL': ''}
        not_src = {'RAD': False, 'ELL': False}
        if rc_ref:
            edges_x = [s_['r_core']] + [min(s_['r_core'] + a_ * fw, rmax) for a_ in rc_annuli] + [rmax + 1.]
            dist_x = np.hypot(*np.meshgrid(np.arange(rr.shape[1]) - cen[0], np.arange(rr.shape[0]) - cen[1]))
            for kind, sig, ann_ in (('RAD', sig_r, meas_['ann_r']), ('ELL', sig_e, meas_['ann_e'])):
                if not sig or thr_now[kind] is None:
                    continue
                med_ = np.asarray(rc_ref[kind]['med'], dtype=float)
                with np.errstate(invalid='ignore', divide='ignore'):
                    q_ = np.where(np.isfinite(med_) & (med_ > 0), np.asarray(ann_, dtype=float) / np.where(med_ > 0, med_, 1.), np.nan)
                # ext_thr='ANNULUS': each annulus compared with the largest ratio of THAT annulus at the
                # random positions; 'T' = with the detection threshold (largest ratio over all the annuli)
                thr_x = np.asarray(rc_ref[kind]['thr_ann'], dtype=float)
                idx_ = [i_ for i_ in range(len(q_)) if np.isfinite(q_[i_]) and np.isfinite(thr_x[i_]) and q_[i_] > thr_x[i_]]
                ext_q[kind] = ' annuli %s vs %s' % ('/'.join('%.2f' % t for t in q_), '/'.join('%.2f' % t for t in thr_x))
                # ext_inner: the patterns of a source start at the source. The
                # first available annulus (next to the core) must be significant, and the extent is the run of
                # CONSECUTIVE significant annuli from it; otherwise the excess is not attributed to the source
                # (J1229: radial ratios 1.17/1.33/1.21 vs 1.22/1.15/1.11, i.e. only background streaks 80-130
                # pix from the source; isolated as 'radial patterns', a ring of blobs in the simulation)
                fin_ = [i_ for i_ in range(len(q_)) if np.isfinite(q_[i_]) and np.isfinite(thr_x[i_])]
                if not fin_ or fin_[0] not in idx_:
                    not_src[kind] = True
                    ext_txt[kind] = ' (significant only away from the source:%s; not attributed to it)' % ext_q[kind]
                    continue
                run_ = fin_[0]
                while (run_ + 1) in idx_:
                    run_ += 1
                idx_ = list(range(fin_[0], run_ + 1))
                if not idx_:
                    continue
                r_lim = edges_x[max(idx_) + 1]
                if r_lim < rmax:
                    rlim_src[kind] = float(r_lim)
                    w_ext = 0.5 + 0.5 * np.cos(np.pi * np.clip((dist_x - r_lim) / (3. * fw), 0., 1.))
                    if kind == 'RAD':
                        rr = rr * w_ext
                    else:
                        ee = ee * w_ext
                    ext_txt[kind] = ' (kept out to %.0f FWHM from the source:%s)' % (r_lim / fw, ext_q[kind])
                else:
                    ext_txt[kind] = ' (kept over the whole box:%s)' % ext_q[kind]
            if not_src['RAD']:
                sig_r = False
                rr[:] = 0.
            if not_src['ELL']:
                sig_e = False
                ee[:] = 0.
        def _cs(kind):
            return (' [' + '; '.join(cons[kind]) + ']') if cons[kind] else ''
        if rc_ref:
            def _rf(kind):
                ann_ = meas_['ann_r'] if kind == 'RAD' else meas_['ann_e']
                return ('(rms in annuli %s; T = %.2f, maximum of the random positions %.2f)'
                        % (' '.join('%.2g' % t for t in ann_), t_now[kind], thr_now[kind])) if thr_now[kind] is not None else ''
            txt_r = ('rms %.3g %s -> %s%s%s' % (rms_r, _rf('RAD'), 'significant' if sig_r else 'none', ext_txt['RAD'], _cs('RAD'))) if do_rad_s else 'not searched'
            txt_e = ('rms %.3g %s -> %s%s%s' % (rms_e, _rf('ELL'), 'significant' if sig_e else 'none', ext_txt['ELL'], _cs('ELL'))) if do_ell_s else 'not searched'
        else:
            txt_r = ('rms %.3g (noise-only copies: %s) -> %s%s' % (rms_r, ', '.join('%.2g' % t for t in nr), 'significant' if sig_r else 'none', _cs('RAD'))) if do_rad_s else 'not searched'
            txt_e = ('rms %.3g (copies: %s) -> %s%s' % (rms_e, ', '.join('%.2g' % t for t in ne), 'significant' if sig_e else 'none', _cs('ELL'))) if do_ell_s else 'not searched'
        print(' [REP] source at (x=%d, y=%d), peak %.3g: radial patterns %s; elliptical %s' % (x0, y0, s_['peak'], txt_r, txt_e))
        # detection threshold of this source (rms of the patterns that would have been significant)
        if rc_ref:
            thr_s = dict(thr_now)
        else:
            _ref = (lambda l_: float(np.median(l_)))
            thr_s = {'RAD': (factor * _ref(nr)) if (do_rad_s and nr) else None, 'ELL': (factor * _ref(ne)) if (do_ell_s and ne) else None}
        examined.append(dict(peak=s_['peak'], x=x0, y=y0, flux_norm=s_['flux_norm'], thr=thr_s, RAD=(do_rad_s, bool(sig_r)), ELL=(do_ell_s, bool(sig_e))))
        for kind, searched, sig in (('RAD', do_rad_s, sig_r), ('ELL', do_ell_s, sig_e)):
            if not searched:
                continue
            miss[kind] = 0 if sig else miss[kind] + 1
            if miss[kind] >= n_stop:
                active[kind] = False
                print(' [REP] %s patterns: not detected around %d consecutive sources -> search stopped (fainter sources: patterns below the noise)'
                      % ('radial' if kind == 'RAD' else 'elliptical', n_stop))
        if sig_r or sig_e:
            rad_tot[ya:yb, xa:xb] += rr
            ell_tot[ya:yb, xa:xb] += ee
            res[ya:yb, xa:xb] -= np.where(om, rr + ee, 0.)
            d = dict(s_)
            d.update(box=(ya, yb, xa, xb), cen=cen, rad=rr, ell=ee, om=om, sig_r=sig_r, sig_e=sig_e, rlim=rlim_src,
                     det_ann={'RAD': meas_.get('ann_r'), 'ELL': meas_.get('ann_e')},
                     det_med=({'RAD': rc_ref['RAD']['med'], 'ELL': rc_ref['ELL']['med']} if rc_ref else {}),
                     det_edges=[s_['r_core']] + [min(s_['r_core'] + a_ * fw, rmax) for a_ in rc_annuli] + [rmax + 1.])
            done.append(d)
    return rad_tot, ell_tot, done, examined


def rep_nearest_source(done, kind, flux):
    """Index in done of the source with its own pattern kernel of
    this kind ('kern_meas') nearest in flux (log) to flux (peak x beam area); None if none."""
    best, dbest = None, np.inf
    for j, d in enumerate(done):
        if kind not in d.get('kern_meas', {}):
            continue
        dd = abs(np.log(max(flux, 1e-300)) - np.log(max(d['flux_norm'], 1e-300)))
        if dd < dbest:
            best, dbest = j, dd
    return best


def rep_noise_halos(rms_map, valid, done, fwhm, r_box, rms_min=1.1):
    """Excess of the local noise variance around the sources with
    detected radial/elliptical patterns (artefacts that are neither rays nor rings: they stay in the
    noise and raise the local RMS map). For each source of done with significant patterns: median
    of rms_map^2 in rings 1 FWHM wide out to the extent of its patterns (+ 3 FWHM taper), minus the
    base level B = median of rms_map^2 in a reference ring just outside (fallback: outside all the
    halos; skipped if the halos cover almost the whole image). Excess = max(profile - B, 0),
    smoothed over 1 ring; kept only if, in at least one of the rings 3-10, 10-30, 30-60 FWHM (within
    the extent), the noise rms is >= rms_min x that of the reference (sqrt(1 + mean X / B)): toys
    without calibration errors and the MKAT cutout <= 1.07, sources with clear artefacts >= 1.15
    (a mean over the whole extent diluted halos concentrated next to the source: TOY_DD x1.43 at
    3-10 FWHM rejected, a toy without errors accepted).
    Returns {index in done: dict(r=ring centres [pix], X=excess variance, B, R)}, log lines."""
    from scipy.ndimage import gaussian_filter1d as _g1
    ny, nx = rms_map.shape
    fw = max(float(fwhm), 1.)
    var = np.where(valid, np.asarray(rms_map, dtype=float) ** 2, np.nan)
    srcs = []
    for j, d in enumerate(done):
        kinds = [k for k, key in (('RAD', 'sig_r'), ('ELL', 'sig_e')) if d.get(key)]
        if not kinds:
            continue
        rl = [d.get('rlim', {}).get(k) for k in kinds]
        R = float(r_box) if any(r_ is None for r_ in rl) else min(max(rl), float(r_box))
        srcs.append((j, float(d['x']), float(d['y']), R))
    halos, lines = {}, []
    if not srcs:
        return halos, lines
    yy, xx = np.ogrid[:ny, :nx]
    far = np.array(valid, dtype=bool)
    for (_, x, y, R) in srcs:
        far &= np.hypot(xx - x, yy - y) >= R + 3. * fw
    n_min = int(20 * 1.1331 * fw * fw)
    for (j, x, y, R) in srcs:
        r_out = R + 3. * fw + max(10. * fw, 0.25 * R)
        ya, yb = max(int(y - r_out), 0), min(int(y + r_out) + 2, ny)
        xa, xb = max(int(x - r_out), 0), min(int(x + r_out) + 2, nx)
        dd = np.hypot(np.arange(xa, xb)[None, :] - x, np.arange(ya, yb)[:, None] - y)
        vv = np.array(valid[ya:yb, xa:xb], dtype=bool)
        vb = var[ya:yb, xa:xb]
        ref = vv & (dd >= R + 3. * fw) & (dd < r_out) & far[ya:yb, xa:xb]
        if np.sum(ref) >= n_min:
            B, ref_txt = float(np.median(vb[ref])), 'ring around it'
        elif np.sum(far) >= n_min:
            B, ref_txt = float(np.nanmedian(var[far])), 'image outside the halos'
        else:
            lines.append('source at (x=%d, y=%d): its surroundings cover almost the whole image, no reference level -> not moved' % (x, y))
            continue
        edges = np.arange(0., R + 4. * fw, fw)
        rc = 0.5 * (edges[:-1] + edges[1:])
        P = np.full(len(rc), np.nan)
        for i in range(len(rc)):
            m = vv & (dd >= edges[i]) & (dd < edges[i + 1])
            if np.sum(m) >= 5:
                P[i] = np.median(vb[m])
        ok = np.isfinite(P)
        if np.sum(ok) < 3:
            lines.append('source at (x=%d, y=%d): too few valid pixels around it -> not moved' % (x, y))
            continue
        P = np.interp(rc, rc[ok], P[ok])
        X = _g1(np.maximum(P - B, 0.), 1.)
        X *= 0.5 + 0.5 * np.cos(np.pi * np.clip((rc - R) / (3. * fw), 0., 1.))
        def _ratio(a_, b_):
            m_ = (rc >= a_ * fw) & (rc < b_ * fw) & (rc <= R)
            return np.sqrt(1. + np.mean(X[m_]) / B) if np.any(m_) else np.nan
        rmax_ = np.nanmax([_ratio(3, 10), _ratio(10, 30), _ratio(30, 60)])
        txt = ('source at (x=%d, y=%d): local noise rms / level around it (%s) = %.2f at 3-10 FWHM, %.2f at 10-30 FWHM, %.2f at 30-60 FWHM; extent %.0f FWHM'
               % (x, y, ref_txt, _ratio(3, 10), _ratio(10, 30), _ratio(30, 60), R / fw))
        if not (rmax_ >= rms_min):
            lines.append(txt + ' -> excess below %.2f in all the rings, not moved' % rms_min)
            continue
        halos[j] = dict(r=rc, X=X, B=B, R=R)
        lines.append(txt + ' -> moved with the source')
    return halos, lines


def noise_halo_map(shape, items, fwhm):
    """Map of the excess noise variance: sum over items (x, y, w,
    halo) of w x halo['X'](distance from (x, y)) (rep_noise_halos)."""
    ny, nx = shape
    fw = max(float(fwhm), 1.)
    H = np.zeros(shape)
    for (x, y, w, h) in items:
        if w <= 0:
            continue
        rr_ = h['r'][-1] + fw
        ya, yb = max(int(y - rr_), 0), min(int(y + rr_) + 2, ny)
        xa, xb = max(int(x - rr_), 0), min(int(x + rr_) + 2, nx)
        if ya >= yb or xa >= xb:
            continue
        dd = np.hypot(np.arange(xa, xb)[None, :] - x, np.arange(ya, yb)[:, None] - y)
        H[ya:yb, xa:xb] += w * np.interp(dd, h['r'], h['X'], right=0.)
    return H


def noise_halo_nearest(halos, done, flux):
    """Index (in done) of the source with a noise halo nearest in flux (log) to flux
    (peak x beam area); None if none."""
    best, dbest = None, np.inf
    for j in halos:
        dd = abs(np.log(max(flux, 1e-300)) - np.log(max(done[j]['flux_norm'], 1e-300)))
        if dd < dbest:
            best, dbest = j, dd
    return best


def rep_build_kernel(done, kind, rmax):
    """Pattern kernel per unit flux: patterns of each source
    divided by its flux_norm (peak x beam area), aligned on the source position and averaged
    with weights flux_norm^2 (only where measured). Applied by convolution with the map of the
    simulated sources (sum of a point source map = peak x beam area). Returns kernel, coverage (bool), weight sum,
    core radius (max over the sources used)."""
    rmax = int(np.ceil(rmax))
    n = 2 * rmax + 1
    num = np.zeros((n, n))
    den = np.zeros((n, n))
    r_core = 0.
    for d in done:
        if (kind == 'RAD' and not d['sig_r']) or (kind == 'ELL' and not d['sig_e']):
            continue
        pat = d['rad'] if kind == 'RAD' else d['ell']
        ya, yb, xa, xb = d['box']
        oy, ox = rmax - (d['y'] - ya), rmax - (d['x'] - xa)
        w = d['flux_norm'] ** 2
        num[oy:oy + (yb - ya), ox:ox + (xb - xa)] += w * np.where(d['om'], pat, 0.) / d['flux_norm']
        den[oy:oy + (yb - ya), ox:ox + (xb - xa)] += w * d['om']
        r_core = max(r_core, d['r_core'])
    with np.errstate(invalid='ignore', divide='ignore'):
        k = np.where(den > 0, num / den, 0.)
    yy, xx = np.indices(k.shape, dtype=float)
    cover = (den > 0) & (np.hypot(xx - rmax, yy - rmax) <= rmax)
    return np.where(cover, k, 0.), cover, r_core


def rep_extend_kernel(k, cover, kind, axes_ratio, pa_deg, fwhm, r_core, simulate=False, rng=None, r_lim=None, sim_clip=0., ell_arc=0., ell_arc_restore=True):
    """
    Model extension of a pattern kernel beyond the region where it was measured
    (image borders around the cause sources), so that it can be applied to simulated sources at
    any position (also with REP_TYPE=Original), and simulated version of it (REP_TYPE=Simulate).
    Polar coordinates around the kernel centre (ellipses with the beam shape for 'ELL', circles
    for 'RAD'); for each direction u, beyond the last measured radius rho_lim(u):
      value(rho) = N(rho_m) x E_ext(rho),   N = k / E (pattern normalized by its envelope),
    rho_m = mirror reflection of rho into the measured interval of that direction (continuous at
    the border, same local radial structure: rings continue as rings, rays as rays), E_ext = power-law
    fit (log-log) of the envelope E(rho) (rms over the directions) in the outer half of the
    measured radii. simulate=True: random Fourier phases along rho (ELL, the same for all the
    directions) or along u (RAD, the same for all the radii), envelope restored.
    Elliptical patterns: one limit radius for all the directions: the largest radius (beyond the one
    with the widest coverage) at which at least half of that coverage is measured along the ellipse
    (missing directions interpolated along the ellipse, as elliptical patterns are coherent along it);
    beyond it, all the directions are mirrored at the same radius: rings continue as rings (mirrored at
    the last measured radius of each direction, which follows the square border of the image, the rings
    would become straight segments crossing at the corners: 'star' patterns, J1427).
    Radial patterns keep the limit of each direction (rays continue as rays at any limit).
    """
    rng = np.random.default_rng() if rng is None else rng
    n = k.shape[0]
    c = (n - 1) / 2.
    q = axes_ratio if kind == 'ELL' else 1.
    pa = pa_deg if kind == 'ELL' else 0.
    rho, u, P = _polar_coords(k.shape, (c, c), q, pa)
    rmax_k = rho[np.hypot(*np.meshgrid(np.arange(n) - c, np.arange(n) - c)) <= c].max()
    Nr = int(np.ceil(rmax_k)) + 2
    Nu = int(np.clip(np.ceil(P * rmax_k), 64, 4096))
    kb = np.rint(rho).astype(np.int64)
    jb = np.floor(u * Nu).astype(np.int64) % Nu
    idx = kb * Nu + jb
    sel = cover & (rho >= r_core)
    Ssum = np.bincount(idx[sel], weights=k[sel], minlength=Nr * Nu).reshape(Nr, Nu)
    Ccnt = np.bincount(idx[sel], minlength=Nr * Nu).reshape(Nr, Nu)
    if Ccnt.sum() == 0:
        return np.zeros_like(k)
    # last measured radius in each direction (column), first radius (core)
    has = Ccnt > 0
    M = np.zeros((Nr, Nu))
    jj = np.arange(Nu)
    for r in range(Nr):      # fill the empty bins of each row inside the measured directions
        f = has[r]
        if np.any(f):
            M[r] = np.interp(jj, jj[f], Ssum[r, f] / Ccnt[r, f], period=Nu)
    rows_any = np.where(has.any(axis=1))[0]
    r0 = int(max(np.ceil(r_core), rows_any.min()))
    # coverage per row and per direction: smooth along u the has-map to decide the measured span
    from scipy.ndimage import maximum_filter1d
    cov = maximum_filter1d(has.astype(np.uint8), size=max(3, Nu // 90), axis=1, mode='wrap') > 0
    rlim = np.full(Nu, r0)
    for j in range(Nu):
        rr = np.where(cov[:, j])[0]
        if rr.size:
            rlim[j] = rr.max()
    if kind == 'ELL':
        # fraction of the directions measured at each radius; common limit = last radius (beyond
        # the radius of the widest coverage) with at least half of the widest coverage
        fcov = cov.mean(axis=1)
        fcov[:r0] = 0.
        if fcov.max() > 0:
            r_best = int(np.argmax(fcov))
            low = np.where(fcov[r_best:] < 0.5 * fcov.max())[0]
            rl = r_best + int(low[0]) - 1 if low.size else int(np.where(fcov > 0)[0].max())
            rlim[:] = max(rl, r0)
    # envelope
    # robust envelope sqrt(median(M^2)/0.455) (= rms for Gaussian values): a strong structure in a
    # few directions (J1229: background streaks in one corner) does not set the amplitude of ALL the
    # directions at that radius (with the rms, the simulated kernel had a ring of strong blobs at
    # 100-130 pix around the source)
    E = np.array([np.sqrt(np.median(M[r, cov[r]] ** 2) / 0.4549) if np.any(cov[r]) else np.nan for r in range(Nr)])
    good = np.isfinite(E) & (E > 0) & (np.arange(Nr) >= r0)
    if np.sum(good) < 5:
        return np.zeros_like(k)
    rg = np.arange(Nr)[good]
    Es = np.exp(gaussian_filter1d_nan(np.log(E[good]), max(1., fwhm)))
    rmeas = int(np.median(rlim))
    fit = (rg >= max(r0 + 2, rmeas / 2.)) & (rg <= rmeas)
    if np.sum(fit) >= 3:
        b, a = np.polyfit(np.log(rg[fit]), np.log(Es[fit]), 1)
        b = min(b, 0.)
    else:
        b, a = 0., np.log(np.median(Es))
    Eext = np.full(Nr, np.nan)
    Eext[rg] = Es
    rr_all = np.arange(Nr, dtype=float)
    beyond = ~np.isfinite(Eext) & (rr_all > r0)
    Eext[beyond] = np.exp(a + b * np.log(np.maximum(rr_all[beyond], 1.)))
    Eext[~np.isfinite(Eext)] = 0.
    if r_lim is not None and np.isfinite(r_lim):
        Eext[np.arange(Nr) > (r_lim + 3. * max(fwhm, 1.))] = 0.
    with np.errstate(invalid='ignore', divide='ignore'):
        N = np.where(Eext[:, None] > 0, M / Eext[:, None], 0.)
    # mirror continuation of each direction beyond its measured radius
    Mx = np.copy(M)
    for j in range(Nu):
        lo, hi = r0, rlim[j]
        if hi - lo < 2:
            continue
        L = hi - lo
        rr = np.arange(hi + 1, Nr)
        t = np.mod(rr - lo, 2 * L)
        rm = np.where(t <= L, lo + t, lo + 2 * L - t).astype(int)
        Mx[hi + 1:, j] = N[rm, j] * Eext[hi + 1:]
    Mx[:r0] = 0.
    if simulate:
        Nn = np.where(Eext[:, None] > 0, Mx / np.where(Eext[:, None] > 0, Eext[:, None], 1.), 0.)
        # sim_clip (REP_SIM_CLIP): soft limit (c x tanh(N / c)) of the pattern normalized by
        # its envelope before the random phases. The random phases, the same for all the directions,
        # spread the content of each direction along ALL its radii (ELL) or around ALL its angles (RAD):
        # a few directions with values up to 10x the envelope next to the core (MKAT region, J1427)
        # became a band of strong blobs across the simulated source; 0 = no limit
        if sim_clip > 0:
            Nn = sim_clip * np.tanh(Nn / sim_clip)
        if kind == 'ELL':
            F = np.fft.rfft(Nn, n=2 * Nr, axis=0)
            ph = np.exp(2j * np.pi * rng.random(F.shape[0]))[:, None]
            ph[0] = 1.
            Ms = np.fft.irfft(F * ph, n=2 * Nr, axis=0)[:Nr]
        else:
            F = np.fft.rfft(Nn, axis=1)
            ph = np.exp(2j * np.pi * rng.random(F.shape[1]))[None, :]
            ph[:, 0] = 1.
            Ms = np.fft.irfft(F * ph, n=Nu, axis=1)
        # ell_arc (REP_SIM_ELL_ARC, FWHM), only for 'ELL': each simulated ring smoothed along
        # its circumference over a FIXED arc length (Gaussian sigma = ell_arc x FWHM, in pixels), then the
        # power lost restored with a factor smooth in the radius. The random phases along rho move the
        # structure of each direction to other radii: an arc 20-30 pix long at large radius became, next
        # to the core, a wedge narrower than the beam (beam-size 'checkerboard' blobs around the
        # simulated source: J0215, J1427). Near the core the smoothing rebuilds whole rings (as in the
        # measured patterns), far away it keeps the arcs; 0 = no smoothing
        if kind == 'ELL' and ell_arc > 0:
            from scipy.ndimage import gaussian_filter1d as _g1
            Ms0 = Ms.copy()
            for r_ in range(max(r0, 1), Nr):
                sb_ = ell_arc * max(fwhm, 1.) / (P * r_) * Nu
                if sb_ > 0.3:
                    Ms[r_] = _g1(Ms[r_], min(sb_, float(Nu)), mode='wrap')
            # ell_arc_restore=False (REP_SIM_ELL_ARC_RESTORE): the power removed by the
            # smoothing (the part NOT coherent along the rings) is not restored by amplifying the
            # coherent part (rings more complete than the original ones: closure test TOY_DD
            # elliptical T 3.09 -> 5.10); the amplitude is set afterwards
            if ell_arc_restore:
                wr_ = max(1., 3. * fwhm / 2.3548)
                num_ = _g1(np.mean(Ms ** 2, axis=1), wr_)
                den_ = _g1(np.mean(Ms0 ** 2, axis=1), wr_)
                Ms = Ms * np.sqrt(np.where(num_ > 0, den_ / np.where(num_ > 0, num_, 1.), 0.))[:, None]
        # normalized field -> unit rms per row, then envelope
        # only for 'ELL': ONE normalization for all the rows (radii) where the envelope is defined.
        # Rings oscillate along rho: normalized per row, the rows at the zero crossings between two
        # rings (values ~0 in all the directions) would be amplified to the full envelope, i.e. whatever
        # small residual is there (J1427: vertical band of 'checkerboard' blobs across the simulated
        # source, rings broken). The envelope (Eext) keeps
        # the trend with the radius; the normalized field with random phases is stationary along rho
        if kind == 'ELL':
            ok_rows = (Eext > 0) & (np.arange(Nr) >= r0)
            rs_g = np.sqrt(np.mean(Ms[ok_rows] ** 2)) if np.any(ok_rows) else 0.
            rs = np.full(Nr, rs_g)
        else:
            rs = np.sqrt(np.mean(Ms ** 2, axis=1))
        Mx = np.where(rs[:, None] > 0, Ms / np.where(rs[:, None] > 0, rs[:, None], 1.), 0.) * Eext[:, None]
        Mx[:r0] = 0.
    model = Mx[np.clip(kb, 0, Nr - 1), jb]
    # modelled/simulated kernel: smooth edges at the core (1 FWHM) and at the kernel radius
    # (3 FWHM), then ONE beam smoothing (nearest-bin resampling from the polar grid, edges)
    tap = np.clip((rho - r_core) / max(fwhm, 1.), 0., 1.)
    dist_k = np.hypot(*np.meshgrid(np.arange(n) - c, np.arange(n) - c))
    t_out = np.clip((c - dist_k) / (3. * max(fwhm, 1.)), 0., 1.)
    model = model * (0.5 - 0.5 * np.cos(np.pi * tap)) * (0.5 - 0.5 * np.cos(np.pi * t_out))
    model = gaussian_filter(model, max(fwhm, 1.) / 2.3548)
    # r_lim: the patterns of the source were kept only out to
    # r_lim (pix; taper over 3 FWHM beyond); the kernel (measured, model or simulated) follows the
    # same limit. Before, beyond the truncation the model filled the box (60 FWHM) with a constant
    # envelope, and the rms rescaling of the simulated kernel then lowered the patterns near the
    # source (MKAT region: elliptical x0.25 within 10 FWHM, present out to 60 FWHM)
    w_lim = 1.
    if r_lim is not None and np.isfinite(r_lim):
        w_lim = 0.5 + 0.5 * np.cos(np.pi * np.clip((dist_k - r_lim) / (3. * max(fwhm, 1.)), 0., 1.))
    every_ = np.ones(model.shape, dtype=bool)
    model = model - rep_ring_mean(model, every_, (c, c), axes_ratio, pa_deg)
    if simulate:
        return model * w_lim
    # measured kernel kept as it is where measured (already band-limited and tapered); the
    # model only outside, blended over 1 FWHM at the border of the measured region
    from scipy.ndimage import distance_transform_edt as _edt
    wm = np.clip(_edt(cover) / max(fwhm, 1.), 0., 1.)
    km_ = wm * k + (1. - wm) * model
    km_ = km_ - rep_ring_mean(km_, every_, (c, c), axes_ratio, pa_deg)
    return km_ * w_lim


def gaussian_filter1d_nan(y, sigma):
    """Gaussian smoothing of a 1D array (helper of rep_extend_kernel())."""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(y, sigma, mode='nearest')


# read image header and data
def read_fits_image(image_name):
    """
    Reads a FITS image and returns the data and header
    as separate variables.
    -----------
    PARAMETERS:
    image_name : str
        The file path of the FITS image.
    -----------
    RETURNS:
    data : numpy.ndarray
        The data array of the FITS image.
    header : astropy.io.fits.header.Header
        The header of the FITS image.
    --------
    CALL THIS FUNCTION AS FOLLOWS:
    data, header = read_fits_image('/path/to/fits/image.fits')
    """
    with fits.open(image_name) as hdulist:
        data = hdulist[0].data
        header = hdulist[0].header
    return data, header


def get_keyword_value(header, keyword):
    """
    Get the value of a keyword in a fits header, handling HISTORY entries as well.

    Parameters:
        header (astropy.io.fits.Header): The header object to search for the keyword.
        keyword (str): The name of the keyword to search for.

    Returns:
        The value of the keyword (str, float, int, etc.) or None if the keyword is not found.
    """
    # Try to get the keyword value from the header normally
    value = header.get(keyword)

    if value is None:
        # If the keyword isn't found in the header, look for it in the HISTORY entries

        for card in header.cards:
            if card.keyword.startswith('HISTORY'):
                print (card)
                imax=np.size(card)
                for ii in range(imax):
                    print(card[ii])
                    if keyword + "='" in card[ii]:   # only this format (other formats, e.g. AIPS 'BMAJ=  1.0E-03', raised IndexError)
                        try:
                            value = float(card[ii].split(keyword + "='")[1].split("'")[0])
                        except ValueError:
                            value = card[ii].split(keyword + "='")[1].split("'")[0]

        if value is None:
        # If the keyword isn't found among the HISTORY entries with the previous search,
        # search using regular expression (it's a non general, specific solution)

            # loop over the cards
            for card in header.cards:
                if keyword in ["FWHM_maj", "FWHM_min"]:
                    match = re.search(rf"{keyword} used in restoration: (\d+\.\d+) by (\d+\.\d+)", str(card.comment))
                    if match:
                        if keyword == "FWHM_maj":
                            value = float(match.group(1))
                        elif keyword == "FWHM_min":
                            value = float(match.group(2))
                elif keyword == "POS_ANGLE":
                    match = re.search(rf">2 \(arcsec\) at pa (-?\d+\.\d+) \(deg\)", str(card.comment))
                    if match:
                        value = float(match.group(1))

    return value

def get_filter_name(FWHM_PIX):
    # Automatically define the most appropriate filter name
    # given the FWHM of the image

    #Filter selection
    G_filters_poss=np.array([1.5,2.0,2.5,3.0,4.0,5.0])
    #------------------------------------------
    # GOOD FOR A CENTRAL CALIBRATOR (header FWHM)
    ID_FIL=np.where(abs(FWHM_PIX-G_filters_poss) == min(abs(FWHM_PIX-G_filters_poss)))
    #------------------------------------------
    # GOOD FOR REAL FWHM = 2 x header FWHM
    #------------------------------------------
    if ID_FIL[0] == 0 : filter='1.5_3x3'
    if ID_FIL[0] == 1 : filter='2.0_5x5'
    if ID_FIL[0] == 2 : filter='2.5_5x5'
    if ID_FIL[0] == 3 : filter='3.0_7x7'
    if ID_FIL[0] == 4 : filter='4.0_7x7'
    if ID_FIL[0] == 5 : filter='5.0_9x9'
    filt_name="gauss_"+filter+".conv"

    return filt_name


############################## V 2.0.1 ##############################


def run_sex1(
    imagename_input,
    imagename_output,
    filter_name,
    PIXEL_SCALE,
    FWHM_PIX_x,
    FWHM_PIX_y,
    BACK_SIZE,
    BACK_FILTERSIZE,
    img_type="BACKGROUND",
    DETECT_THRESH=1.25,
    ANALYSIS_THRESH=1.25,
    DETECT_MINAREA_BEAM=1.0,
    keep_cat=False,
    cat_name="tmp_cat.fits",
    WEIGHT_IMAGE="crashes_without_names",
    WEIGHT_TYPE="BACKGROUND",

    # Catalog
    CATALOG_TYPE="FITS_1.0",
    CATALOG_COLUMNS=None,

    # Extraction
    DETECT_TYPE="CCD",
    DETECT_MAXAREA=0,
    THRESH_TYPE="RELATIVE",

    FILTER="Y",
    FILTER_NAME=None,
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

    # Weighting and flagging
    WEIGHT_THRESH=None,
    WEIGHT_GAIN="N",
    FLAG_IMAGE=None, #"flag.fits",
    FLAG_TYPE="OR",

    # Photometry
    PHOT_APERTURES=(8, 12, 20, 40),
    PHOT_AUTOPARAMS=(2.5, 3.5),
    PHOT_AUTOAPERS=(0.0, 0.0),
    PHOT_PETROPARAMS=(2.0, 3.5),
    PHOT_FLUXFRAC=(0.5,),

    # Saturation and calibration
    SATUR_LEVEL=50000.0,
    SATUR_KEY="SATURATE",
    MAG_ZEROPOINT=None,
    GAIN=0.0,
    GAIN_KEY=None,
    SEEING_FWHM=None,

    # Background
    BACK_TYPE="AUTO",
    BACK_VALUE=0.0,
    BACK_FILTTHRESH=0.0,
    BACKPHOTO_TYPE="LOCAL",
    BACKPHOTO_THICK=24,
    BACKPHOTO_SIZE=None,

    # Check image
    CHECKIMAGE_TYPE=None,
    CHECKIMAGE_NAME=None
):

    #-------------------------------------------------------
    # This function outputs an image (imagename_output)
    # and/or a catalog computed by SEP
    #-------------------------------------------------------

    # Differently from older versions, no external SExtractor
    #  configuration files are used in this SEP based version

    if img_type is None or str(img_type).lower() == "none":
        img_type = "NONE"

    # Internal parameters #########################

    BEAM_AREA = (1.0 / (4.0 * np.log(2.0))) * (
        np.pi * FWHM_PIX_x * FWHM_PIX_y
    )

    FWHM_PIX = (FWHM_PIX_x + FWHM_PIX_y) / 2.0
    FWHM_asec = FWHM_PIX / PIXEL_SCALE

    # SExtractor parameters #######################

    DETECT_MINAREA = (
        DETECT_MINAREA_BEAM
        * 2.0
        * np.pi
        * (FWHM_PIX_x / 2.355)
        * (FWHM_PIX_y / 2.355)
    )

    # Preserve the original MAG_ZEROPOINT calculation.
    if MAG_ZEROPOINT is None:
        MAG_ZEROPOINT = 8.9 + 2.5 * np.log10(BEAM_AREA)

    if SEEING_FWHM is None:
        SEEING_FWHM = FWHM_asec

    ###############################################


    # FILTER_NAME is now a filter descriptor rather than a file path.
    if FILTER_NAME is None:

        if filter_name is not None and str(filter_name).strip() != "":
            FILTER_NAME = os.path.basename(os.fspath(filter_name))
        else:
            FILTER_NAME = "gauss_2.5_5x5.conv"

    else:
        FILTER_NAME = os.path.basename(os.fspath(FILTER_NAME))

    # Set check-image parameters.
    if CHECKIMAGE_TYPE is None:
        CHECKIMAGE_TYPE = img_type

    if CHECKIMAGE_NAME is None:
        CHECKIMAGE_NAME = imagename_output

    if str(CHECKIMAGE_TYPE).upper() == "NONE":
        CHECKIMAGE_NAME = None

    #-------------------------------------------------------
    # RUN SEP TO GET BACKGROUND AND SOURCE CATALOG
    #-------------------------------------------------------

    def _run_sep(catalog_name):

        sim_SExtractor(

            imagename_input,

            # Catalog
            CATALOG_NAME=catalog_name,
            CATALOG_TYPE=CATALOG_TYPE,
            CATALOG_COLUMNS=CATALOG_COLUMNS,

            # Extraction
            DETECT_TYPE=DETECT_TYPE,
            DETECT_MINAREA=int(round(DETECT_MINAREA)),
            DETECT_MAXAREA=DETECT_MAXAREA,
            THRESH_TYPE=THRESH_TYPE,

            DETECT_THRESH=DETECT_THRESH,
            ANALYSIS_THRESH=ANALYSIS_THRESH,

            FILTER=FILTER,
            FILTER_NAME=FILTER_NAME,
            FILTER_KERNEL=FILTER_KERNEL,
            FILTER_FWHM=FILTER_FWHM,
            FILTER_SIZE=FILTER_SIZE,
            FILTER_NORM=FILTER_NORM,
            FILTER_THRESH=FILTER_THRESH,
            SEP_FILTER_TYPE=SEP_FILTER_TYPE,

            DEBLEND_NTHRESH=DEBLEND_NTHRESH,
            DEBLEND_MINCONT=DEBLEND_MINCONT,

            CLEAN=CLEAN,
            CLEAN_PARAM=CLEAN_PARAM,
            MASK_TYPE=MASK_TYPE,

            # Weighting and flagging
            WEIGHT_TYPE=WEIGHT_TYPE,
            WEIGHT_IMAGE=WEIGHT_IMAGE,
            WEIGHT_THRESH=WEIGHT_THRESH,
            WEIGHT_GAIN=WEIGHT_GAIN,

            FLAG_IMAGE=FLAG_IMAGE,
            FLAG_TYPE=FLAG_TYPE,

            # Photometry
            PHOT_APERTURES=PHOT_APERTURES,
            PHOT_AUTOPARAMS=PHOT_AUTOPARAMS,
            PHOT_AUTOAPERS=PHOT_AUTOAPERS,
            PHOT_PETROPARAMS=PHOT_PETROPARAMS,
            PHOT_FLUXFRAC=PHOT_FLUXFRAC,

            # Saturation and calibration
            SATUR_LEVEL=SATUR_LEVEL,
            SATUR_KEY=SATUR_KEY,

            MAG_ZEROPOINT=MAG_ZEROPOINT,
            GAIN=GAIN,
            GAIN_KEY=GAIN_KEY,

            PIXEL_SCALE=PIXEL_SCALE,
            SEEING_FWHM=SEEING_FWHM,

            # Background
            BACK_TYPE=BACK_TYPE,
            BACK_VALUE=BACK_VALUE,
            BACK_SIZE=BACK_SIZE,
            BACK_FILTERSIZE=BACK_FILTERSIZE,
            BACK_FILTTHRESH=BACK_FILTTHRESH,

            BACKPHOTO_TYPE=BACKPHOTO_TYPE,
            BACKPHOTO_THICK=BACKPHOTO_THICK,
            BACKPHOTO_SIZE=BACKPHOTO_SIZE,

            # Check image
            CHECKIMAGE_TYPE=CHECKIMAGE_TYPE,
            CHECKIMAGE_NAME=CHECKIMAGE_NAME
        )

    #-------------------------------------------------------
    # Catalog management
    #-------------------------------------------------------

    if keep_cat:

        _run_sep(cat_name)

    else:

        # Create a unique temporary folder.
        # It is automatically removed after SEP has finished.
        with tempfile.TemporaryDirectory(prefix="tmp_folder_") as tmp_folder:

            temporary_catalog = os.path.join(
                tmp_folder,
                "tmp_cat.fits"
            )

            _run_sep(temporary_catalog)

    # No explicit return
############################## V 2.0.1 END ##############################


def resample(x, y, N):
    x_res = np.array([])
    y_res = np.array([])

    for i in range(len(x) - 1):
        x_start = x[i]
        y_start = y[i]
        x_end = x[i + 1]
        y_end = y[i + 1]

        x_res = np.append(x_res, x_start)
        y_res = np.append(y_res, y_start)

        for j in range(1, N):
            x_interpolated = x_start + (x_end - x_start) * j / N
            y_interpolated = y_start + (y_end - y_start) * j / N
            x_res = np.append(x_res, x_interpolated)
            y_res = np.append(y_res, y_interpolated)

    x_res = np.append(x_res, x[-1])
    y_res = np.append(y_res, y[-1])

    return x_res, y_res


def get_histogram(input_array,perc_min=2.5,perc_max=97.5,get_perc=-99,exclude_val=None):
    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # Automatically creates an histogram of the values
    # from an input multi-dimensional input numpy array.
    # It automatically set the bin width once two percentile 
    # limits are set (perc_min and perc_max).
    # The values corresponding to some additional percentiles
    # can also be obtained in output by setting "get_perc" to
    # an array of values ranging from 0 to 100. The values are  
    # provided through "perc_val" (see below) only if get_perc
    # is set as described.
    # Set "exclude_val" to the value(s) that should not be
    # included in the computation (such as extreme values that
    # should not be included or repeated non valid values like
    # -99 or 0). For example: exclude_val=(0,-99).
    # NaN values are automatically excluded.
    # IT RETURNS:
    #  xhist= central x of the bins 
    #  yhist= value of the historgam bins
    #  bin_width= width of the bins (automatically selected)
    #  minmax_hs= min and max values used to bin the histogram
    #             (they correspond to the percentiles perc_min 
    #             and perc_max indicated in input)
    #  perc_val= values corresponding to the percentiles indicated
    #            in input (get_perc vector)
    #
    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # REQUIRES:
    # import numpy as np
    # import matplotlib.pyplot as plt
    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # --------------------------------------------
    # Flatten the multi-dimensional input array:
    F_input_array=input_array.flatten()
    # --------------------------------------------
    # Remove NaNs:
    F_input_array=F_input_array[np.where(np.isnan(F_input_array)==False)]
    # Remove values that were asked to be excluded (exclude_val)
    if exclude_val!=None:
      for i in range(np.size(exclude_val)):
        if np.size(exclude_val)==1:
          F_input_array=F_input_array[F_input_array!=exclude_val]
        if np.size(exclude_val)>1:
          F_input_array=F_input_array[F_input_array!=exclude_val[i]]
    # ---------------------------------------------
    # Set histogram binning 
    minmax_hs=np.percentile(F_input_array,[perc_min,perc_max])# ex. 2.5% and 97.5% percentiles


    # REPLACED BY:
    minhist=minmax_hs[0]-(np.median(F_input_array)-minmax_hs[0])*2.
    maxhist=minmax_hs[1]+(minmax_hs[1]- np.median(F_input_array))*2.
    bin_vals = np.linspace(minhist, maxhist, 100) # create 100 evenly spaced bins

        # Compute histogram
    hist, bin_edges = np.histogram(F_input_array, bins=bin_vals)
    #------------------------------------------------------------------
    xhist=bin_vals[:-1] # X values of the histogram
    yhist=hist # Y values of the histogram
    bin_width=bin_vals[1]-bin_vals[0] # width of the histogram's bins
    #------------------------------------------------------------------

    if np.sum(get_perc)==-99:
        return xhist, yhist, bin_width, minmax_hs

    if np.sum(get_perc)!=-99:
        # Compute additional percentile values
        perc_val=np.percentile(F_input_array,get_perc)
        return xhist, yhist, bin_width, minmax_hs, perc_val


def sim_pix_distrib(input_array,perc_min,perc_max,SHOW_PLOT=False,plot_title='',exclude_val=None):

    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # Computes the histogram of the values in a bi-dimensional 
    # input numpy array (input_array) using get_histogram(), defined
    # in this same program.
    # Returns:
    # 1) an output array with same shape and same same pixel distribution
    #     as for the input one
    # 2A) if sim_img is set to 'Gfit' --> the sigma of the best fitting
    #     Gaussian distribution
    # 2B) if sim_img is set to 'replicate' --> The simmetrized uncertainty
    #     (sigma-like) based computed from the percentiles 
    #     as (84% perc - 16% perc)/2 
    # 3) if sim_img is set to 'replicate': The values corresponding to 
    #    the 16% and 84% percentiles
    # - Using sim_img='Gfit', the distribution is computed as the 
    # Gaussian fit of the original distribution;
    # - Using sim_img='replicate', the distribution is identical
    # to the one in input
    # - Set "exclude_val" to the value(s) that should not be replicated
    # such as (examples): exclude_val=(0,-99)
    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # REQUIRES:
    # import numpy as np
    # import matplotlib.pyplot as plt
    # from scipy.stats import norm
    # from scipy.optimize import curve_fit
    # §§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§§
    # Get x and y sizes of the input image
    ysize=input_array.shape[0]
    xsize=input_array.shape[1]
    # --------------------------------------------
    # Create a similar (void) output array
    output_array=np.copy(input_array) 
    output_array[:]=0
    # --------------------------------------------
    # Flatten the multi-dimensional input array:
    F_input_array=input_array.flatten()
    # --------------------------------------------
    # Remove NaNs:
    F_input_array=F_input_array[np.where(np.isnan(F_input_array)==False)]
    # Remove values that were asked to be excluded (exclude_val)
    if exclude_val!=None:
      for i in range(np.size(exclude_val)):
        if np.size(exclude_val)==1:
          F_input_array=F_input_array[F_input_array!=exclude_val]
        if np.size(exclude_val)>1:
          F_input_array=F_input_array[F_input_array!=exclude_val[i]]
    # ---------------------------------------------
    # IMPORTANT:
    # get_histogram() is fed with "F_input_array", that is the flattened (1D) version of "input_array".
    xhist, yhist, bin_width, minmax_hs = get_histogram(F_input_array,perc_min,perc_max,exclude_val=exclude_val)
    # --------------------------------------------

            #------------------------------------------------------------------

    # OUTPUT PIXELS WITH SAME DISTRIBUTION AS INPUT ARRAY
    # Generate random pixel values with the same distribution as the 
    # original histogram. Histogram bin heights (normalized to sum to 1)
    # are passed as probabilities to numpy.random.choice
    #------------------------------------------------------------------
    # Resample histogram curve AND THEN pick up numbers from the original distribution 
    xhist_res, yhist_res=resample(xhist,yhist,100)
    rng = np.random.default_rng()
    output_array =rng.choice(xhist_res, size=(ysize,xsize), replace=True, p=yhist_res/yhist_res.sum(), axis=0, shuffle=True)

    #------------------------------------------------------------------
    # COMPUTE MAIN PARAMETERS FOR SIM IMAGE
    # Flatten the output array:
    F_output_array=output_array.flatten()
    #------------------------------------------------------------------
    # 16% and 84% percentiles of the input array distribution
    Perc_16_68=np.percentile(F_input_array,[16,84]) 
    # Simmetrized uncertainty (Gaussian sigma-like)
    Simm_Unc=(Perc_16_68[1]-Perc_16_68[0])/2.
    #------------------------------------------------------------------
    if SHOW_PLOT==True:
        # Compute histogram of the output array ONLY for visualization purposes
        minhist=minmax_hs[0]-(np.median(F_input_array)-minmax_hs[0])*2.
        maxhist=minmax_hs[1]+(minmax_hs[1]- np.median(F_input_array))*2.
        bin_vals = np.linspace(minhist, maxhist, 100) # create 100 evenly spaced bins
        #------------------------------------------------------------------
        # Compute histogram
        xhist_sim, yhist_sim, bin_width_sim, minmax_hs = get_histogram(output_array,perc_min,perc_max,exclude_val=None)

    if SHOW_PLOT==True:
        # Histogram normalization

        HNorm=float(np.size(F_input_array))/float(np.size(input_array))
        # Plot - histogram of the original image
        plt.bar(xhist,yhist, width=bin_width, label='Original distribution')
        ## Plot x and y hist to make sure they coincide
        # Plot - histogram of the replicated image
        plt.plot(xhist_sim+bin_width/2.,yhist_sim,color='black', label='Reproduced distribution')
        plt.plot(xhist_sim+bin_width/2.,yhist_sim*HNorm,color='red', label='Norm. reproduced distr.',linestyle='--')
        # Plot the Gaussian fit

        # Set the axis labels
        plt.xlabel('Pixel Values')
        plt.ylabel('Count')
        plt.title(plot_title)
        plt.legend()
        # Show the plot
        plt.show()


    return output_array,Simm_Unc#,Perc_16_68[0],Perc_16_68[1]


def beam_covariance(fwhm_a, fwhm_b, beam_pa_deg):
    """Covariance matrix [pixels^2, (x, y) = (column, row)] of the Gaussian beam:
    FWHM fwhm_a along the major axis at beam_pa_deg from +y towards -x, fwhm_b along the minor one (the same
    convention as src_intrinsic_sigmas() and get_gaussian_PSF())."""
    sa, sb = fwhm_a / 2.3548, fwhm_b / 2.3548
    pb = np.deg2rad(beam_pa_deg)
    ua = np.array([-np.sin(pb), np.cos(pb)]); ub = np.array([-np.cos(pb), -np.sin(pb)])
    return sa**2 * np.outer(ua, ua) + sb**2 * np.outer(ub, ub)


def beam_from_covariance(C):
    """Inverse of beam_covariance(): FWHM along the major and minor axes and position angle (deg,
    0-180, from +y towards -x, as the header BPA) of the Gaussian with covariance matrix C (pixels^2)."""
    lam, U = np.linalg.eigh(np.asarray(C, float))
    u = U[:, 1]
    return 2.3548 * np.sqrt(max(lam[1], 0.)), 2.3548 * np.sqrt(max(lam[0], 0.)), np.degrees(np.arctan2(-u[0], u[1])) % 180.


def src_noise_map(img, src_mask, valid, back_size, filter_size, fwhm_max, floor_frac=0.1, invalid_val=-99.):
    """Noise map of the analysis of the sources: local RMS (SEP background
    RMS, meshes of back_size pixels, median filter of filter_size meshes) of img (the image the sources are
    fitted on: original image - bck1, patterns subtracted) with the source pixels MASKED (src_mask dilated by
    1 FWHM, to exclude their wings) and the invalid pixels masked: under the sources the RMS is interpolated from
    the surrounding meshes, i.e. measured on the original pixels around them (no random patches: the same image
    always gives the same map). It includes every non-source structure left in img (smaller-scale background,
    high-frequency patterns, artefacts around bright sources), as the residuals of a source model do.
    Floor: floor_frac x the median over the valid pixels (as the RMS map rms1); invalid pixels = invalid_val."""
    import sep
    from scipy.ndimage import binary_dilation as _dil
    valid = np.asarray(valid, bool) & np.isfinite(img)
    mask = ~valid | _dil(np.asarray(src_mask, bool), iterations=max(1, int(np.ceil(fwhm_max))))
    if np.sum(~mask) < 100:
        return None
    a = np.ascontiguousarray(np.where(mask, 0., img), dtype=np.float32)
    bs = max(1, int(back_size)); fs = max(1, int(filter_size))
    r = np.asarray(sep.Background(a, mask=np.ascontiguousarray(mask), bw=bs, bh=bs, fw=fs, fh=fs, fthresh=0.).rms(), dtype=float)
    ok = valid & np.isfinite(r) & (r > 0)
    if not np.any(ok):
        return None
    med = np.median(r[ok])
    r = np.where(np.isfinite(r), np.maximum(r, floor_frac * med), floor_frac * med)
    r[~valid] = invalid_val
    return r


def beam_metric_distance(mask, beam, r_max_fwhm):
    """Distance of each pixel from the nearest pixel of mask in units of the beam FWHM, measured along each
    direction with the FWHM of the beam in that direction (pixels at the same distance from a point: an ellipse with
    the shape and orientation of the beam). beam: (FWHM major [pixels], FWHM minor [pixels], position angle [deg] from
    +y towards -x, as get_gaussian_PSF()). 0 on mask; exact up to r_max_fwhm, inf beyond."""
    from scipy.ndimage import distance_transform_edt as _edt, binary_erosion as _ero
    from scipy.spatial import cKDTree as _tree
    a_, b_, pa_ = float(beam[0]), float(beam[1]), float(beam[2])
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return np.full(mask.shape, np.inf)
    de = _edt(~mask)
    if abs(a_ - b_) <= 1e-3 * max(a_, b_):   # round beam
        d = de / max(a_, b_)
        return np.where(d <= r_max_fwhm, d, np.inf)
    ua = np.array([-np.sin(np.deg2rad(pa_)), np.cos(np.deg2rad(pa_))])    # (x, y) of the axis a
    ub = np.array([-ua[1], ua[0]])
    out = np.where(mask, 0., np.inf)
    near = (de > 0) & (de <= r_max_fwhm * max(a_, b_))
    if np.any(near):
        ey, ex = np.nonzero(mask & ~_ero(mask))   # edge of mask: holds the nearest pixel of any pixel outside
        qy, qx = np.nonzero(near)
        tr = lambda x_, y_: np.c_[(x_ * ua[0] + y_ * ua[1]) / a_, (x_ * ub[0] + y_ * ub[1]) / b_]
        d, _ = _tree(tr(ex, ey)).query(tr(qx, qy), k=1)
        out[qy, qx] = np.where(d <= r_max_fwhm, d, np.inf)
    return out


def bowl_source_taper(mask, beam):
    """Weight of the bowls around the source pixels (mask): 0 on them, 1 - the profile of the beam at the
    distance d from them (beam_metric_distance()) outside: 1 - 2^(-4 d^2), i.e. 0.5 at 0.5 FWHM, 0.94 at 1, 0.998 at
    1.5 FWHM. Nothing under the sources (user's rule: their flux is measured with whatever is under them), no sharp edge."""
    d = beam_metric_distance(mask, beam, 2.)
    f = np.isfinite(d)
    return np.where(f, 1. - 2. ** (-4. * np.where(f, d, 0.) ** 2), 1.)


def ves_positive(map3, detected, img, fwhm):
    """Map of the very extended residuals (map3 != 0: whole regions where the large-scale background is above
    its threshold) without the pixels that are not source: not detected by the source extraction (detected) and where the
    image (img), smoothed with the beam (fwhm, pixels), is not positive. Returns (map, pixels not detected)."""
    from scipy.ndimage import gaussian_filter
    only3 = (map3 != 0) & ~detected
    sm = gaussian_filter(np.nan_to_num(np.asarray(img, dtype=float)), fwhm / 2.3548)
    return np.where(only3 & (sm <= 0), 0., map3), only3


def src_bowl_population(bck, sub, src_map, valid, beam, rng=None, r_max_fwhm=20., side_frac=0.25, snr_min=5., d_clean_fwhm=0.5,
                        n_rand=50, cover_min=0.5, core_frac=0.01, b_grid=None, n_class=5, n_pix_ring=400, skip=()):
    """Bowls around the sources as an effect of the whole
    population of sources: one curve flux of the source - intensity of its bowl and one radial profile for all the sources
    of the image, measured together in rings with the shape of the beam. No decision source by source: with many sources
    some have a deficit around them by chance, and a bowl found (and simulated) there adds to those found by chance in the
    simulation, at each step of the chain test (MKAT45: 14 -> 22 -> 23 -> 24 sources with a bowl of 501).
    Model: a source of flux F has at the distance d [beams] from its edge the bowl (F / F_ref)^b x p(d) x w; F_ref = flux
    of the brightest source; p = values at the rings j0, j0 + 1 ... n beams (rings 1 beam wide), linear between them,
    constant inside j0, zero from n + 1 (no cuts); w = bowl_source_taper(): zero on all the source pixels. Bowls of near
    sources add. b: exponent of the curve flux - intensity (1 = proportional to the flux), from the pixels, with p.
    Sources: islands of the source map with peak above snr_min x noise; flux: larger of the sum of the positive pixels and
    peak x beam area; edge: that of the core of the source (connected pixels above core_frac x peak).
    Fitted pixels: valid, without sources, farther than d_clean_fwhm beams from any source pixel.
    (1) Rings: M_j = sum_i A_i S_ij / sum_i A_i^2 n_ij, A_i = (F_i / F_ref)^b, S_ij and n_ij = sum and number of the pixels
    of ring j of source i (least-squares amplitude of ring j, all the sources together), and the same with the rings of
    every source moved to a random point (n_rand times; outside the source and its rings up to j; >= cover_min of the
    pixels, otherwise the best of 20 points); Z_j = (M_j - mean of the random points) / their scatter. One test for the
    whole image, over all the rings and the exponents b (0-2): the lowest sum(Z) / sqrt(number) over the groups of
    rings from the first usable one outwards must be lower than the lowest one of every random set (by chance once in n_rand + 1 images). The
    bowls go from that ring to the last of the consecutive rings lower than at all the random points (user's rule; stopping at the
    first ring not lower than the random ones, a first ring like the noise would hide the others, L24). Usable rings: the sources that have pixels there carry at least half of sum A_i^2 (around the brightest
    ones the nearest rings have only source pixels).
    (2) p by least squares on the fitted pixels (p <= 0); b = exponent with the smallest residual (grid);
    (1) and (2) repeated with it. No significant ring: no bowls in the image.
    Returns None or dict: D1, D2 (bowls in bck and in sub), items, lines, rebuild, beam, sigma, n_examined, n_pos_only and pop
    (b, F_ref, j0, n, p, pb (bck part), classes)."""
    from scipy.ndimage import label as _lab, find_objects as _fobj, maximum as _nmax, maximum_position as _nmaxpos, sum as _nsum
    from scipy.optimize import nnls as _nnls
    if rng is None:
        rng = np.random.default_rng()
    if b_grid is None:
        b_grid = np.arange(0., 2.01, 0.1)
    bck = np.asarray(bck, float); sub = np.asarray(sub, float)
    smap = np.nan_to_num(np.asarray(src_map, float))
    ny, nx = bck.shape
    V = np.asarray(valid, bool) & np.isfinite(bck) & np.isfinite(sub)
    Sm = (smap != 0) & V
    NS = V & ~Sm
    if not np.any(Sm) or np.sum(NS) < 100:
        return None
    beam = (float(beam[0]), float(beam[1]), float(beam[2]))
    fw = max(beam[0], beam[1], 1.)
    beam_area = np.pi / (4. * np.log(2.)) * beam[0] * beam[1]
    sig = 1.4826 * np.median(np.abs(sub[NS] - np.median(sub[NS])))
    sig = sig if sig > 0 else 1.
    clean = NS & (beam_metric_distance(Sm, beam, d_clean_fwhm) > d_clean_fwhm)
    if np.sum(clean) < 100:
        return None
    w_src = bowl_source_taper(Sm, beam)
    n_max = int(min(r_max_fwhm, side_frac * min(ny, nx) / fw))
    if n_max < 1:
        return None
    zb = np.where(clean, bck - np.median(bck[clean]), 0.); zu = np.where(clean, sub - np.median(sub[clean]), 0.)
    z = zb + zu
    lab, n_lab = _lab(Sm)
    idx = np.arange(1, n_lab + 1)
    pk = np.atleast_1d(_nmax(np.where(Sm, smap, -np.inf), lab, idx)); pp = _nmaxpos(np.where(Sm, smap, -np.inf), lab, idx)
    psum = np.atleast_1d(_nsum(np.where(Sm & (smap > 0), smap, 0.), lab, idx))
    fl = np.maximum(psum, pk * beam_area)
    order = [int(o) for o in np.argsort(-fl) if pk[o] > snr_min * sig and psum[o] > 0]
    if not order:
        return None
    no_ = {int(lab[y_, x_]) - 1 for (x_, y_) in skip}   # sources whose uniform structure is measured apart (rep_uniform_part())
    order = [o for o in order if o not in no_]
    if not order:
        return dict(D1=np.zeros((ny, nx)), D2=np.zeros((ny, nx)), items=[], lines=['no source left for the curve flux - bowl'], n_examined=0, sigma=sig, n_pos_only=0, rebuild=None, beam=beam, pop=None)
    sl = _fobj(lab)
    F_ref = float(fl[order[0]])
    A_of = lambda b: {o: float((fl[o] / F_ref) ** b) for o in order}
    core = {}; dist = {}

    def _core(o):
        if o not in core:
            y0, x0 = sl[o][0].start, sl[o][1].start
            isl = lab[sl[o]] == o + 1
            l_, _ = _lab(isl & (smap[sl[o]] > core_frac * pk[o]))
            m_ = l_ == l_[int(pp[o][0]) - y0, int(pp[o][1]) - x0]
            yy, xx = np.nonzero(m_)
            a0, a1, b0, b1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
            core[o] = (y0 + a0, x0 + b0, m_[a0:a1, b0:b1])
        return core[o]

    def _dist(o, r):
        # distance [beams] from the core of source o in its box enlarged by r beams (may extend beyond the image)
        if (o, r) in dist:
            return dist[(o, r)]
        m = int(np.ceil(r * fw)) + 1
        y0, x0, c_ = _core(o)
        isl = np.zeros((c_.shape[0] + 2 * m, c_.shape[1] + 2 * m), dtype=bool)
        isl[m:m + c_.shape[0], m:m + c_.shape[1]] = c_
        return beam_metric_distance(isl, beam, r), y0 - m, x0 - m

    def _hats(d, j0, n):
        k = np.arange(j0, n + 2, dtype=float)
        return np.array([np.interp(d, k, np.eye(len(k))[j], left=float(j == 0), right=0.) for j in range(len(k) - 1)])

    cy_all, cx_all = np.nonzero(clean)
    ring_cache = {}

    def _rings(o, r_box):
        # pixels of the rings of source o (up to r_box beams): for each ring the pixels measured (at most n_pix_ring,
        # chosen at random) and the number of measurable ones
        if (o, r_box) not in ring_cache:
            d, oy, ox = _dist(o, r_box + 0.5)
            out = []
            jj = np.floor(d + 0.5).astype(float); jj[~np.isfinite(d)] = -1
            for j in range(1, r_box + 1):
                yy, xx = np.nonzero((d > j - 0.5) & (d <= j + 0.5))
                yy = yy + oy; xx = xx + ox
                k = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
                yy = yy[k]; xx = xx[k]
                k = clean[yy, xx]; yy = yy[k]; xx = xx[k]
                n_all = len(yy)
                if n_all > n_pix_ring:
                    k = rng.choice(n_all, n_pix_ring, replace=False); yy = yy[k]; xx = xx[k]
                out.append((yy, xx, n_all))
            ring_cache[(o, r_box)] = (out, d, oy, ox)
        return ring_cache[(o, r_box)]

    sums = []

    def _ring_sums():
        # sum and number of the pixels of every ring of every source: measured (last index 0) and at n_rand random points (the
        # same point for all the rings of a source, as they are correlated)
        if not sums:
            S_ = np.zeros((len(order), n_max, n_rand + 1)); N_ = np.zeros((len(order), n_max, n_rand + 1))
            for i_, o in enumerate(order):
                out, d, oy, ox = _rings(o, n_max)
                use = [j for j in range(n_max) if out[j][2] >= max(beam_area, 3)]
                if not use:
                    continue
                yy = np.concatenate([out[j][0] for j in use]); xx = np.concatenate([out[j][1] for j in use])
                jj = np.concatenate([np.full(len(out[j][0]), j) for j in use])
                wgt = np.zeros(n_max); wgt[use] = [out[j][2] / len(out[j][0]) for j in use]
                S_[i_, :, 0] = wgt * np.bincount(jj, z[yy, xx], minlength=n_max); N_[i_, :, 0] = wgt * np.bincount(jj, minlength=n_max)
                y_c = oy + 0.5 * d.shape[0]; x_c = ox + 0.5 * d.shape[1]
                for r_ in range(1, n_rand + 1):
                    best = None
                    for _t in range(20):
                        k = int(rng.integers(len(cy_all)))
                        qy = yy + int(round(cy_all[k] - y_c)); qx = xx + int(round(cx_all[k] - x_c))
                        ok = np.nonzero((qy >= 0) & (qy < ny) & (qx >= 0) & (qx < nx))[0]
                        ok = ok[clean[qy[ok], qx[ok]]]
                        iy = qy[ok] - oy; ix = qx[ok] - ox
                        in_ = (iy >= 0) & (iy < d.shape[0]) & (ix >= 0) & (ix < d.shape[1])
                        keep = np.ones(len(ok), dtype=bool); keep[in_] = d[iy[in_], ix[in_]] > jj[ok][in_] + 1.5   # outside the source and its rings up to this one
                        ok = ok[keep]
                        if best is None or len(ok) > len(best[0]):
                            best = (ok, qy[ok], qx[ok])
                        if len(ok) >= cover_min * len(yy):
                            break
                    ok, qy, qx = best
                    if len(ok) >= 3:
                        S_[i_, :, r_] = wgt * np.bincount(jj[ok], z[qy, qx], minlength=n_max); N_[i_, :, r_] = wgt * np.bincount(jj[ok], minlength=n_max)
            sums.append((S_, N_))
        return sums[0]

    def _ring_stat(b):
        # for every ring (all the sources together): least-squares amplitude M, measured (column 0) and at the random points;
        # the same as distance from the mean of the random points in units of their scatter (Z; positive rings: + 9); usable
        # (the sources with pixels there carry at least half of the weight)
        S_, N_ = _ring_sums()
        a_ = np.array([(fl[o] / F_ref) ** b for o in order])
        den = np.tensordot(a_ ** 2, N_, axes=1); num = np.tensordot(a_, S_, axes=1)
        M_ = np.where(den > 0, num / np.where(den > 0, den, 1.), np.nan)
        usable = np.array([np.sum(a_[N_[:, j, 0] > 0] ** 2) for j in range(n_max)]) >= 0.5 * np.sum(a_ ** 2)
        usable &= np.sum(np.isfinite(M_[:, 1:]), axis=1) >= 10
        Z_ = np.full(M_.shape, np.nan); sd_ = np.full(n_max, np.nan); lo_ = np.full(n_max, np.nan)
        for j in np.nonzero(usable)[0]:
            ref = M_[j, 1:][np.isfinite(M_[j, 1:])]
            sd_[j] = ref.std(); lo_[j] = ref.min()
            Z_[j] = (M_[j] - ref.mean()) / max(sd_[j], 1e-300)
            Z_[j, M_[j] >= 0] = 9.
        Z_[~np.isfinite(Z_)] = 9.
        return M_, Z_, usable, sd_, lo_

    def _windows(Z_, usable):
        # lowest sum(Z) / sqrt(number of rings) over the groups of rings from the first usable one outwards, for each column;
        # and, for column 0, the group
        u = np.full(Z_.shape[1], np.inf); w0 = None
        if np.any(usable):
            j0_ = int(np.argmax(usable))
            for j1_ in range(j0_, n_max):
                if not usable[j1_]:
                    break
                v = np.sum(Z_[j0_:j1_ + 1], axis=0) / np.sqrt(j1_ - j0_ + 1.)
                if v[0] < u[0]:
                    w0 = (j0_, j1_)
                u = np.minimum(u, v)
        return u, w0

    def _extent(b):
        # rings of the bowls for the exponent b: from the first usable one up to the last of the consecutive ones lower than at
        # all the random points (none in the group of the test: no bowls): (j0, n, M, lowest random point)
        M_, Z_, usable, sd_, lo_ = _ring_stat(b)
        u, w = _windows(Z_[:, :1], usable)
        low = usable & (M_[:, 0] < np.where(np.isfinite(lo_), lo_, -np.inf)) & (M_[:, 0] < 0)
        if w is None or not np.any(low[w[0]:w[1] + 1]):
            return None, 0, [], []
        j0_ = w[0]; j1_ = w[0] + int(np.argmax(low[w[0]:w[1] + 1]))   # first ring lower than at all the random points
        while j1_ + 1 < n_max and low[j1_ + 1]:
            j1_ += 1
        for j in range(j0_, j1_ + 1):
            Sd[j + 1] = float(sd_[j]) if np.isfinite(sd_[j]) else 0.
        return j0_ + 1, j1_ + 1, [float(x) for x in M_[j0_:j1_ + 1, 0]], [float(x) for x in lo_[j0_:j1_ + 1]]

    def _test():
        # one test for the whole image: the lowest group of rings, over all the exponents, against the same at the random points
        best = None; u_all = None
        for b_ in np.arange(0., 2.01, 0.25):
            st_ = _ring_stat(b_)
            u, w = _windows(st_[1], st_[2])
            if w is None:
                continue
            if best is None or u[0] < best[0]:
                best = (float(u[0]), float(b_))
            u_all = u if u_all is None else np.minimum(u_all, u)
        if best is None:
            return 1., np.inf, -np.inf
        return best[1], float(u_all[0]), float(np.min(u_all[1:]))

    Sd = {}
    ic = np.full((ny, nx), -1, dtype=np.int64); ic[cy_all, cx_all] = np.arange(len(cy_all))
    zc = z[cy_all, cx_all]; zbc = zb[cy_all, cx_all]

    def _normal(j0, n):
        # normal equations with one profile per source (nv values each), on the fitted pixels: for any exponent b those of
        # the common profile are their combination with the weights A_i
        from scipy.sparse import csr_matrix
        nv = n - j0 + 1; rr = []; cc = []; vv = []
        for i_, o in enumerate(order):
            d, oy, ox = _dist(o, n + 1.)
            yy, xx = np.nonzero(d < n + 1.)
            dd = d[yy, xx]; yy = yy + oy; xx = xx + ox
            k = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
            yy = yy[k]; xx = xx[k]; dd = dd[k]
            q = ic[yy, xx]; k = q >= 0
            q = q[k]; H = _hats(dd[k], j0, n) * w_src[yy[k], xx[k]]
            for v in range(nv):
                m = np.nonzero(H[v] != 0)[0]
                rr.append(np.full(len(m), i_ * nv + v)); cc.append(q[m]); vv.append(H[v][m])
        Sx = csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(len(order) * nv, len(cy_all)))
        return (Sx @ Sx.T).toarray(), Sx @ zc, Sx @ zbc

    def _solve(G, h, nonpos):
        G = G + np.eye(len(h)) * 1e-9 * max(np.trace(G) / len(h), 1e-300)
        if nonpos:
            L = np.linalg.cholesky(G)
            return -_nnls(L.T, np.linalg.solve(L, -h))[0]
        return np.linalg.solve(G, h)

    def _fit(ne, b, j0, n):
        K_, hz, hb = ne; nv = n - j0 + 1
        a_ = np.array([(fl[o] / F_ref) ** b for o in order])
        C = np.kron(a_[:, None], np.eye(nv))
        G = C.T @ (K_ @ C); h = C.T @ hz
        p = _solve(G, h, True)
        pb = np.zeros(nv); act = np.nonzero(p != 0)[0]
        if len(act):
            pb[act] = _solve(G[np.ix_(act, act)], (C.T @ hb)[act], False)
        return p, float(p @ G @ p - 2. * p @ h), pb   # profile; residual sum of squares - that without bowls; bck part

    lines = []
    b, u_, u_r = _test()
    n = 0; Ms = Ls = []
    if u_ < u_r:
        j0, n, Ms, Ls = _extent(b)
        for _it in range(3):
            if n == 0:
                break
            ne = _normal(j0, n)
            b_new = float(min((_fit(ne, b_, j0, n)[1], abs(b_ - 1.), b_) for b_ in b_grid)[2])
            e_ = _extent(b_new) if abs(b_new - b) > 1e-6 else (None, 0)
            if e_[1] == 0:
                break
            b = b_new
            j0, n, Ms, Ls = e_
    if n == 0:
        lines.append('curve flux - bowl of the whole population of sources: %d sources with peak above %.0f x noise; the rings around them, all together, are not lower '
                     'than at random points (%.1f x their scatter, lowest random set %.1f): no bowls in this image' % (len(order), snr_min, u_, u_r))
        return dict(D1=np.zeros((ny, nx)), D2=np.zeros((ny, nx)), items=[], lines=lines, n_examined=len(order), sigma=sig, n_pos_only=0, rebuild=None, beam=beam,
                    pop=dict(b=b, F_ref=F_ref, j0=0, n=0, p=np.zeros(0), pb=np.zeros(0)))
    p, rss, pb = _fit(_normal(j0, n), b, j0, n)
    pop = dict(b=b, F_ref=F_ref, j0=j0, n=n, p=p, pb=pb, sd=np.array([Sd[j] for j in range(j0, n + 1)]), sigma=sig)
    A = A_of(b)

    def _maps(p1, p2):
        # maps of all the bowls (bck part with the profile p1, rest with p2), zero on the source pixels
        o1 = np.zeros((ny, nx)); o2 = np.zeros((ny, nx))
        for o in order:
            d, oy, ox = _dist(o, n + 1.)
            ya, yb, xa, xb = max(oy, 0), min(oy + d.shape[0], ny), max(ox, 0), min(ox + d.shape[1], nx)
            dd = d[ya - oy:yb - oy, xa - ox:xb - ox]
            H = A[o] * _hats(np.where(np.isfinite(dd), dd, n + 1.), j0, n)
            o1[ya:yb, xa:xb] += np.tensordot(p1, H, axes=1); o2[ya:yb, xa:xb] += np.tensordot(p2, H, axes=1)
        return np.where(V, o1 * w_src, 0.), np.where(V, o2 * w_src, 0.)

    D1, D2 = _maps(pb, p - pb)

    def _rebuild(it, p_=None):
        # bowl of one source in its box (may extend beyond the image: the caller clips), to be multiplied by bowl_source_taper()
        d, oy, ox = _dist(it['label'] - 1, n + 1.)
        H = _hats(np.where(np.isfinite(d), d, n + 1.), j0, n) * it['w']
        pt = pop['p'] if p_ is None else p_
        return np.tensordot(pt, H, axes=1), np.zeros(d.shape)

    items = []
    p_max = float(np.max(np.abs(p)))
    for o in order:
        if A[o] * p_max < 0.01 * sig:   # bowls below 1 % of the noise: in D1, D2, not worth a map each
            continue
        d, oy, ox = _dist(o, n + 1.)
        items.append(dict(label=o + 1, x=int(pp[o][1]), y=int(pp[o][0]), peak=float(pk[o]), flux=float(fl[o]), w=A[o],
                          bbox=(sl[o][0].start, sl[o][0].stop, sl[o][1].start, sl[o][1].stop), box=(oy, oy + d.shape[0], ox, ox + d.shape[1]), d1=None, d2=None))
    if p_max <= 0:
        items = []
    # log: curve flux - intensity, by classes of flux (equal numbers): mean of the pixels of the rings, minus the random points
    fu = sig * beam_area
    cl = []
    Sj = [(_ring_sums()[0][:, j - 1], _ring_sums()[1][:, j - 1]) for j in range(j0, n + 1)]
    r0 = z - (D1 + D2) * clean   # the bowls of the other sources excluded: residual of the fit + own bowl
    for g in np.array_split(np.arange(len(order)), max(1, min(n_class, len(order)))):
        S_ = sum(s_[0][g].sum(0) for s_ in Sj); N_ = sum(s_[1][g].sum(0) for s_ in Sj)
        m_ = np.where(N_ > 0, S_ / np.where(N_ > 0, N_, 1.), np.nan) / sig
        ref = m_[1:][np.isfinite(m_[1:])]
        if not N_[0] > 0 or len(ref) < 3:
            continue
        cu = sum(float(A[order[i_]] * p[k_] * s_[1][i_, 0]) for k_, s_ in enumerate(Sj) for i_ in g) / N_[0] / sig
        rs = rn = 0.
        for i_ in g:
            for j in range(j0, n + 1):
                yy, xx, n_all = _rings(order[i_], n_max)[0][j - 1]
                if n_all >= max(beam_area, 3):
                    rs += n_all * float(np.mean(r0[yy, xx])); rn += n_all
        cl.append((fl[order[g[-1]]] / fu, fl[order[g[0]]] / fu, len(g), cu + rs / rn / sig, ref.std(), cu))
    pop['classes'] = cl
    tot = float(np.sum((D1 + D2)[V]))
    lines.append('curve flux - bowl of the whole population of sources (one profile for all, rings 1 beam wide with the shape of the beam; one test for all the rings against %d '
                 'sets of random points: %.1f x their scatter, lowest set %.1f): intensity of the bowl ~ flux^%.1f; rings %d-%d beams from the edge; %d sources with peak above %.0f x noise; integral of all '
                 'the bowls %.4g (bck1 part %.4g) = %.4f x the flux of the sources' % (n_rand, u_, u_r, b, j0, n, len(order), snr_min, tot, float(np.sum(D1[V])), tot / float(np.sum(fl[order]))))
    lines.append('bowl of the brightest source (flux %.4g x noise x beam area) at these distances [x noise]: %s; mean of the rings (all the sources) %s; lowest random set %s'
                 % (F_ref / fu, ' / '.join('%.2f' % x for x in p / sig), ' / '.join('%.2f' % (x / sig) for x in Ms), ' / '.join('%.2f' % (x / sig) for x in Ls)))
    lines.append('curve by class of flux [x noise x beam area] (number of sources): mean of the rings [x noise] without the bowls of the other sources, +- scatter of the random points (curve): '
                 + '; '.join('%.3g-%.3g (%d): %.2f +- %.2f (%.2f)' % c_ for c_ in cl))
    return dict(D1=D1, D2=D2, items=items, lines=lines, n_examined=len(order), sigma=sig, n_pos_only=0, rebuild=_rebuild, beam=beam, pop=pop, maps=_maps)


def rep_uniform_part(bck, sub, src_map, valid, beam, centres, rng=None, r_max_fwhm=20., side_frac=0.25, step=0.5, n_rand=50,
                     cover_min=0.5, d_clean_fwhm=0.5, z_lo=3., z_hi=5., n_stop=2, bck1_scale=1.):
    """Uniform part of the radial/elliptical patterns: what is the same over the 360
    degrees around a bright source, positive or negative, at each distance from it. It is replicated as it is around the
    simulated counterpart of the source, while the part that varies with the angle (the patterns, from which the mean of each
    ring is removed) is simulated with a random realization. Measured on the image with the large-scale
    background (bck + sub; the bowls attached to the sources already subtracted), for the sources examined for the patterns
    (centres: list of (x, y, peak), brightest first), each one on the image minus the uniform part of the previous ones.
    Rings of step beams, ellipses with the shape of the beam centred on the source; pixels without sources, farther than
    d_clean_fwhm beams from them; c_j = least-squares value of ring j with the weight w = bowl_source_taper() (zero on all the
    source pixels), multiplied by its significance: 0 below z_lo, 1 above z_hi times the scatter of the same ring moved to
    random points (n_rand; outside the source and its rings up to j; >= cover_min of the pixels of the ring), as in the
    other measurements around the sources. Between the rings: linear; inside the first measurable ring: constant; zero beyond the last one.
    The share of bck and that of sub are measured on the same pixels. n_stop consecutive sources without any significant ring:
    the fainter ones are not examined.
    Returns dict: D1, D2 (maps of the bck share and of the sub share), items (as the bowls, unif=True), lines."""
    rng = np.random.default_rng() if rng is None else rng
    bck = np.asarray(bck, float); sub = np.asarray(sub, float)
    ny, nx = bck.shape
    V = np.asarray(valid, bool) & np.isfinite(bck) & np.isfinite(sub)
    Sm = (np.nan_to_num(np.asarray(src_map, float)) != 0) & V
    beam = (float(beam[0]), float(beam[1]), float(beam[2]))
    fw = max(beam[0], beam[1], 1.); beam_area = np.pi / (4. * np.log(2.)) * beam[0] * beam[1]
    out = dict(D1=np.zeros((ny, nx)), D2=np.zeros((ny, nx)), items=[], lines=[])
    clean = V & ~Sm & (beam_metric_distance(Sm, beam, d_clean_fwhm) > d_clean_fwhm)
    if np.sum(clean) < 100:
        return out
    w_src = bowl_source_taper(Sm, beam)
    sig = 1.4826 * np.median(np.abs(sub[clean] - np.median(sub[clean]))); sig = sig if sig > 0 else 1.
    zb = np.where(clean, bck - np.median(bck[clean]), 0.); zu = np.where(clean, sub - np.median(sub[clean]), 0.)
    n_ring = int(min(r_max_fwhm, side_frac * min(ny, nx) / fw) / step)
    if n_ring < 2:
        return out
    r_box = (n_ring + 1) * step + (1.) + ((2. * max(bck1_scale - 1., 0.))); m = int(np.ceil(r_box * fw)) + 1
    one = np.zeros((2 * m + 1, 2 * m + 1), dtype=bool); one[m, m] = True
    d = beam_metric_distance(one, beam, r_box + 0.5)
    jj = np.where(np.isfinite(d), np.floor(np.where(np.isfinite(d), d, 0.) / step + 0.5), -1).astype(int)
    jj[jj > n_ring] = -1; jj[m, m] = -1
    cy_all, cx_all = np.nonzero(clean)
    miss = 0
    for (x0, y0, peak) in centres:
        x0, y0 = int(x0), int(y0)
        yy, xx = np.nonzero(jj >= 1)
        k = jj[yy, xx]; qy = yy - m + y0; qx = xx - m + x0
        ok = (qy >= 0) & (qy < ny) & (qx >= 0) & (qx < nx)
        yy, xx, k, qy, qx = yy[ok], xx[ok], k[ok], qy[ok], qx[ok]
        ok = clean[qy, qx]
        yy, xx, k, qy, qx = yy[ok], xx[ok], k[ok], qy[ok], qx[ok]
        n_j = np.bincount(k, minlength=n_ring + 1)
        w = w_src[qy, qx]; den = np.bincount(k, w * w, minlength=n_ring + 1)
        div = np.where(den > 0, den, 1.)
        cb = np.bincount(k, w * zb[qy, qx], minlength=n_ring + 1) / div; cu = np.bincount(k, w * zu[qy, qx], minlength=n_ring + 1) / div
        usable = (n_j >= max(beam_area, 3.)) & (den > 0); usable[0] = False
        # the same rings at random points
        ref = [[] for _ in range(n_ring + 1)]
        pv_ = []   # (whole) values of all the rings around each random point
        for _t in range(20 * n_rand):
            if all(len(ref[j]) >= n_rand for j in np.nonzero(usable)[0]):
                break
            i_ = int(rng.integers(len(cy_all)))
            py = yy - m + int(cy_all[i_]); px = xx - m + int(cx_all[i_])
            ok = np.nonzero((py >= 0) & (py < ny) & (px >= 0) & (px < nx))[0]
            ok = ok[clean[py[ok], px[ok]]]
            iy = py[ok] - y0 + m; ix = px[ok] - x0 + m
            in_ = (iy >= 0) & (iy < d.shape[0]) & (ix >= 0) & (ix < d.shape[1])
            keep = np.ones(len(ok), dtype=bool); keep[in_] = d[iy[in_], ix[in_]] > step * k[ok][in_] + 1.5
            ok = ok[keep]
            wr = w_src[py[ok], px[ok]]
            nr = np.bincount(k[ok], minlength=n_ring + 1); dr = np.bincount(k[ok], wr * wr, minlength=n_ring + 1)
            sr = np.bincount(k[ok], wr * (zb[py[ok], px[ok]] + zu[py[ok], px[ok]]), minlength=n_ring + 1)
            okj_ = usable & (nr >= cover_min * n_j) & (dr > 0)
            for j in np.nonzero(okj_)[0]:
                if len(ref[j]) < n_rand:
                    ref[j].append(sr[j] / dr[j])
            v_ = np.full(n_ring + 1, np.nan); v_[okj_] = sr[okj_] / dr[okj_]; pv_.append(v_)
        Z = np.zeros(n_ring + 1); we = np.zeros(n_ring + 1); sc = np.full(n_ring + 1, np.nan)
        for j in np.nonzero(usable)[0]:
            if len(ref[j]) < 10:
                usable[j] = False
                continue
            r_ = np.asarray(ref[j]); sc[j] = r_.std()
            Z[j] = (cb[j] + cu[j] - r_.mean()) / max(sc[j], 1e-300)
            we[j] = np.clip((abs(Z[j]) - z_lo) / (z_hi - z_lo), 0., 1.) if Z[j] * (cb[j] + cu[j]) > 0 else 0.
        txt_w = ''
        if np.any(usable):
            # one decision for the whole profile: T = mean of Z^2 over the usable rings, and the
            # same for the rings around each random point (Z from the mean and scatter of the random points); the profile is
            # kept, with weight 1 at every usable ring, if T exceeds the T of all the random points (by chance once in
            # n + 1 sources), otherwise nothing. Before: a weight per ring (0 below z_lo, 1 above z_hi x scatter): where the
            # profile is a few x scatter at every ring, the weights jumped between 0 and 1 from one ring to the next and the
            # uniform part was a comb of thin rings (J1427), also imprinted in bck1 (its bck1 share removed from bck1)
            ju_ = np.nonzero(usable)[0]
            mu_r = np.array([np.mean(ref[j]) for j in ju_]); sc_r = np.maximum(sc[ju_], 1e-300)
            T_obs = float(np.mean(Z[ju_] ** 2))
            T_rnd = []
            for v_ in pv_:
                z_ = (v_[ju_] - mu_r) / sc_r; f_ = np.isfinite(z_)
                if np.sum(f_) >= max(0.5 * len(ju_), 1):
                    T_rnd.append(float(np.mean(z_[f_] ** 2)))
            sig_w = len(T_rnd) >= 10 and T_obs > max(T_rnd)
            we = np.where(usable, 1., 0.) if sig_w else np.zeros(n_ring + 1)
            txt_w = ('whole profile: mean Z^2 %.2f, at %d random points largest %.2f -> %s; '
                     % (T_obs, len(T_rnd), max(T_rnd) if T_rnd else np.nan, 'kept' if sig_w else 'not kept'))
        if not np.any(we > 0):
            miss += 1
            out['lines'].append('source at (x=%d, y=%d), peak %.0f x noise: %sno ring different from those at random points (largest difference %.1f x their scatter)'
                                % (x0, y0, peak / sig, txt_w, np.max(np.abs(Z)) if np.any(usable) else 0.))
            if miss >= n_stop:
                break
            continue
        miss = 0
        j0 = int(np.argmax(usable)); rk = step * np.arange(n_ring + 2)
        pb = np.r_[we * cb, 0.]; pu = np.r_[we * cu, 0.]
        j_end = None
        # profile up to the last usable ring j_end, unusable rings inside: linear between the
        # usable ones; beyond j_end: the value of j_end times the beam profile (unif_profile())
        ju_ = np.nonzero(usable)[0]; j_end = int(ju_[-1])
        ii_ = np.arange(j0, j_end + 1)
        pb[ii_] = np.interp(ii_, ju_, cb[ju_]); pu[ii_] = np.interp(ii_, ju_, cu[ju_])
        pb[:j0] = pb[j0]; pu[:j0] = pu[j0]
        tg_ = None; pb_all = None
        # plain means of bck and sub on the clean pixels of each ring, times the
        # weight of the ring; profile solved so that the removed mean of each ring equals them (unif_ring_solve())
        nn_ = np.maximum(n_j, 1)
        mb_ = np.bincount(k, zb[qy, qx], minlength=n_ring + 1) / nn_; mu_ = np.bincount(k, zu[qy, qx], minlength=n_ring + 1) / nn_
        tb_ = np.where(usable, we * mb_, np.nan); tu_ = np.where(usable, we * mu_, np.nan)
        dpx_ = np.full(d.shape, np.nan); wpx_ = np.zeros(d.shape); spx_ = np.zeros(d.shape, dtype=bool)
        dpx_[yy, xx] = d[yy, xx]; wpx_[yy, xx] = w_src[qy, qx]; spx_[yy, xx] = True
        b1_ = unif_ring_solve(dpx_, step, n_ring, j0, tb_, wpx_, spx_, j_end=j_end); b2_ = unif_ring_solve(dpx_, step, n_ring, j0, tu_, wpx_, spx_, j_end=j_end)
        if b1_ is not None and b2_ is not None:
            pb, pu = b1_, b2_
            # bck1 share applied without the taper: its profile solved without it
            pb_all = unif_ring_solve(dpx_, step, n_ring, j0, tb_, np.ones(d.shape), spx_, j_end=j_end)
            tg_ = (tb_ + tu_, we.copy())
        dd = np.where(np.isfinite(d), d, rk[-1] + 1.)
        if j_end is None:
            m1 = np.interp(dd, rk, pb, right=0.); m2 = np.interp(dd, rk, pu, right=0.)
        else:
            m1 = unif_profile(d, step, pb, j_end); m2 = unif_profile(d, step, pu, j_end)
        m1n = None
        if pb_all is not None:
            m1n = unif_profile(d, step, pb_all, j_end) if j_end is not None else np.interp(dd, rk, pb_all, right=0.)
        m1L = m1n; tail = 0.
        if m1n is not None and j_end is not None and bck1_scale > 1.:
            # the bck1 share ends with the profile of the scale of bck1 (bck1_scale FWHM: its
            # meshes), not of the beam: bck1 has no structure at smaller scales, a faster end was imprinted in it as a line.
            # The difference (tail beyond the last ring) belongs to the total too
            m1L = unif_profile(d, step, pb_all, j_end, width=bck1_scale); tail = m1L - m1n
        oy, ox = y0 - m, x0 - m
        ya, yb, xa, xb = max(oy, 0), min(oy + d.shape[0], ny), max(ox, 0), min(ox + d.shape[1], nx)
        s_ = (slice(ya, yb), slice(xa, xb)); w_ = np.where(V[s_], w_src[s_], 0.)
        a1 = m1[ya - oy:yb - oy, xa - ox:xb - ox] * w_; a2 = m2[ya - oy:yb - oy, xa - ox:xb - ox] * w_
        # bck1 share everywhere (bck1 is a smooth background, not cut by the source
        # pixels); the sub share takes the rest of the total (m1 + m2) x taper, i.e. its opposite on the source pixels
        a1u = (m1L if m1n is not None else m1)[ya - oy:yb - oy, xa - ox:xb - ox] * V[s_]
        tl_ = tail[ya - oy:yb - oy, xa - ox:xb - ox] * w_ if np.ndim(tail) else 0.
        a2 = a1 + a2 + tl_ - a1u; a1 = a1u
        out['D1'][s_] += a1; out['D2'][s_] += a2
        zb[s_] -= a1 * clean[s_]; zu[s_] -= a2 * clean[s_]
        out['items'].append(dict(label=0, x=x0, y=y0, peak=float(peak), flux=float(peak) * beam_area, w=1., unif=True, bbox=(y0, y0 + 1, x0, x0 + 1),
                                 box=(oy, oy + d.shape[0], ox, ox + d.shape[1]), d1=m1 if m1n is None else m1L, d2=m2 if m1n is None else m1 + m2 - m1n, tail=tail if np.ndim(tail) else None))
        if tg_ is not None:
            out['items'][-1].update(dmap=d, step=step, n_ring=n_ring, j0=j0, tgt=tg_[0], we=tg_[1], j_end=j_end)
        js = np.nonzero(usable)[0]
        out['lines'].append('source at (x=%d, y=%d), peak %.0f x noise: %suniform part at distance [beams]: value [x noise] (bck1 share; difference from the random points / their scatter; weight): %s'
                            % (x0, y0, peak / sig, txt_w, '; '.join('%g: %.2f (%.2f; %.1f; %.2f)' % (step * j, (cb[j] + cu[j]) / sig, cb[j] / sig, Z[j], we[j]) for j in js)))
    return out


def unif_profile(d, step, b, j_end, width=1.):
    """Profile of the uniform part at the beam-metric distance d [FWHM]: values b at the ring
    centres step*j, linear between them up to step*j_end; beyond, b[j_end] times the beam profile 2^(-4 x^2), x = d -
    step*j_end (0.5 at 0.5 FWHM, 0.06 at 1 FWHM: no sharp edge, the same profile as bowl_source_taper()). 0 where d is not
    finite."""
    d = np.asarray(d, float); fin = np.isfinite(d)
    de = step * j_end; dc = np.where(fin, np.minimum(d, de), 0.)
    v = np.interp(dc, step * np.arange(len(b)), b)
    x = np.where(fin & (d > de), d - de, 0.) / float(width)
    return np.where(fin, np.where(d > de, b[j_end] * 2. ** (-4. * x * x), v), 0.)


def unif_ring_solve(d, step, n_ring, j0, tgt, w, sel, j_end=None):
    """Profile of the uniform part of the patterns (values b at the ring centres
    step*j, j = 0..n_ring; linear between them as in rep_uniform_part(), constant inside ring j0, zero beyond n_ring) such
    that in every ring j with a target (tgt[j] finite) the mean over the pixels of sel of b(d) * w equals tgt[j]: the
    injected (or removed) mean of each ring equals the measured one, on the same kind of pixels (least squares, lstsq).
    d: beam-metric distance [FWHM] from the centre (same shape as w and sel). Returns b (n_ring + 2 values, the last 0)
    or None (no ring with pixels and target).
    j_end: profile of unif_profile() (beyond ring j_end: its value times the beam profile);
    rings up to j_end without a target or pixels take the mean of their neighbours (the last one: that of the previous)."""
    f = np.asarray(sel, bool) & np.isfinite(d)
    dd = np.asarray(d, float)[f]; ww = np.asarray(w, float)[f]
    jj = np.floor(dd / step + 0.5).astype(int)
    ok = (jj >= 1) & (jj <= n_ring)
    dd, ww, jj = dd[ok], ww[ok], jj[ok]
    tgt = np.asarray(tgt, float)
    rows = [j for j in range(1, n_ring + 1) if np.isfinite(tgt[j]) and np.any(jj == j)]
    if not rows:
        return None
    i0 = np.clip(np.floor(dd / step).astype(int), 0, n_ring); fr = dd / step - i0
    A = np.zeros((len(rows), n_ring + 2))
    if j_end is not None:
        j_end = int(min(j_end, n_ring)); bey = dd >= step * j_end
        gx = np.where(bey, 2. ** (-4. * (dd - step * j_end) ** 2), 0.)
    for r_, j in enumerate(rows):
        s = jj == j; n = float(np.sum(s))
        if j_end is not None:
            np.add.at(A[r_], j_end, np.sum(ww[s & bey] * gx[s & bey]) / n)
            s = s & ~bey
        np.add.at(A[r_], i0[s], ww[s] * (1. - fr[s]) / n)
        np.add.at(A[r_], i0[s] + 1, ww[s] * fr[s] / n)
    A[:, j0] += A[:, :j0].sum(axis=1)
    cols = np.arange(j0, (n_ring if j_end is None else j_end) + 1)
    y = [tgt[j] for j in rows]
    # rings without a target or pixels inside the measured range: value = mean of the two neighbours (no dip to zero)
    for c in range(max(j0 + 1, min(rows)), max(rows) if j_end is None else j_end + 1):
        if c not in rows:
            e = np.zeros(n_ring + 2); e[c] = 1.
            if j_end is not None and c == j_end:
                e[c - 1] -= 1.
            else:
                e[c - 1] -= .5; e[c + 1] -= .5
            A = np.vstack([A, e]); y.append(0.)
    sol = np.linalg.lstsq(A[:, cols], np.array(y), rcond=None)[0]
    b = np.zeros(n_ring + 2); b[cols] = sol; b[:j0] = b[j0]
    return b


def bowl_item_map(it, att):
    """Map (bck1 part + rest of the image) of the bowl attached to one source, in the box it['box'] of the
    item: stored with the item (it['d1'], it['d2']: rep_uniform_part()) or rebuilt with att['rebuild']
    (src_bowl_population(), which does not store the maps of its many items; its box may extend beyond the
    image)."""
    if it.get('d1') is not None:
        return it['d1'] + it['d2']
    d1, d2 = att['rebuild'](it)
    return d1 + d2


def noise_corr_area(img, mask, r_max):
    """Correlation area of the noise [pixels]: sum of rho(lag)^2 over the lags
    |lag| <= r_max, rho = autocorrelation coefficient of img over the pixels of mask (FFT estimate with the
    mask: sum of products of the pairs of valid pixels / number of pairs; values clipped at 5 robust sigma).
    For the sum of N squared normalized residuals of a Gaussian noise, the variance is 2 N x this area (area 1
    for uncorrelated noise; ~ beam area for noise convolved with a Gaussian beam)."""
    mask = np.asarray(mask, dtype=bool) & np.isfinite(img)
    if np.sum(mask) < 100:
        return 1.
    v = img[mask]
    med = np.median(v); s = 1.4826 * np.median(np.abs(v - med))
    if not s > 0:
        return 1.
    x = np.where(mask, np.clip(img - med, -5. * s, 5. * s), 0.)
    m = mask.astype(float)
    r = int(np.ceil(r_max))
    sh = (x.shape[0] + r + 1, x.shape[1] + r + 1)
    Fx = np.fft.rfft2(x, s=sh); Fm = np.fft.rfft2(m, s=sh)
    num = np.fft.irfft2(np.abs(Fx)**2, s=sh); den = np.fft.irfft2(np.abs(Fm)**2, s=sh)
    DY, DX = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing='ij')
    n_ = num[DY % sh[0], DX % sh[1]]; d_ = den[DY % sh[0], DX % sh[1]]
    ok = (DY**2 + DX**2 <= r_max**2) & (d_ > 0.1 * den[0, 0])
    c = np.where(ok, n_ / np.maximum(d_, 1e-30), 0.)
    if not c[r, r] > 0:
        return 1.
    rho = c / c[r, r]
    return float(max(np.sum(rho[ok]**2), 1.))


def src_multigauss_fit(D, S, X, Y, B, P0, Cb, omega_c, z_thr=5., k_add_max=10, max_nfev=100, max_nfev_large=30, s_max=None, neg_ok=None):
    """Model of one island of the source map (D: values of its N pixels, S: noise
    rms there, X, Y: their coordinates, B: fixed contribution of the other components of the same source) as a
    sum of K Gaussian components convolved with the beam (covariance Cb). Component k: flux F, centre (x, y),
    intrinsic covariance va v v^T + vb w w^T (v = (cos th, sin th), w = (-sin th, cos th): variances va, vb >= 0
    along two perpendicular axes at angle th; any orientation and size, also point-like; the derivatives with
    respect to va, vb do not vanish at zero size: with a Cholesky factor L L^T they did, and unresolved
    components could not grow - LOTSS280: slightly resolved lobes of 3C280 fitted with stacks of point-like
    components + one broad component, x2-3 the power at k > 0.25 cycles/pixel).
    P0: initial components (K0 x 6: F, x, y, va, vb, th), from the catalog. Least-squares fit of all of
    them (residuals (D - model)/S, analytic derivatives), then components are added one at a time (at the
    maximum of the normalized residual, point-like) while:
      (a) the residual is not compatible with the noise: z = (chi^2 - N) / sqrt(2 N omega_c) > z_thr
          (omega_c = correlation area of the noise, noise_corr_area());
      (b) the added component is significant: delta chi^2 / omega_c > p + z_thr sqrt(2p), p = 6 parameters
          (delta chi^2 of correlated noise ~ omega_c x chi^2 with p degrees of freedom; approximation);
      (c) at most k_add_max components added (limit of the computing time; arbitrary).
    An added component that converges onto an existing one (same position and shape) is merged with it
    (mg_merge()) and no other component is searched within 1 FWHM of that position; at most k_add_max attempts.
    A positive candidate that fails (b) ends the search.
    When a component is added, only it and the components within 3 FWHM of it are refitted, on the pixels within
    6 FWHM of it (the others fixed; faster; the delta chi^2, over all the pixels, is then a lower limit); at the
    end one refit of all the components.
    Each fit (trust-region method): stops when an iteration lowers chi^2 by less than 0.1 x omega_c (irrelevant
    change; arbitrary fraction), at most max_nfev evaluations, max_nfev_large for the large problems (pixels x
    parameters > 2e6: sparse derivatives; LOTSS280, 3C280: 55 components on 10560 pixels; limits of the computing
    time, arbitrary: 100 -> 30 changes z of the final model by 2%).
    s_max: upper bound of va, vb (intrinsic sigma^2; default: (extent of the fitted pixels)^2).
    Trust-region step: singular value decomposition for the small problems (with some LAPACK libraries not
    reproducible bit for bit: last-digit differences amplified by the stepwise procedure), iterative (LSMR) for
    the large ones; scale of the parameters from the norms of the columns of the derivatives (least_squares
    x_scale='jac'). The fits of the bright resolved sources stop at the limit of evaluations far from a minimum,
    at a point that depends on last-digit differences.
    Components of both signs. Each attempt fits two candidates, a positive
    component at the maximum of the normalized residual and a negative one at its deepest minimum among
    the pixels of neg_ok (the island; outside it the negative structure is background), and keeps the one that lowers
    chi^2 more (if significant: same threshold); a negative candidate that fails, or whose fitted centre falls outside
    neg_ok, is not tried again within 1 FWHM. Each component keeps the sign it was born with (bounds F >= 0 or
    F <= 0); a negative component is fitted alone, all the other components fixed, and never refitted together with
    the positive ones (the positive ones are refitted with the negative ones fixed): refitted together, a positive
    and a negative component at the same place can grow in opposite directions without changing the image
    (synthetic test: +2633 and -1917 for a source of 740); components of opposite sign are never merged; the
    negative ones are kept at the end. neg_ok: boolean per fitted pixel (None: all); all False: positive
    components only.
    Returns (P, info): P = final components (components with zero flux removed), info = dict(z_cat: catalog
    model (P0 as given), z_fit: P0 refitted, z_fin: final model, n_add, n_fail (failed attempts), chi2_cat,
    chi2_fin, N, z_hist (z after the refit and after each accepted attempt), add_sign (each accepted attempt:
    +1 / -1 component added, 0 merged with an existing one), n_neg, flux_neg (number and total flux of the negative
    components of the final model), n_fail_neg (negative candidates that failed))."""
    from scipy.optimize import least_squares
    D = np.asarray(D, float); S = np.asarray(S, float); X = np.asarray(X, float); Y = np.asarray(Y, float)
    B = np.asarray(B, float)
    N = len(D)
    det_b = Cb[0, 0] * Cb[1, 1] - Cb[0, 1]**2
    Vmax = (max(np.ptp(X), np.ptp(Y), 1.) + 1.)**2 if s_max is None else max(float(s_max), 1.)
    lo_c = np.array([0., X.min() - 1., Y.min() - 1., 0., 0., -4. * np.pi])
    hi_c = np.array([np.inf, X.max() + 1., Y.max() + 1., Vmax, Vmax, 4. * np.pi])

    def _eval(P, jac=False, Bx=None, ix=None):
        # model at the pixels (ix: subset of them; Bx: fixed part there, default B); jac=True: also the
        # derivatives, as a sparse matrix (each component only where its profile is > 1e-8 x its peak:
        # Mahalanobis distance^2 < 37)
        P = np.asarray(P, float).reshape(-1, 6)
        Xs, Ys = (X, Y) if ix is None else (X[ix], Y[ix])
        Ns = len(Xs)
        M = (B if ix is None else B[ix]).copy() if Bx is None else Bx.copy()
        J = None
        rows, cols, vals = [], [], []
        for k, (F, x0, y0, va, vb, th) in enumerate(P):
            c_, s_ = np.cos(th), np.sin(th)
            C00 = Cb[0, 0] + va * c_ * c_ + vb * s_ * s_; C01 = Cb[0, 1] + (va - vb) * c_ * s_; C11 = Cb[1, 1] + va * s_ * s_ + vb * c_ * c_
            det = C00 * C11 - C01**2
            I00, I01, I11 = C11 / det, -C01 / det, C00 / det
            dx, dy = Xs - x0, Ys - y0
            u0 = I00 * dx + I01 * dy; u1 = I01 * dx + I11 * dy
            g = np.exp(-0.5 * (dx * u0 + dy * u1)) / (2. * np.pi * np.sqrt(det))
            G = F * g
            M += G
            if jac:
                ii = np.nonzero(dx * u0 + dy * u1 < 37.)[0]
                g_, G_, a0, a1 = g[ii], G[ii], u0[ii], u1[ii]
                # d log G / dC = A = (u u^T - C^-1)/2; dC/dva = v v^T, dC/dvb = w w^T, dC/dth = (va - vb)(w v^T + v w^T)
                uv = a0 * c_ + a1 * s_; uw = -a0 * s_ + a1 * c_
                vIv = I00 * c_ * c_ + 2. * I01 * c_ * s_ + I11 * s_ * s_; wIw = I00 * s_ * s_ - 2. * I01 * c_ * s_ + I11 * c_ * c_
                vIw = (I11 - I00) * c_ * s_ + I01 * (c_ * c_ - s_ * s_)
                c = 6 * k
                for cc, v_ in ((c, g_), (c + 1, G_ * a0), (c + 2, G_ * a1), (c + 3, G_ * 0.5 * (uv * uv - vIv)),
                               (c + 4, G_ * 0.5 * (uw * uw - wIw)), (c + 5, G_ * (va - vb) * (uv * uw - vIw))):
                    rows.append(ii); cols.append(np.full(len(ii), cc)); vals.append(v_)
        if jac:
            from scipy.sparse import csr_matrix
            r_ = np.concatenate(rows) if rows else np.zeros(0, int)
            J = csr_matrix((np.concatenate(vals) if vals else np.zeros(0), (r_, np.concatenate(cols) if cols else np.zeros(0, int))), shape=(Ns, P.size))
        return M, J

    def _chi2(P):
        return float(np.sum(((D - _eval(P)[0]) / S)**2))

    def _z(chi2):
        return (chi2 - N) / np.sqrt(2. * N * max(omega_c, 1.))

    def _fit(P, Bx=None, ix=None):
        P = np.asarray(P, float).reshape(-1, 6)
        Ds, Ss = (D, S) if ix is None else (D[ix], S[ix])
        lo = np.tile(lo_c, len(P)); hi = np.tile(hi_c, len(P))
        # each component keeps its sign: negative ones F <= 0
        ng_ = P[:, 0] < 0
        lo[0::6] = np.where(ng_, -np.inf, 0.); hi[0::6] = np.where(ng_, 0., np.inf)
        eps = 1e-6 * (1. + np.abs(np.where(np.isfinite(lo), lo, 0.))); eps_h = 1e-6 * (1. + np.abs(np.where(np.isfinite(hi), hi, 0.)))
        p0 = np.minimum(np.maximum(P.ravel(), lo + eps), np.where(np.isfinite(hi), hi - eps_h, np.inf))
        from scipy.sparse import diags
        Wm = diags(-1. / Ss)
        if len(Ds) * len(p0) <= 2e6:    # small problems: dense derivatives, exact trust-region steps (faster)
            jf = lambda p: (Wm @ _eval(p, True, Bx, ix)[1]).toarray()
            ts = 'exact'
        else:
            jf = lambda p: (Wm @ _eval(p, True, Bx, ix)[1]).tocsr()
            ts = 'lsmr'
        # stop when an iteration lowers chi^2 by less than 0.1 x omega_c (a tenth of the chi^2 of one independent
        # element of the noise: irrelevant; relative tolerance of least_squares = that / chi^2)
        chi2_0 = float(np.sum(((Ds - _eval(p0, Bx=Bx, ix=ix)[0]) / Ss)**2))
        ftol_ = float(np.clip(0.1 * max(omega_c, 1.) / max(chi2_0, 1e-30), 1e-8, 1e-2))
        # limit of evaluations according to the problem size
        nfev_max_ = max_nfev if ts == 'exact' else max_nfev_large
        tro_ = {}
        # scale of the parameters: see the docstring
        xs_ = 'jac'
        r_ = least_squares(lambda p: (Ds - _eval(p, Bx=Bx, ix=ix)[0]) / Ss, p0, jac=jf, bounds=(lo, hi), method='trf', x_scale=xs_,
                           tr_solver=ts, tr_options=tro_, ftol=ftol_, xtol=1e-8, gtol=1e-8, max_nfev=nfev_max_)
        nfev_.append(r_.nfev)
        n_lim_[0] += int(r_.nfev >= nfev_max_)   # fit stopped by the limit of evaluations
        return r_.x.reshape(-1, 6), 2. * float(r_.cost)   # chi^2 over the fitted pixels

    nfev_ = []; n_lim_ = [0]
    P0 = np.asarray(P0, float).reshape(-1, 6)
    chi2_cat = _chi2(P0)
    Ps = P0.copy()
    Ps[:, 0] = np.maximum(Ps[:, 0], 1e-6 * max(np.max(np.abs(D)), 1e-30) * 2. * np.pi * np.sqrt(det_b))
    P, chi2 = _fit(Ps)
    if chi2 > chi2_cat:    # the catalog model is better (failed fit): start from it
        P, chi2 = P0.copy(), chi2_cat
    z_fit = _z(chi2)
    thr_d = 6. + z_thr * np.sqrt(12.)
    # added components: refit of the new component and of those within 3 FWHM of it (the others fixed: faster;
    # the delta chi^2 is then a lower limit), then one refit of all of them
    r_loc = 3. * 2.3548 * np.sqrt(np.max(np.linalg.eigvalsh(Cb)))
    fw_b = r_loc / 3.
    exhausted = np.zeros(N, dtype=bool)
    n_add = 0; n_iter = 0
    n_fail = 0
    zh_ = [_z(chi2)]; sg_ = []
    # negative components centred only on the pixels of neg_ok (the island: outside it the
    # negative structure is background - bowls, artefacts - not source; NVSS286: negative components 1.5 FWHM from
    # small sources, larger in flux than the source, total model flux < 0); exh_n: minima where a negative
    # component already failed (not tried again)
    nok_ = np.ones(N, dtype=bool) if neg_ok is None else np.asarray(neg_ok, bool)
    exh_n = np.zeros(N, dtype=bool); n_fail_neg = 0

    def _try(i, Fn):
        # candidate component at pixel i, starting flux Fn: fitted with the positive components within r_loc (the
        # others fixed). A negative component is fitted alone, all the others fixed (user's rule: the main emission
        # fixed): refitted together, a positive and a negative component at the same place grew in opposite
        # directions without changing the image (synthetic island: +2633 and -1917 for a source of 740)
        loc = np.hypot(P[:, 1] - X[i], P[:, 2] - Y[i]) < r_loc
        loc &= P[:, 0] > 0
        if Fn < 0:
            loc[:] = False
        ix = np.nonzero(np.hypot(X - X[i], Y - Y[i]) < 2. * r_loc)[0]
        Bx = _eval(P[~loc], ix=ix)[0]
        Pl, _ = _fit(np.vstack([P[loc], [Fn, X[i], Y[i], 0., 0., 0.]]), Bx, ix)
        chi2n = _chi2(np.vstack([P[~loc], Pl]))
        ok = bool((chi2 - chi2n) / max(omega_c, 1.) > thr_d)
        if ok and Fn < 0:
            # the fitted centre of a negative component must lie on neg_ok (nearest fitted pixel)
            kk = int(np.argmin((X - Pl[-1, 1])**2 + (Y - Pl[-1, 2])**2))
            ok = bool(nok_[kk] and np.hypot(X[kk] - Pl[-1, 1], Y[kk] - Pl[-1, 2]) < 1.)
        return dict(i=i, Fn=Fn, loc=loc, Pl=Pl, chi2n=chi2n, ok=ok)

    while _z(chi2) > z_thr and n_iter < k_add_max:
        n_iter += 1
        Rr = (D - _eval(P)[0]) / S
        Rp = np.where(exhausted, -np.inf, Rr)
        ip = int(np.argmax(Rp))
        cand = [ip] if Rp[ip] > 0 else []
        # also the deepest minimum of the residual on neg_ok, with a negative component: both
        # candidates are fitted and the one that lowers chi^2 more is kept (one attempt). Chosen by the height
        # of the residual alone, the negative one was taken where a positive one lowered chi^2 twice as much and
        # the search ended farther from the noise (LOTSS280: z 33 or 11.7 instead of 4.6); with the positive
        # candidate first and the negative one only when it failed, final z of the brightest islands 1.2-1.6 x
        # higher than with both (FIRST295, LOTSS280, NVSS286, SUMSS: 3 fits of the same data each)
        Rn = np.where(exhausted | exh_n | ~nok_, -np.inf, -Rr)
        jn = int(np.argmax(Rn))
        if Rn[jn] > 0:
            cand.append(jn)
        if not cand:
            break
        tr_ = [_try(i, Rr[i] * S[i] * 2. * np.pi * np.sqrt(det_b)) for i in cand]
        for t_ in tr_:
            if t_['Fn'] < 0 and not t_['ok']:
                exh_n |= np.hypot(X - X[t_['i']], Y - Y[t_['i']]) < fw_b
                n_fail_neg += 1
        good = [t_ for t_ in tr_ if t_['ok']]
        if not good:
            break
            # failed attempt: no component at this maximum; no other attempt within
            # 1 FWHM of it, the next maximum of the residual is tried (counts in the k_add_max attempts). Before
            # ('STOP'): the search ended at the first failure (SUMSS, PKS 1934-638: no component added at all)
            for t_ in tr_:
                if t_['Fn'] > 0:
                    exhausted |= np.hypot(X - X[t_['i']], Y - Y[t_['i']]) < fw_b
            n_fail += 1
            continue
        t_ = min(good, key=lambda t: t['chi2n'])
        i, Fn, loc, Pl, chi2n = t_['i'], t_['Fn'], t_['loc'], t_['Pl'], t_['chi2n']
        # the added component converged onto an existing one (same position and shape): no new component
        # (the improvement comes from the refit of the others); merged, and no other component is searched
        # within 1 FWHM of this position
        Pm = mg_merge(Pl)
        if len(Pm) < len(Pl):
            exhausted |= np.hypot(X - X[i], Y - Y[i]) < fw_b
            sg_.append(0)
        else:
            n_add += 1
            sg_.append(1 if Fn > 0 else -1)
        P, chi2 = np.vstack([P[~loc], Pm]), chi2n
        zh_.append(_z(chi2))
    if n_iter > 0:
        ng_ = P[:, 0] < 0
        if np.any(ng_):
            # final refit of the positive components only, the negative ones fixed
            Pg, chi2g = _fit(P[~ng_], _eval(P[ng_])[0])
            Pg = np.vstack([Pg, P[ng_]])
        else:
            Pg, chi2g = _fit(P)
        if chi2g < chi2:
            P, chi2 = Pg, chi2g
    P = mg_merge(P[(P[:, 0] > 0) | (P[:, 0] < 0)])
    return P, dict(z_cat=_z(chi2_cat), z_fit=z_fit, z_fin=_z(chi2), n_add=n_add, n_fail=n_fail, chi2_cat=chi2_cat, chi2_fin=chi2, N=N, nfev=nfev_,
                   x_scale='JAC', n_at_limit=n_lim_[0], z_hist=zh_, add_sign=sg_, n_neg=int(np.sum(P[:, 0] < 0)), n_fail_neg=n_fail_neg,
                   flux_neg=float(np.sum(P[P[:, 0] < 0, 0])))


def mg_merge(P, d_pos=0.1, d_cov=0.1):
    """Components of src_multigauss_fit() (rows F, x, y, va, vb, th) that coincide
    (centres closer than d_pos pixels, intrinsic covariances differing by less than d_cov pixels^2) merged into
    one: total flux, flux-weighted centre and second moments (the sum is unchanged when they coincide exactly)."""
    P = np.asarray(P, float).reshape(-1, 6)
    def _cov(r):
        v = np.array([np.cos(r[5]), np.sin(r[5])]); w = np.array([-np.sin(r[5]), np.cos(r[5])])
        return r[3] * np.outer(v, v) + r[4] * np.outer(w, w)
    out = []
    used = np.zeros(len(P), dtype=bool)
    for i in np.argsort(-P[:, 0]):
        if used[i]:
            continue
        grp = [i]
        for j in range(len(P)):
            if (j != i and not used[j] and (P[j, 0] < 0) == (P[i, 0] < 0) and np.hypot(P[j, 1] - P[i, 1], P[j, 2] - P[i, 2]) < d_pos
                    and np.linalg.norm(_cov(P[j]) - _cov(P[i])) < d_cov):
                # only components of the same sign
                grp.append(j)
        used[grp] = True
        if len(grp) == 1:
            out.append(P[i]); continue
        F = np.sum(P[grp, 0])
        if not (F > 0 or F < 0):   # groups of negative components kept
            continue
        w_ = P[grp, 0] / F
        xm, ym = np.sum(w_ * P[grp, 1]), np.sum(w_ * P[grp, 2])
        C = sum(w_[k] * (_cov(P[g]) + np.outer([P[g, 1] - xm, P[g, 2] - ym], [P[g, 1] - xm, P[g, 2] - ym])) for k, g in enumerate(grp))
        ev, V = np.linalg.eigh(C)
        out.append([F, xm, ym, max(ev[1], 0.), max(ev[0], 0.), np.arctan2(V[1, 1], V[0, 1])])
    return np.array(out).reshape(-1, 6)


def mg_comp_shape(va, vb, th_rad, Cb):
    """Intrinsic shape of a component of src_multigauss_fit() (variances va, vb
    along the axes at th_rad, th_rad + 90 deg) in the parameters of the injection loop: (a, b) intrinsic sigmas
    (major, minor), theta = orientation of the major axis [deg, counterclockwise from +x, as Gaussian2DKernel],
    size_factor = sqrt(observed area / beam area) (observed = convolved with the beam), axis_ratio = b/a
    (src_intrinsic_sigmas() returns (a, b) again from size_factor, axis_ratio, theta)."""
    v = np.array([np.cos(th_rad), np.sin(th_rad)]); w = np.array([-np.sin(th_rad), np.cos(th_rad)])
    va, vb = max(float(va), 0.), max(float(vb), 0.)
    Ci = va * np.outer(v, v) + vb * np.outer(w, w)
    a, b = np.sqrt(max(va, vb)), np.sqrt(min(va, vb))
    th = (np.degrees(th_rad) + (0. if va >= vb else 90.)) % 180.
    sf = (np.linalg.det(Cb + Ci) / np.linalg.det(Cb))**0.25
    q = b / a if a > 1e-6 else 1.
    return a, b, th, sf, q


def mg_stamp(shape, fx, fy, flux, size_factor, axis_ratio, pa, fwhm_a, fwhm_b, beam_pa):
    """Stamp (array of the given shape, centre = index (ny//2, nx//2) as the beam
    stamp of the injection loop) of a component of a multi-Gaussian model: Gaussian with covariance = beam +
    intrinsic (src_intrinsic_sigmas(), the same parameters as the injection loop), centred at (fx, fy) pixels from
    the centre of the stamp (sub-pixel position: the relative positions of the components of a model are kept
    exactly; rounded to the pixel, LOTSS280 had x2.5-6 the power of 3C280 at k = 0.25-0.35 cycles/pixel),
    sampled at the pixel centres (as in the fit), normalized to the total flux. No minimum intrinsic sigma
    (min_sigma=0: the 0.3 pixels of the injection loop, needed by the discrete kernel there, gave 0.3 x 0.3
    pixels to the unresolved components of the models: J1427, peak -4.5%, power at < 1 beam x0.68)."""
    Cb = beam_covariance(fwhm_a, fwhm_b, beam_pa)
    if size_factor > 1.:
        sx, sy = src_intrinsic_sigmas(size_factor, axis_ratio, pa, fwhm_a, fwhm_b, beam_pa, min_sigma=0.)
        t = np.deg2rad(pa); v = np.array([np.cos(t), np.sin(t)]); w = np.array([-np.sin(t), np.cos(t)])
        Cb = Cb + sx**2 * np.outer(v, v) + sy**2 * np.outer(w, w)
    I = np.linalg.inv(Cb)
    ny_, nx_ = shape
    dy, dx = np.mgrid[0:ny_, 0:nx_].astype(float)
    dx -= nx_ // 2 + fx; dy -= ny_ // 2 + fy
    st = np.exp(-0.5 * (I[0, 0] * dx * dx + 2. * I[0, 1] * dx * dy + I[1, 1] * dy * dy))
    return st * (flux / max(np.sum(st), 1e-300))


def src_realistic_deform(fluxes, size_factors, axis_ratios, pa, xs, ys, group, anchors, fwhm_a, fwhm_b, beam_pa, fwhm_max,
                         rng, diff=0.3, t_max=0.3, n_bisect=14, l_min_fwhm=1., fixed=()):
    """Sources similar to the original ones, not identical.

    Every group with >= 2 components (one extended source: its catalog Gaussians or its fitted multi-Gaussian model)
    is deformed at random:
    - positions: the components are moved by a smooth random displacement field (Gaussian random field, x and y
      independent, correlation exp(-r^2 / 2 L^2)), so that neighbouring components move together (a continuous
      jet bends or stretches, it does not break into lumps and holes, as independent shifts of overlapping
      Gaussians would do). L = flux-weighted rms distance of the components from the anchor (at least l_min_fwhm
      beam FWHM). The anchor (peak of the island: centre of the radial/elliptical patterns and of the local
      background attached to the source) does not move: the displacement of the field at the anchor is subtracted;
    - fluxes: each component x exp(g), g = smooth random field with the same correlation, 0 at the anchor; then
      all scaled to keep the total flux of the group;
    - amount (default): t is chosen by bisection so that
      sum|deformed model - model| / sum|model| = diff (model = sum of the components convolved with the beam,
      rendered on a common grid): the fraction of the flux of the source that changes place (0 = identical, 2 =
      completely displaced), the same meaning for any image. A flux measure, not an rms one: the rms is dominated by
      the bright compact core (which does not move), and with it the faint extended emission around a core would be
      displaced by more than the size of the source (MKAT45: 62 pixels for L = 39). If diff is not
      reached at t_max, t_max is used: t_max = 0.3 limits the displacements to 0.3 L (sqrt(2) x 0.3 L far from the
      anchor) and the flux variations to 30%. Without the limit (t_max = 1) a source dominated by a
      compact core (which does not move) has its faint parts scrambled to reach the target (LOTSS295: 3C295 with the
      crests of its artefacts, 129 components, displaced by 20 pixels rms for L = 14). A fixed t for every source
      (the same fraction of its size) gives differences from 1% to 164%;
    - flip: with probability 1/2 rotation by 180 deg around the anchor (the only rotation that leaves any
      interferometric beam unchanged; the Gaussian components are symmetric, their orientation does not change).
    Groups in fixed (sources touching the border of the valid area) are neither deformed nor flipped: their model
    describes only the visible part of the source, cut by the border (MKAT45: flipped, the visible part of the
    source cut by the left border moved outside, lost with half of its bowl; deformed, the cut changed: power of the
    sources at 1-4 beams x1.33-1.39, 0.94-1.02 without that source).
    Single components (point-like or simple sources) are not changed.
    Arbitrary choices (stated, not tuned on the test images): squared-exponential correlation, L = flux-weighted rms
    radius (min 1 FWHM), the same amplitude t for displacements (in units of L) and log-fluxes, t_max,
    diff (SRC_REALISTIC_DIFF).
    Returns dict(xs, ys, fluxes, flip={gid: (anchor x, anchor y)} of the flipped groups, info=[per group])."""
    xs = np.array(xs, dtype=float); ys = np.array(ys, dtype=float); fl = np.array(fluxes, dtype=float)
    pa_r = np.where(np.isfinite(pa), pa, 0.)
    Cb = beam_covariance(fwhm_a, fwhm_b, beam_pa)
    flipped = {}; info = []
    for gid in np.unique(group):
        mg = np.where(group == gid)[0]
        if len(mg) < 2 or gid not in anchors or int(gid) in fixed:
            continue
        ax, ay = anchors[gid]
        f0 = fl[mg].copy(); x0 = xs[mg].copy(); y0 = ys[mg].copy()
        w_ = np.abs(f0)
        if not np.sum(w_) > 0:
            continue
        L = max(np.sqrt(np.sum(w_ * ((x0 - ax)**2 + (y0 - ay)**2)) / np.sum(w_)), l_min_fwhm * fwhm_max)
        # random fields at the components and at the anchor (index 0)
        px_ = np.concatenate([[ax], x0]); py_ = np.concatenate([[ay], y0])
        C = np.exp(-((px_[:, None] - px_[None, :])**2 + (py_[:, None] - py_[None, :])**2) / (2. * L * L))
        ev_, V_ = np.linalg.eigh(C)
        R_ = V_ * np.sqrt(np.clip(ev_, 0., None))
        U = R_ @ rng.standard_normal((len(px_), 3))
        U = U[1:] - U[0]                               # 0 at the anchor
        # covariance of each component (beam + intrinsic) and half size of its window
        inv_ = []; h_ = []
        for i in mg:
            C_ = Cb.copy()
            if size_factors[i] > 1.:
                sx_, sy_ = src_intrinsic_sigmas(size_factors[i], axis_ratios[i], pa_r[i], fwhm_a, fwhm_b, beam_pa, min_sigma=0.)
                t_ = np.deg2rad(pa_r[i]); v_ = np.array([np.cos(t_), np.sin(t_)]); u_ = np.array([-np.sin(t_), np.cos(t_)])
                C_ = C_ + sx_**2 * np.outer(v_, v_) + sy_**2 * np.outer(u_, u_)
            inv_.append(np.linalg.inv(C_)); h_.append(int(np.ceil(4. * np.sqrt(np.max(np.linalg.eigvalsh(C_))))) + 1)
        h_ = np.array(h_)
        # common grid: original and maximally deformed positions + windows
        xm_ = np.concatenate([x0, x0 + t_max * L * U[:, 0]]); ym_ = np.concatenate([y0, y0 + t_max * L * U[:, 1]])
        hm_ = int(np.max(h_))
        X0, Y0 = int(np.floor(xm_.min())) - hm_, int(np.floor(ym_.min())) - hm_
        nx_, ny_ = int(np.ceil(xm_.max())) + hm_ + 1 - X0, int(np.ceil(ym_.max())) + hm_ + 1 - Y0

        def _render(xx, yy, ff):
            G = np.zeros((ny_, nx_))
            for k in range(len(mg)):
                xc_, yc_ = xx[k] - X0, yy[k] - Y0
                a1, a2 = max(int(np.floor(xc_)) - h_[k], 0), min(int(np.floor(xc_)) + h_[k] + 1, nx_)
                b1, b2 = max(int(np.floor(yc_)) - h_[k], 0), min(int(np.floor(yc_)) + h_[k] + 1, ny_)
                dy_, dx_ = np.mgrid[b1:b2, a1:a2].astype(float)
                dx_ -= xc_; dy_ -= yc_
                I_ = inv_[k]
                st_ = np.exp(-0.5 * (I_[0, 0] * dx_ * dx_ + 2. * I_[0, 1] * dx_ * dy_ + I_[1, 1] * dy_ * dy_))
                G[b1:b2, a1:a2] += st_ * (ff[k] / max(np.sum(st_), 1e-300))
            return G

        def _deform(t):
            xx = x0 + t * L * U[:, 0]; yy = y0 + t * L * U[:, 1]
            ff = f0 * np.exp(t * U[:, 2])
            sc_ = np.sum(f0) / np.sum(ff) if np.sum(ff) != 0 else np.nan
            if not (np.isfinite(sc_) and sc_ > 0):
                ff = f0.copy()                         # (negative components) flux variation skipped
            else:
                ff = ff * sc_
            return xx, yy, ff

        M0 = _render(x0, y0, f0); n0 = np.sum(np.abs(M0))
        if not n0 > 0:
            continue
        def _D(t):
            return np.sum(np.abs(_render(*_deform(t)) - M0)) / n0
        lo, hi = 0., t_max
        if _D(hi) <= diff:
            t_ = hi; D_ = _D(hi)
        else:
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                if _D(mid) < diff:
                    lo = mid
                else:
                    hi = mid
            t_ = 0.5 * (lo + hi); D_ = _D(t_)
        xx, yy, ff = _deform(t_)
        fl_ = bool(rng.random() < 0.5)
        if fl_:
            xx = 2. * ax - xx; yy = 2. * ay - yy
            flipped[int(gid)] = (int(round(ax)), int(round(ay)))
        xs[mg] = xx; ys[mg] = yy; fl[mg] = ff
        info.append(dict(gid=int(gid), x=float(ax), y=float(ay), n=len(mg), flux=float(np.sum(f0)), L=float(L), t=float(t_), D=float(D_),
                         flip=fl_, shift_rms=float(t_ * L * np.sqrt(np.mean(U[:, 0]**2 + U[:, 1]**2)))))
    return dict(xs=xs, ys=ys, fluxes=fl, flip=flipped, info=info)

def spur_height_maps(D, valid, fwhm, cell_fwhm=10.):
    """Height of the detections in units of the LOCAL fluctuation level of the image.

    D is averaged with a Gaussian of the beam FWHM (each value is a weighted mean of the pixels within about one beam,
    not a single pixel); in square cells of cell_fwhm FWHM the median and the rms of the pixels BELOW the median are
    measured (real sources are positive and only populate the upper half; noise and artefacts populate both halves)
    and interpolated bilinearly between the cell centres (cells with < 30% valid pixels: median of the others).
    Returns (Hpos, Hneg, lev, lev_ref, eps):
      Hpos / Hneg: maximum within 0.5 FWHM of +(Ds - median) / lev and of -(Ds - median) / lev (height of a positive /
                   negative detection centred on each pixel), Ds = beam-averaged image;
      lev:         local level map (rms below the local median);
      lev_ref:     median of lev over the valid pixels (typical level of the image);
      eps:         relative statistical error of lev, 1/sqrt(number of beams in a cell).
    The same map is used for the positive and the negative detections (homogeneous comparison)."""
    from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
    v = valid & np.isfinite(D)
    s = fwhm / 2.3548
    Ds = gaussian_filter(np.where(v, D, 0.), s) / np.maximum(gaussian_filter(v * 1., s), 1e-6)
    Ds[~v] = 0.
    c = max(int(round(cell_fwhm * fwhm)), 4)
    ny, nx = D.shape
    gy, gx = (ny + c - 1) // c, (nx + c - 1) // c
    mg = np.full((gy, gx), np.nan); sg = np.full((gy, gx), np.nan)
    for a in range(gy):
        for b in range(gx):
            t_ = Ds[a*c:(a+1)*c, b*c:(b+1)*c][v[a*c:(a+1)*c, b*c:(b+1)*c]]
            if t_.size < 0.3 * c * c:
                continue
            m_ = np.median(t_)
            lo = t_[t_ < m_] - m_
            if lo.size == 0:
                continue
            mg[a, b] = m_; sg[a, b] = np.sqrt(np.mean(lo**2))
    for g in (mg, sg):
        if np.all(~np.isfinite(g)):
            g[:] = 0.
        g[~np.isfinite(g)] = np.nanmedian(g)
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy = np.clip((yy + .5) / c - .5, 0, gy - 1); cx = np.clip((xx + .5) / c - .5, 0, gx - 1)
    Ds = np.where(v, Ds - map_coordinates(mg, [cy, cx], order=1), 0.)
    lev = map_coordinates(sg, [cy, cx], order=1)
    lev_ref = float(np.median(lev[v])) if np.any(v) else 1.
    lev = np.where(lev > 0, lev, max(lev_ref, 1e-30))
    r = max(int(round(.5 * fwhm)), 1)
    fp = np.hypot(*np.mgrid[-r:r+1, -r:r+1]) <= r + 1e-9
    Hpos = maximum_filter(Ds, footprint=fp) / lev
    Hneg = maximum_filter(-Ds, footprint=fp) / lev
    eps = 1. / np.sqrt(max(c * c / (np.pi / (4. * np.log(2.)) * fwhm**2), 1.))
    return Hpos, Hneg, lev, lev_ref, eps


def spur_fractions(h_pos, h_neg, K=40):
    """Expected fraction of spurious detections as a function of the height.

    Artefacts (crests and troughs of the ripples around bright sources) and noise have both signs, real sources are
    positive only: in each class of height the number of detections of the sign-inverted image (h_neg) estimates the
    number of spurious positive detections (h_pos). Classes with K negatives each, from the highest down (the remainder
    goes into the lowest class): statistical error of each fraction ~1/sqrt(K); no fixed edges. Above the highest
    negative: fraction 0. Returns (edges, frac): class j = (edges[j], edges[j+1]], frac[j] = min(N_neg/N_pos, 1)."""
    hn = np.sort(np.asarray(h_neg, dtype=float)[np.isfinite(h_neg)])[::-1]
    hp = np.asarray(h_pos, dtype=float)
    if hn.size == 0:
        return np.array([-np.inf, np.inf]), np.array([0.])
    bnd = hn[K-1::K]
    low = bnd[:-1] if bnd.size > 1 else np.array([])
    edges = np.concatenate([[-np.inf], np.sort(low), [hn[0]]])
    frac = np.zeros(len(edges) - 1)
    for j in range(len(edges) - 1):
        npos = np.sum((hp > edges[j]) & (hp <= edges[j+1]))
        nneg = np.sum((hn > edges[j]) & (hn <= edges[j+1]))
        frac[j] = min(nneg / npos, 1.) if npos > 0 else 0.
    return edges, frac


def spur_frac_of(h, edges, frac):
    """Fraction of spurious detections at the heights h (classes of spur_fractions(); 0 above them)."""
    h = np.atleast_1d(np.asarray(h, dtype=float))
    j = np.searchsorted(edges, h, side='left') - 1
    out = np.zeros(h.shape)
    ok = (j >= 0) & (j < len(frac))
    out[ok] = frac[j[ok]]
    return out


def src_multigauss_population(src_map, img, rms, valid, fwhm_a, fwhm_b, beam_pa, fwhm_max, fluxes, size_factors,
                              axis_ratios, theta, xs, ys, group, z_thr=5., k_add_max=10, rng=None):
    """Components of the simulated sources replaced by multi-Gaussian models where
    the Gaussian models from the catalog do not describe the original source.
    Island = connected region of the source map (src_map != 0: pixels of the removed sources, above the
    extraction threshold); its components = catalog components whose position falls on it. For each island
    with components, not touching the border of the valid area (incomplete): model of its pixels and of a
    margin of 1 FWHM around it (image - large-scale background img; other islands excluded) = catalog
    Gaussians of its components (flux, size from flux/peak, axis ratio, catalog orientation; convolved with the
    beam) + those of the other components of the same group (fixed); residual normalized by the local RMS map;
    z = (chi^2 - N) / sqrt(2 N omega_c) (omega_c = correlation area of the noise measured on the image outside
    the sources, noise_corr_area()). If z > z_thr: src_multigauss_fit() (refit + added components) and, if at
    least one added component is significant, the components of the island are replaced by the fitted ones
    (otherwise the catalog Gaussians are kept; also without added components, if the
    refitted model is significantly better than the catalog one, delta chi^2 / omega_c > p + z_thr sqrt(2p), p = 6 x
    number of catalog components). The model keeps the orientation of the image (not rotated); positions =
    positions of the model components in the original frame (so that every shift of the group moves the model
    rigidly).
    Returns dict with the new per-component arrays (fluxes, size_factors, axis_ratios, theta, xs, ys, group),
    pa_fix (orientation of the model components, NaN for the others), model
    (True for the model components), info (one dict per replaced island), omega_c."""
    from scipy.ndimage import label as _lab, distance_transform_edt as _edt, binary_dilation as _dil
    import time as _time
    if rng is None:
        rng = np.random.default_rng()
    fluxes = np.asarray(fluxes, float); size_factors = np.asarray(size_factors, float)
    axis_ratios = np.asarray(axis_ratios, float); theta = np.asarray(theta, float)
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); group = np.asarray(group)
    ny, nx = src_map.shape
    Cb = beam_covariance(fwhm_a, fwhm_b, beam_pa)
    det_b = np.linalg.det(Cb)
    valid = np.asarray(valid, bool) & (rms > 0) & np.isfinite(rms)
    srcs = (src_map != 0)
    nmask = valid & ~_dil(srcs, iterations=max(1, int(np.ceil(fwhm_max)))) & np.isfinite(img)
    omega_c = noise_corr_area(np.where(nmask, img / np.where(rms > 0, rms, 1.), 0.), nmask, 3. * fwhm_max)
    lab, n_lab = _lab(srcs)
    dist = _edt(np.pad(valid, 1))[1:-1, 1:-1]
    xi = np.clip(np.round(xs).astype(int), 0, nx - 1); yi = np.clip(np.round(ys).astype(int), 0, ny - 1)
    isl = lab[yi, xi]

    def _cat_row(i):
        # catalog component -> (F, x, y, va, vb, th): intrinsic variances from src_intrinsic_sigmas()
        if size_factors[i] > 1.:
            sx, sy = src_intrinsic_sigmas(size_factors[i], axis_ratios[i], theta[i], fwhm_a, fwhm_b, beam_pa)
        else:
            sx, sy = 0., 0.
        return [fluxes[i], xs[i], ys[i], sx**2, sy**2, np.deg2rad(theta[i])]

    def _gauss(row, X, Y):
        F, x0, y0, va, vb, th = row
        v = np.array([np.cos(th), np.sin(th)]); w = np.array([-np.sin(th), np.cos(th)])
        C = Cb + va * np.outer(v, v) + vb * np.outer(w, w)
        Ii = np.linalg.inv(C); dx, dy = X - x0, Y - y0
        return F * np.exp(-0.5 * (Ii[0, 0] * dx * dx + 2. * Ii[0, 1] * dx * dy + Ii[1, 1] * dy * dy)) / (2. * np.pi * np.sqrt(np.linalg.det(C)))

    replaced = np.zeros(len(fluxes), dtype=bool)
    new = dict(fluxes=[], size_factors=[], axis_ratios=[], theta=[], xs=[], ys=[], group=[])
    info = []
    n_test = 0; n_bad = 0
    n_negtot = 0
    n_mrg = max(1, int(np.ceil(fwhm_max)))
    for il in np.unique(isl[isl > 0]):
        ic = np.where(isl == il)[0]
        isl_px = (lab == il) & valid
        Yi, Xi = np.where(isl_px)
        if len(Xi) < 12 or np.min(dist[Yi, Xi]) < 1.5:
            continue
        n_test += 1
        # fitted pixels: the island and a margin of 1 FWHM around it (without the other islands), on the image
        # (image - large-scale background: equal to the source map inside the island): outside the island the
        # profile is constrained too (on the island alone, truncated at the extraction threshold, the wings and
        # the total flux of a component are free: crests of LOTSS280 fitted with 2-4 x their flux)
        ya_, yb_ = max(Yi.min() - n_mrg - 1, 0), min(Yi.max() + n_mrg + 2, ny)
        xa_, xb_ = max(Xi.min() - n_mrg - 1, 0), min(Xi.max() + n_mrg + 2, nx)
        sub_ = isl_px[ya_:yb_, xa_:xb_]
        fit_px = _dil(sub_, iterations=n_mrg) & valid[ya_:yb_, xa_:xb_] & ((lab[ya_:yb_, xa_:xb_] == 0) | sub_) & np.isfinite(img[ya_:yb_, xa_:xb_])
        Y, X = np.where(fit_px); Y = Y + ya_; X = X + xa_
        D = img[Y, X].astype(float); S = rms[Y, X].astype(float)
        oth = np.where(np.isin(group, np.unique(group[ic])) & (isl != il))[0]
        B = np.zeros(len(X))
        for j in oth:
            B += _gauss(_cat_row(j), X.astype(float), Y.astype(float))
        P0 = np.array([_cat_row(i) for i in ic])
        r0 = (D - B - sum(_gauss(p, X.astype(float), Y.astype(float)) for p in P0)) / S
        z0 = (np.sum(r0**2) - len(X)) / np.sqrt(2. * len(X) * omega_c)
        if not z0 > z_thr:
            continue
        t_fit = _time.time()
        # intrinsic size of a component: intrinsic FWHM along each axis at most the extent of the island (without
        # this limit, very broad faint components fitted large-scale residuals around the brightest source,
        # LOTSS280: 60-90 beams)
        s_max = ((max(np.ptp(Xi), np.ptp(Yi)) + 1.) / 2.3548)**2
        P0[:, 3:5] = np.clip(P0[:, 3:5], 0., s_max)
        P, inf = src_multigauss_fit(D, S, X.astype(float), Y.astype(float), B, P0.copy(), Cb, omega_c, z_thr=z_thr, k_add_max=k_add_max, s_max=s_max,
                                    neg_ok=isl_px[Y, X])
        inf['t'] = _time.time() - t_fit
        n_bad += 1
        # without added components, the refitted catalog components are used if they are
        # significantly better than the catalog Gaussians: delta chi^2 / omega_c > p + z_thr sqrt(2p), p = 6 x number
        # of catalog components (the test of the added components, for all the refitted parameters)
        p_r = 6. * len(P0)
        inf['refit_signif'] = bool((inf['chi2_cat'] - inf['chi2_fin']) / max(omega_c, 1.) > p_r + z_thr * np.sqrt(2. * p_r))
        inf['use'] = 'added' if inf['n_add'] >= 1 else ('refit' if (inf['refit_signif']) else 'catalog')
        if len(P) > 0 and (not float(np.sum(P[:, 0])) > 0):
            # a model with total flux <= 0 is not a source (user's rule): catalog Gaussians
            n_negtot += 1
            inf['use'] = 'catalog'
        if len(P) == 0 or inf['use'] == 'catalog':
            # no significant component beyond the catalog ones (and refit not significantly
            # better): the catalog Gaussians are kept (their flux and size come from the pixels - aperture flux,
            # flux/peak - and do not depend on the beam model; a refitted beam-convolved Gaussian cannot be narrower
            # than the header beam: toy images, whose sources are narrower than it, lost 2.6% of the peak and gained
            # 2.5% of flux -> whole image 0.006 -> 0.05 dex)
            continue
        ip = int(np.argmax(src_map[Yi, Xi])); xc, yc = float(Xi[ip]), float(Yi[ip])
        # rotation: any angle ('RANDOM') or 0/180 deg ('POINT': the only rotation that leaves every interferometric
        # beam unchanged - real visibilities - and maps each Gaussian component onto itself, so that the part of
        # the fitted shapes that compensates a difference between the real beam and the header one stays aligned)
        phi = ((0.))
        cph, sph = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
        replaced[ic] = True
        g_ = group[ic[np.argmax(fluxes[ic])]]
        for (F, x0, y0, va, vb, th_r) in P:
            a, b, th, sf, q = mg_comp_shape(va, vb, th_r, Cb)
            dx, dy = x0 - xc, y0 - yc
            new['fluxes'].append(F); new['size_factors'].append(max(sf, 1.)); new['axis_ratios'].append(q)
            new['theta'].append((th + phi) % 180.)
            new['xs'].append(xc + cph * dx - sph * dy); new['ys'].append(yc + sph * dx + cph * dy)
            new['group'].append(g_)
        info.append(dict(x=xc, y=yc, n_pix=len(Xi), n_fit=len(X), n_cat=len(ic), n_mod=len(P), flux_cat=float(np.sum(fluxes[ic])),
                         flux_mod=float(np.sum(P[:, 0])), flux_pix=float(np.sum(src_map[Yi, Xi])), phi=phi, **inf))
    keep = ~replaced
    out = dict(fluxes=np.concatenate([fluxes[keep], new['fluxes']]),
               size_factors=np.concatenate([size_factors[keep], new['size_factors']]),
               axis_ratios=np.concatenate([axis_ratios[keep], new['axis_ratios']]),
               theta=np.concatenate([theta[keep], new['theta']]),
               xs=np.concatenate([xs[keep], new['xs']]), ys=np.concatenate([ys[keep], new['ys']]),
               group=np.concatenate([group[keep], np.asarray(new['group'], dtype=group.dtype)]))
    n_new = len(new['fluxes'])
    out['pa_fix'] = np.concatenate([np.full(int(np.sum(keep)), np.nan), np.asarray(new['theta'], float)])
    out['model'] = np.concatenate([np.zeros(int(np.sum(keep)), dtype=bool), np.ones(n_new, dtype=bool)])
    out['info'] = info; out['omega_c'] = omega_c; out['n_test'] = n_test; out['n_bad'] = n_bad; out['n_replaced'] = int(np.sum(replaced))
    out['n_refit'] = int(sum(1 for f_ in info if f_.get('use') == 'refit'))   # replaced with the refitted model only
    out['keep'] = keep
    out['n_negtot'] = n_negtot   # models rejected because their total flux was <= 0
    return out


def src_deconv_shapes(flux, flux_err, peak, peak_err, size_factor, A, B, theta_deg, fwhm_a, fwhm_b, beam_pa, n_sig=3.):
    """Intrinsic (real-sky) shapes of catalog sources, deconvolved with the real
    beam (FWHM fwhm_a x fwhm_b, position angle beam_pa, as in beam_covariance(): the beam used to inject them).
    - point source: size_factor <= 1 or size_factor - 1 <= n_sig x its error (error of sqrt(F / (beam area x peak))
      from flux_err and peak_err) -> size_factor 1 (the beam itself, with its own orientation);
    - extended: observed covariance from the second moments (A, B: sigmas along the axes, theta_deg: orientation of
      A, counterclockwise from +x) normalized and scaled to the area measured from integrated/peak flux (sigma^2 area
      = size_factor^2 x the beam one; the moments include the wings of the sources at low thresholds), minus the beam
      covariance = intrinsic covariance (a negative eigenvalue - observed narrower than the beam along an axis - is
      set to 0 and the other one is solved again for the area; if both are negative: beam-shaped intrinsic). Missing
      or invalid moments: beam-shaped observed shape.
    Returns dict(size_factors, axis_ratios (intrinsic minor/major), pa (orientation of the intrinsic major axis,
    degrees counterclockwise from +x, as src_intrinsic_sigmas(): the original orientation), point (bool))."""
    flux = np.asarray(flux, float); peak = np.asarray(peak, float); sf = np.asarray(size_factor, float).copy()
    Cb = beam_covariance(fwhm_a, fwhm_b, beam_pa)
    det_b = np.linalg.det(Cb); Ib = np.linalg.inv(Cb)
    with np.errstate(divide='ignore', invalid='ignore'):
        esf = 0.5 * sf * np.sqrt((np.asarray(flux_err, float) / flux)**2 + (np.asarray(peak_err, float) / peak)**2)
    esf = np.where(np.isfinite(esf), esf, np.inf)
    point = (sf <= 1.) | (sf - 1. <= n_sig * esf)
    q = np.ones(len(sf)); pa = np.zeros(len(sf))
    for i in np.where(~point)[0]:
        a_, b_, t_ = float(A[i]), float(B[i]), np.deg2rad(float(theta_deg[i]))
        if np.isfinite(a_) and np.isfinite(b_) and np.isfinite(t_) and a_ > 0 and b_ > 0:
            v = np.array([np.cos(t_), np.sin(t_)]); w = np.array([-np.sin(t_), np.cos(t_)])
            Co = a_**2 * np.outer(v, v) + b_**2 * np.outer(w, w)
        else:
            Co = Cb.copy()
        Ct = Co / np.sqrt(np.linalg.det(Co)) * np.sqrt(det_b) * sf[i]**2
        lam, U = np.linalg.eigh(Ct - Cb)
        if lam[0] >= 0.:
            l0, l1, u = lam[0], lam[1], U[:, 1]
        elif lam[1] > 0.:
            u = U[:, 1]
            l0, l1 = 0., (sf[i]**4 - 1.) / max(float(u @ Ib @ u), 1e-30)
        else:
            lb, Ub = np.linalg.eigh(Cb)
            u = Ub[:, 1]; l0, l1 = (sf[i]**2 - 1.) * lb[0], (sf[i]**2 - 1.) * lb[1]
        q[i] = np.sqrt(max(l0, 0.) / l1) if l1 > 0 else 1.
        pa[i] = np.degrees(np.arctan2(u[1], u[0])) % 180.
    sf = np.where(point, 1., sf)
    return dict(size_factors=sf, axis_ratios=np.clip(q, 1e-3, 1.), pa=pa, point=point)


def src_intrinsic_sigmas(size_factor, axis_ratio, pa_deg, fwhm_a, fwhm_b, beam_pa_deg, min_sigma=0.3):
    """
    Intrinsic Gaussian sigmas (x_stddev, y_stddev of
    Gaussian2DKernel, rotated by pa_deg counterclockwise from +x) of an injected source such that,
    convolved with the beam (FWHM fwhm_a along the major axis at beam_pa_deg from +y towards -x,
    fwhm_b along the minor one, as in get_gaussian_PSF()), its area 2*pi*sqrt(det(covariance)) is
    size_factor^2 x beam area (i.e. integrated/peak flux of the original source) with intrinsic
    axis ratio axis_ratio. Covariances add under convolution: det(Cb + t*M) = det(Cb) + t*c1 +
    t^2*q^2 (2x2 matrices), M = unit-major intrinsic covariance -> t = major sigma^2 (stable root).
    The minor sigma is not allowed below min_sigma (then the major one is solved again, linear).
    Returns (sigma_x, sigma_y); (0, 0) if size_factor <= 1 (point source: beam only).
    """
    if not size_factor > 1.:
        return 0., 0.
    q = float(np.clip(axis_ratio, 1e-3, 1.))
    sa, sb = fwhm_a / 2.3548, fwhm_b / 2.3548
    pb = np.deg2rad(beam_pa_deg)
    ua = np.array([-np.sin(pb), np.cos(pb)]); ub = np.array([-np.cos(pb), -np.sin(pb)])
    Cb = sa**2 * np.outer(ua, ua) + sb**2 * np.outer(ub, ub)
    th = np.deg2rad(pa_deg)
    v = np.array([np.cos(th), np.sin(th)]); w = np.array([-np.sin(th), np.cos(th)])
    M = np.outer(v, v) + q**2 * np.outer(w, w)
    def _adj(A):
        return np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]])
    det_b = np.linalg.det(Cb)
    target = det_b * size_factor**4
    c1 = np.trace(_adj(Cb) @ M)
    c0 = target - det_b
    t = 2. * c0 / (c1 + np.sqrt(c1**2 + 4. * q**2 * c0))
    sx, sy = np.sqrt(max(t, 0.)), q * np.sqrt(max(t, 0.))
    if sy < min_sigma:
        sy = min_sigma
        B2 = Cb + sy**2 * np.outer(w, w)
        t = (target - np.linalg.det(B2)) / max(v @ _adj(B2) @ v, 1e-30)
        sx = np.sqrt(max(t, min_sigma**2))
    return max(sx, min_sigma), sy


def header_image_params(header, cdelt1_key='CDELT1', cdelt2_key='CDELT2', bmaj_key='BMAJ', bmin_key='BMIN', bpa_key='BPA'):
    """
    Pixel scale [deg/pixel] and beam (BMAJ, BMIN [deg], BPA [deg])
    read from the header. Order of the attempts (the source of each value is printed):
      (1) the keywords given in the configuration file (also in the HISTORY records, see
          get_keyword_value());
      pixel scale, if (1) fails:
      (2) the celestial WCS (CDELT, CD or PC matrix: astropy proj_plane_pixel_scales()); used
          also when the keywords are CDELT1/CDELT2 and the header has a PC or CD matrix (the
          scale is then CDELT x matrix: e.g. CDELT = 1 in the cutout headers written by astropy);
      (3) common keywords in arcsec/pixel: PIXSCALE, SECPIX, PIXSCAL1/PIXSCAL2;
      beam, if (1) fails:
      (2) BMAJ/BMIN/BPA, CLEANBMJ/CLEANBMN/CLEANBPA (AIPS) [deg];
      (3) the last 'BMAJ= ... BMIN= ... BPA= ...' HISTORY record (AIPS CLEAN) [deg].
    Keywords with ambiguous units (SEEING, FWHM, RESOLUTN...) are NOT used. BPA missing -> 0.
    Returns (CDELT1, CDELT2, BMAJ, BMIN, BPA), None for what is not found.
    """
    def _num(v):
        try:
            v = float(v)
            return v if np.isfinite(v) and v != 0. else None
        except (TypeError, ValueError):
            return None
    src = {}
    c1, c2 = _num(get_keyword_value(header, cdelt1_key)), _num(get_keyword_value(header, cdelt2_key))
    # CDELT1/2 together with a PC or CD matrix: the pixel scale is CDELT x matrix (e.g. the
    # headers written by astropy for the cutouts: CDELT = 1, scale in the PC matrix) -> WCS
    matrix_ = any(re.match(r'^(PC|CD)\d_\d$', str(k_)) for k_ in header.keys())
    if c1 and c2 and not (matrix_ and (str(cdelt1_key).upper(), str(cdelt2_key).upper()) == ('CDELT1', 'CDELT2')):
        src['pixel scale'] = 'keywords %s/%s' % (cdelt1_key, cdelt2_key)
    else:
        c1 = c2 = None
        try:
            from astropy.wcs.utils import proj_plane_pixel_scales
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                w_ = WCS(header)
            if w_.has_celestial:
                ps_ = proj_plane_pixel_scales(w_.celestial)
                if _num(ps_[0]) and _num(ps_[1]):
                    c1, c2 = float(ps_[0]), float(ps_[1])
                    src['pixel scale'] = 'celestial WCS of the header'
        except Exception:
            pass
        if not (c1 and c2):
            for k1_, k2_ in (('PIXSCALE', 'PIXSCALE'), ('SECPIX', 'SECPIX'), ('PIXSCAL1', 'PIXSCAL2')):
                a_, b_ = _num(header.get(k1_)), _num(header.get(k2_))
                if a_ and b_:
                    c1, c2 = a_ / 3600., b_ / 3600.
                    src['pixel scale'] = 'keywords %s/%s [arcsec/pixel]' % (k1_, k2_)
                    break
    bmaj, bmin, bpa = _num(get_keyword_value(header, bmaj_key)), _num(get_keyword_value(header, bmin_key)), header.get(bpa_key)
    if bmaj and bmin:
        src['beam'] = 'keywords %s/%s/%s' % (bmaj_key, bmin_key, bpa_key)
    else:
        bmaj = bmin = None
        for kk_ in (('BMAJ', 'BMIN', 'BPA'), ('CLEANBMJ', 'CLEANBMN', 'CLEANBPA')):
            a_, b_ = _num(header.get(kk_[0])), _num(header.get(kk_[1]))
            if a_ and b_:
                bmaj, bmin, bpa = a_, b_, header.get(kk_[2])
                src['beam'] = 'keywords %s/%s/%s' % kk_
                break
        if not (bmaj and bmin) and 'HISTORY' in header:
            for card_ in reversed(list(header['HISTORY'])):
                m_ = re.search(r'BMAJ\s*=\s*([-+0-9.EeDd]+)\s+BMIN\s*=\s*([-+0-9.EeDd]+)(?:\s+BPA\s*=\s*([-+0-9.EeDd]+))?', str(card_))
                if m_:
                    a_, b_ = _num(m_.group(1).replace('D', 'E')), _num(m_.group(2).replace('D', 'E'))
                    if a_ and b_:
                        bmaj, bmin = a_, b_
                        bpa = m_.group(3).replace('D', 'E') if m_.group(3) else None
                        src['beam'] = 'HISTORY record (AIPS CLEAN BMAJ/BMIN/BPA)'
                        break
    try:
        bpa = float(bpa)
    except (TypeError, ValueError):
        bpa = 0. if (bmaj and bmin) else None
    for k_, v_ in src.items():
        print(' [header] %s from the %s' % (k_, v_))
    return c1, c2, bmaj, bmin, bpa


def _beam_gauss(p, yy, xx):
    """Elliptical Gaussian for measure_beam_from_image(): p = (amplitude, x0, y0, sigma_major,
    sigma_minor, angle of the major axis from +y towards -x [rad], as the beam PA)."""
    a, x0, y0, sa, sb, th = p
    dx, dy = xx - x0, yy - y0
    u = -dx * np.sin(th) + dy * np.cos(th)
    v = -dx * np.cos(th) - dy * np.sin(th)
    return a * np.exp(-0.5 * ((u / sa) ** 2 + (v / sb) ** 2))


def _beam_fit_peak(st, frac=0.25):
    """Fit of _beam_gauss() to the pixels of the stamp st (peak at its centre) above frac x peak,
    connected to the peak. Returns (FWHM_major, FWHM_minor, PA [deg, 0-180], relative rms of the
    residuals) or None (region touching the stamp border, too few pixels, failed fit)."""
    from scipy.optimize import least_squares
    ny, nx = st.shape
    cy, cx = ny // 2, nx // 2
    pk = st[cy, cx]
    if not pk > 0:
        return None
    st = st / pk
    lab, _ = ndi_label(st > frac)
    m = lab == lab[cy, cx]
    if m.sum() < 6 or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None
    yy, xx = np.nonzero(m)
    s0 = np.sqrt(m.sum() / (2. * np.pi * np.log(1. / frac)))
    try:
        r = least_squares(lambda p: _beam_gauss(p, yy, xx) - st[yy, xx], [1., cx, cy, 1.1 * s0, s0 / 1.1, 0.3],
                          bounds=([0., cx - 2., cy - 2., 0.2, 0.2, -10.], [10., cx + 2., cy + 2., ny, ny, 10.]))
    except Exception:
        return None
    a, x0, y0, sa, sb, th = r.x
    if sb > sa:
        sa, sb, th = sb, sa, th + np.pi / 2.
    return 2.3548 * sa, 2.3548 * sb, np.degrees(th) % 180., float(np.sqrt(np.mean(r.fun ** 2)))


def measure_beam_from_image(img, snr_min=30., snr_low=(15., 10.), n_good=3, n_max=80, max_res=0.03, iso=0.3, w_sat=50., verbose=True):
    """
    Beam (restoring beam / PSF) measured from the image itself,
    in PIXELS: FWHM along the major and minor axes and position angle (deg, from +y towards -x,
    the convention of the header BPA and of get_gaussian_PSF()).
    (1) sources: 2D elliptical Gaussian fits of the brightest local maxima (> snr_low[-1] x the
        noise sigma, at most n_max, > 10 pix from invalid pixels), on the pixels above 1/4 of the
        peak connected to it; discarded: fits with residuals > max_res (relative to the peak:
        blended, structured or non-Gaussian cores) and NON-ISOLATED peaks (maximum in the ring
        1.5-3 FWHM around the peak > iso x peak: extended emission, artefacts around bright
        sources, which can be narrower than the restoring beam). Used: the fits above snr_min
        if at least n_good, otherwise above snr_low[0], ... (fainter compact sources, when the
        bright ones are few and possibly resolved). Unresolved sources give the beam, resolved
        ones are larger: lower envelope of the areas (weights min(S/N, w_sat): above w_sat all the
        fits weigh the same, so that one bright, slightly resolved source does not dominate):
        weighted median area of the fits below the weighted median; group within x0.77-1.3 of
        it; beam = element-wise weighted medians (xx, yy, xy) of the
        covariance matrices of the fits of the group (beam_covariance()), FWHMs and PA from their
        eigenvectors. (Weighted medians of the major and of the minor FWHMs, with the PA from the
        weighted mean of the doubled angles, would be biased towards an ELONGATED beam
        when the PSF is round (the major axis of each fit is the larger of two noisy axes, at a
        random orientation: NVSS286 3.20 x 3.07 pixels, PA 93 deg, from fits with axis ratios
        0.94-0.99 at random PAs: anisotropic simulated sources.) With the covariances,
        random orientations average out, a common elongation stays.
    (2) fallback, no usable source: Gaussian fit of the central lobe (> 1/2) of the
        autocorrelation of the noise (sources > 4 sigma masked): APPROXIMATE (tests: +1-20%,
        up to +60% on regridded survey cutouts), a warning is printed.
    Returns dict(fwhm_a, fwhm_b, pa, method, n_used, n_fit) or None.
    """
    from scipy.ndimage import maximum_filter
    img = np.asarray(img, dtype=float)
    v = np.isfinite(img) & (img != 0.)
    if np.sum(v) < 100:
        return None
    d = np.where(v, img, 0.)
    sig = 1.4826 * np.median(np.abs(d[v] - np.median(d[v])))
    if not sig > 0:
        return None
    bad = binary_dilation(~v, iterations=10)
    mx = maximum_filter(d, size=7)
    pk = np.argwhere((d == mx) & (d > min((snr_min,) + tuple(snr_low)) * sig) & ~bad)
    pk = pk[np.argsort(-d[pk[:, 0], pk[:, 1]])][:n_max]
    F = []
    n_noniso = 0
    for y, x in pk:
        hw, r = 15, None
        for _ in range(3):
            y1, y2, x1, x2 = y - hw, y + hw + 1, x - hw, x + hw + 1
            if y1 < 0 or x1 < 0 or y2 > d.shape[0] or x2 > d.shape[1]:
                break
            r = _beam_fit_peak(d[y1:y2, x1:x2])
            if r is not None:
                break
            hw *= 2
        if r is None or r[3] > max_res:
            continue
        # isolation: ring 1.5-3 FWHM (major) around the peak
        ro, ri = 3. * r[0], 1.5 * r[0]
        y1, y2, x1, x2 = max(int(y - ro), 0), min(int(y + ro) + 1, d.shape[0]), max(int(x - ro), 0), min(int(x + ro) + 1, d.shape[1])
        yy_, xx_ = np.mgrid[y1:y2, x1:x2]
        rr_ = np.hypot(yy_ - y, xx_ - x)
        ring_ = (rr_ >= ri) & (rr_ <= ro) & v[y1:y2, x1:x2]
        if np.any(ring_) and np.max(d[y1:y2, x1:x2][ring_]) > iso * d[y, x]:
            n_noniso += 1
            continue
        F.append(list(r) + [d[y, x] / sig])
    if F:
        F = np.array(F)
        for s_ in (snr_min,) + tuple(snr_low):
            if np.sum(F[:, 4] >= s_) >= n_good:
                break
        F = F[F[:, 4] >= s_]
    if len(F):
        def _wmed(x, w):
            o = np.argsort(x)
            c = np.cumsum(w[o])
            return x[o][np.searchsorted(c, 0.5 * c[-1])]
        area, w = F[:, 0] * F[:, 1], np.minimum(F[:, 4], w_sat)
        low = area <= _wmed(area, w)
        ref = _wmed(area[low], w[low])
        g = (area >= 0.77 * ref) & (area <= 1.3 * ref)
        fa, fb = _wmed(F[g, 0], w[g]), _wmed(F[g, 1], w[g])
        we = w[g] * (F[g, 0] - F[g, 1]) / F[g, 0]
        ang = np.radians(2. * F[g, 2])
        pa = (0.5 * np.degrees(np.arctan2(np.sum(we * np.sin(ang)), np.sum(we * np.cos(ang))))) % 180. if np.sum(we) > 0 else 0.
        # element-wise weighted medians of the covariance matrices of the fits
        E_ = np.array([[c_[0, 0], c_[1, 1], c_[0, 1]] for c_ in (beam_covariance(r_[0], r_[1], r_[2]) for r_ in F[g])])
        cxx_, cyy_, cxy_ = (_wmed(E_[:, j_], w[g]) for j_ in range(3))
        if cxx_ > 0 and cyy_ > 0 and cxx_ * cyy_ - cxy_**2 > 0:
            fa, fb, pa = beam_from_covariance(np.array([[cxx_, cxy_], [cxy_, cyy_]]))
        out = dict(fwhm_a=float(fa), fwhm_b=float(fb), pa=float(pa), method='sources', n_used=int(np.sum(g)), n_fit=len(F),
                   group=np.column_stack([F[g, 0], F[g, 1], F[g, 2], F[g, 4]]), snr_min=float(s_))   # fits used: FWHM a, b, PA, S/N
        if verbose:
            print(' [beam] measured from the image: %.3g x %.3g pix, PA %.1f deg (Gaussian fits: %d sources in the most compact group, of %d isolated compact sources with S/N > %g; %d non-isolated peaks discarded)'
                  % (fa, fb, pa, out['n_used'], out['n_fit'], s_, n_noniso))
            if out['n_fit'] == 1:
                print(' [beam] WARNING: beam measured on ONE source only: if it is resolved (extended), the beam is overestimated (check it, or use IMG_PARAMS Header/User)')
        return out
    # fallback: autocorrelation of the noise
    m = v & ~binary_dilation(np.abs(d) > 4. * sig, iterations=6)
    if np.sum(m) < 100:
        return None
    dn = np.where(m, d - np.median(d[m]), 0.)
    acf = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(dn)) ** 2, s=d.shape))
    nrm = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(m.astype(float))) ** 2, s=d.shape))
    acf = acf / np.maximum(nrm, 1.)
    cy, cx = d.shape[0] // 2, d.shape[1] // 2
    r = None
    for hw in (20, 40, 80):
        if cy - hw < 0 or cx - hw < 0 or cy + hw + 1 > d.shape[0] or cx + hw + 1 > d.shape[1]:
            break
        r = _beam_fit_peak(acf[cy - hw:cy + hw + 1, cx - hw:cx + hw + 1], frac=0.5)
        if r is not None:
            break
    if r is None:
        return None
    out = dict(fwhm_a=float(r[0]), fwhm_b=float(r[1]), pa=float(r[2]), method='noise autocorrelation', n_used=0, n_fit=0)
    if verbose:
        print(' [beam] WARNING: no isolated compact source usable to measure the beam (S/N > %g, Gaussian core): beam from the autocorrelation of the noise, %.3g x %.3g pix, PA %.1f deg (APPROXIMATE: usually 1-20%% larger than the restoring beam)'
              % (min((snr_min,) + tuple(snr_low)), r[0], r[1], r[2]))
    return out


def src_psf_choice(meas, fwhm_a, fwhm_b, beam_pa, mode='AUTO', n_sig=3., n_min=3, w_sat=50.):
    """
    PSF used for the SOURCES (size factors, deconvolution, multi-Gaussian models, injection):
    the beam of IMG_PARAMS (fwhm_a x fwhm_b pixels, position angle beam_pa) or the PSF measured on the image
    (meas = measure_beam_from_image(): Gaussian fits of the isolated compact sources). The effective PSF of an
    image can differ from the header beam (smearing, regridding, wrong keywords): the sources then do not have the
    shape of the header beam, and modelling/injecting them with it gives wrong shapes (unresolved sources narrower
    than the beam along some direction cannot be described).
    - mode 'BEAM': the beam; 'IMAGE': the measured PSF whenever measured from sources (also from 1-2 sources);
    - mode 'AUTO': the measured PSF if the compact sources are significantly NARROWER than the beam along some
      direction: smallest eigenvalue of (covariance of the measured PSF - covariance of the beam) (beam_covariance())
      below -n_sig x its standard error (n_sig = 3, conventional). Such sources cannot be described as the beam
      convolved with any real shape (TOY_DD/TOY_DI: beam position angle 13 deg off: sources narrower than the beam
      across their major axis). Sources only WIDER than the beam (NVSS286: 3.17 x 3.12 against 3.00 x 3.00 pixels)
      can be described with the beam (intrinsic size from the deconvolution), so the beam is kept: in the test,
      the measured PSF (a mean over sources that differ more than their errors, i.e. partly resolved sources or
      a PSF that varies over the field) was wider than the dominant source 3C286, which could then no longer be
      modelled (whole-image power spectrum 0.048 -> 0.066 dex); the same for MKATREP (0.015 -> 0.023) and no gain
      on SUMSS. Standard error: standard errors of the mean of the covariance elements over the sources of the
      measurement (their scatter, weights min(S/N, w_sat) as in measure_beam_from_image(); approximate: the
      measured PSF is a weighted median), propagated to the eigenvalue (elements treated as independent). At least
      n_min sources are needed to estimate the scatter (otherwise: the beam).
    Returns dict(fwhm_a, fwhm_b, pa, measured (bool), z (standard-error units of the differences of the covariance
    elements xx, yy, xy, or None), lmin, lmin_se (smallest eigenvalue of the difference and its standard error,
    pixels^2, or None), txt (reason)).
    """
    out = dict(fwhm_a=float(fwhm_a), fwhm_b=float(fwhm_b), pa=float(beam_pa) % 180., measured=False, z=None, lmin=None, lmin_se=None, txt='')
    if mode == 'BEAM':
        out['txt'] = 'SIM_SRCS_PSF=Beam'
        return out
    if meas is None or meas.get('method') != 'sources':
        out['txt'] = 'PSF not measurable from isolated compact sources'
        return out
    use = dict(fwhm_a=float(meas['fwhm_a']), fwhm_b=float(meas['fwhm_b']), pa=float(meas['pa']) % 180., measured=True)
    G = np.asarray(meas.get('group', np.zeros((0, 4))), float).reshape(-1, 4)
    n = len(G)
    if n >= 2:
        E = np.array([[c_[0, 0], c_[1, 1], c_[0, 1]] for c_ in (beam_covariance(r[0], r[1], r[2]) for r in G)])
        w = np.minimum(G[:, 3], w_sat); w = w / np.sum(w)
        m_ = np.sum(w[:, None] * E, axis=0)
        se = np.sqrt(np.sum(w[:, None]**2 * (E - m_)**2, axis=0) * n / (n - 1.))
        Cm = beam_covariance(use['fwhm_a'], use['fwhm_b'], use['pa']); Cb = beam_covariance(fwhm_a, fwhm_b, beam_pa)
        d = np.array([Cm[0, 0] - Cb[0, 0], Cm[1, 1] - Cb[1, 1], Cm[0, 1] - Cb[0, 1]])
        out['z'] = d / np.maximum(se, 1e-6 * np.trace(Cb))

        def _lmin(e):
            return np.linalg.eigvalsh(np.array([[e[0], e[2]], [e[2], e[1]]]))[0]
        h_ = 1e-6 * np.trace(Cb)
        grad = np.array([(_lmin(d + h_ * u_) - _lmin(d - h_ * u_)) / (2. * h_) for u_ in np.eye(3)])
        out['lmin'] = float(_lmin(d)); out['lmin_se'] = float(max(np.sqrt(np.sum(grad**2 * se**2)), 1e-6 * np.trace(Cb)))
    if mode == 'IMAGE':
        out.update(use); out['txt'] = 'SIM_SRCS_PSF=Image'
        return out
    if n < n_min:
        out['txt'] = 'measured on %d source(s): too few to estimate its uncertainty (at least %d)' % (n, n_min)
        return out
    zl = out['lmin'] / out['lmin_se']
    if zl < -n_sig:
        out.update(use); out['txt'] = 'sources significantly narrower than the beam along some direction (z %.1f < -%g)' % (zl, n_sig)
    else:
        out['txt'] = ('sources not narrower than the beam (z %.1f >= -%g%s)'
                      % (zl, n_sig, '; wider: described with the beam through their intrinsic size' if zl > n_sig else ''))
    return out


def get_gaussian_PSF(xsize,ysize,FWHM_PIX_a,FWHM_PIX_b,P_ANGLE,pixel_correction=True):
    # This function generates an image of the PSF given:
    # - a 2D numpy array with x and y size as big as the output image
    # - the FWHM of the Gaussian PSF, along the major axis [pixels]
    # - the FWHM of the Gaussian PSF, along the minor axis [pixels]
    # - the position angle [deg]
    #-----------------------------------------------------------------
    # A) create a void image filled with one's
    PSF_img=np.ones((ysize,xsize))
    # B) centre of the Gaussian PSF (x,y)
    midpoint_x=round(xsize/2)
    midpoint_y=round(ysize/2)
    # C) Position angle in radiants
    PA_rad=P_ANGLE*math.pi/180.0
    #------------------------------------------
    #  CORRECTION FACTOR
    # When convolving the pixel-scale random noise with the image PSF,
    # it should be considered that the pixels do not have size=0.
    # Therefore the size of the PSF to convolve with must be a little bit 
    # smaller than the actual PSF. The correction factor depends on the ratio
    # between the PSF size and size of the pixel (along the major an minor axes).
    # The correction is negligible when FWHM[pixels]>>1
    # VARIABLE CORRECTION FACTOR
    corr_fact_a=1.0-1.0/ (abs(FWHM_PIX_a*math.sin(PA_rad)) + abs(FWHM_PIX_b*math.cos(PA_rad)))
    corr_fact_b=1.0-1.0/ (abs(FWHM_PIX_a*math.cos(PA_rad)) + abs(FWHM_PIX_b*math.sin(PA_rad)))
    # pixel_correction=False -> PSF with the true beam FWHM (e.g. to inject
    # simulated sources, which must have the same shape as real point sources)
    if pixel_correction==False:
        corr_fact_a=1.0
        corr_fact_b=1.0
    #------------------------------------------
    WW_x=0
    while WW_x < xsize:
        WW_y=0
        while WW_y < ysize:
            ww_ax=(WW_y-midpoint_y)*math.cos(PA_rad)-(WW_x-midpoint_x)*math.sin(PA_rad)
            ww_ay=-(WW_y-midpoint_y)*math.sin(PA_rad)-(WW_x-midpoint_x)*math.cos(PA_rad)
            # Gaussian PSF with shape obtained from the actual FWHM
            G_ax=math.exp(-0.5*(  ww_ax/(corr_fact_a*FWHM_PIX_a/2.355)  )**2)
            G_ay=math.exp(-0.5*(  ww_ay/(corr_fact_b*FWHM_PIX_b/2.355)  )**2)
            G_tot=G_ax*G_ay
            PSF_img[WW_y,WW_x]=PSF_img[WW_y,WW_x]*G_tot # x and y inverted in python

            WW_y=WW_y+1
        WW_x=WW_x+1

    return PSF_img


def get_filtered_img(input_array_orig,SMALL_SCALE_THR,LARGE_SCALE_THR, show_imgs=False, save_spec_to_file=False, filename='magnitude_spectrum.fits'):
    # Computes the Fast Fourier Transform (FFT) of an input image
    # (passed through an input array) and filters out the spatial 
    # frequencies above and below the thresholds specified by the
    # user using SMALL_SCALE_THR and LARGE_SCALE_THR, respectively
    # corresponding to the smallest and largest scales to be
    # filtered (i.e., selected), expressed in pixels.
    # Requires:
    #  from scipy.fft import fft2, ifft2, fftshift
    #-----------------------------------------------------------------

    ########################################################################################
    # IMPORTANT: the size of the input image must be even along x and y, otherwise
    #            weird features appear, such as 0-value bands and phase inversion
    #            between them (the output image results inverted between the stripes).
    #            The FFT operates on discrete data, which in this case is a 2D grid of pixels.
    #            The FFT assumes periodicity of the signal, meaning the pattern repeats at the
    #            image boundaries. With an even number of pixels (e.g., 1426x1755), the image
    #            can be conceptually "folded" in half along both axes (horizontal and vertical),
    #            and the resulting halves are mirrored versions of each other. This inherent
    #            symmetry plays a role in the frequency domain. When the FFT is applied, the
    #            zero-frequency component (representing the average intensity) is placed at the
    #            center of the resulting spectrum. The fftshift function shifts this center
    #            component to a corner, revealing the distribution of spatial frequencies.
    #            Because of the symmetry in even-sized images, certain high-frequency components
    #            might "cancel out" when mirrored across the center during the FFT process.
    #            This can manifest as a dip in the magnitude spectrum around the center,
    #            leading to an inverted band after filtering. With an odd number of pixels
    #            (e.g., suppose your image was 1427x1756), the image cannot be perfectly "folded"
    #            in half. This breaks the inherent symmetry, and the high-frequency components
    #            might not cancel out as significantly in the center of the spectrum.
    #------------------------------------------------------------------------------------------
    ADD_LINE=False
    ADD_COLUMN=False
    new_shape=np.array((input_array_orig.shape[0],input_array_orig.shape[1]))
    #------------------------------------------------------------------------------------------
    # Check if x axis size is even:
    if input_array_orig.shape[0] % 2 == 1:
      # Add a line made of zeros:
      ADD_COLUMN=True
      new_shape[0]=input_array_orig.shape[0]+1
    #------------------------------------------------------------------------------------------
    # Check if y axis size is even:
    if input_array_orig.shape[1] % 2 == 1:
      # Add a column of zeros:
      ADD_LINE=True
      new_shape[1]=input_array_orig.shape[1]+1
    #------------------------------------------------------------------------------------------
    # Create a void new array with odd size along x and y and fill it with the original arrray
    input_array=np.zeros((new_shape[0],new_shape[1]))
    # Copy original input array into the larger one
    input_array[0:input_array_orig.shape[0],0:input_array_orig.shape[1]]=input_array_orig[0:input_array_orig.shape[0],0:input_array_orig.shape[1]]
    # NOTE: Additional columns /lines will be removed at the end of process 
    ########################################################################################

    # Compute the 2D FFT of the input image
    f = fft2(input_array)

    # Shift the zero-frequency component back to the center of the spectrum
    fshift = fftshift(f)


    # Compute the magnitude spectrum of the shifted FFT
    with np.errstate(divide='ignore'):
        magnitude_spectrum = np.log10(np.abs(fshift))
    if show_imgs==True:      
        # Display the Fourier transform of the image
        plt.imshow(magnitude_spectrum, cmap='Greys')
        plt.title('Magnitude Spectrum')
        plt.gca().invert_yaxis()
        plt.show()

    ####################################################
    if save_spec_to_file==True:
        # Save image of the spectrum into a fits file
        hdu1E = fits.PrimaryHDU(data=magnitude_spectrum)
        hdu1E.writeto(filename, overwrite=True)
    ####################################################

    x_size = magnitude_spectrum.shape[0]
    y_size = magnitude_spectrum.shape[1]

    mean_size=(x_size+y_size) // 2

    min_size=min(x_size,y_size) // 2 # Added in v1.0.3
    max_size=max(x_size,y_size) // 2 # Added in v1.0.3


    # minimum scale below which we want to detect structures/variations:
    min_scale_struct=np.max( (SMALL_SCALE_THR*1., 1) )
    max_scale_struct=(LARGE_SCALE_THR*1.)

    ####################################################
    # Upper Magnitude threshold
    up_M_thresh = np.max(magnitude_spectrum)
    ####################################################
    # Lower Frequency threshold
    low_F_thresh=max_size*2 // max_scale_struct  # ((mean_size // 2) - FWHM_PIX*5.) // 2 # ~ 56
    # Upper Frequency threshold
    up_F_thresh=max_size*2 // min_scale_struct
    ####################################################

    # Get the shape of the magnitude spectrum
    M, N = magnitude_spectrum.shape
    # Compute the distance from the center of the magnitude spectrum to each pixel
    X, Y = np.meshgrid(np.arange(N) - N//2, np.arange(M) - M//2)
    distance = np.sqrt(X**2 + Y**2)


    #-------------------------------------------------------------
    # Set the lower and upper thresholds for mag and freq
    # THIS SOLUTION WORKS WITH POINT-LIKE SOURCES
    low_magnitude_threshold  = np.median(magnitude_spectrum) # low_M_thresh # 
    high_magnitude_threshold = up_M_thresh
    low_frequency_threshold  = low_F_thresh
    high_frequency_threshold = up_F_thresh

    #-------------------------------------------------------------

    # Create masks for frequencies and magnitudes that fall outside the thresholds
    # Frequencies and magnitudes that should NOT be considered
    frequency_mask = np.logical_or(distance < low_frequency_threshold, distance > high_frequency_threshold)
    magnitude_mask = np.logical_or(magnitude_spectrum < low_magnitude_threshold, magnitude_spectrum > high_magnitude_threshold)

    # Combine the frequency and magnitude masks
    mask = np.logical_or(frequency_mask, magnitude_mask)
    # Apply the mask to the shifted FFT
    fshift_masked = fshift.copy()
    fshift_masked[mask] = 0
    # Shift the masked FFT back to the original position
    f_masked = fftshift(fshift_masked)
    # Compute the inverse FFT of the masked FFT
    img_masked = np.real(ifft2(f_masked))

    if show_imgs==True:
        # Display the input image and the masked image side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10,5))
        ax1.imshow(input_array, cmap='gray')
        ax1.set_title('Input image')
        ax2.imshow(img_masked, cmap='gray')
        ax2.set_title('High Frequency Patterns')
        plt.show()

    #------------------------------------------------------------------------------------------
    # Remove additional LINES or COLUMNS if added at the beginning of the process
    #------------------------------------------------------------------------------------------
    img_masked=img_masked[0:input_array_orig.shape[0],0:input_array_orig.shape[1]]
    ########################################################################################
    return img_masked


def simulate_hf_patterns(hf, valid, k_min, fwhm, env_fwhm=3., smooth_modes=3., taper_pix=None, coh_thr=8., coh_min_frac=0.1, rng=None):
    """
    Simulated version of the high-frequency (HF) patterns
    (scales < HFN_SCALE x FWHM, get_hf_patterns()), in two parts:
    (A) COHERENT part (stripes, fringes, regular grids: sharp Fourier peaks above k_min with
        amplitude > coh_thr x the median at the same |k|, as in hf_coherent_component(); used if
        it carries >= coh_min_frac of the HF power): the phase of each peak (connected group of
        Fourier modes) is ROTATED by a random angle (the mirror peak at -k by the opposite angle:
        real image): every fringe system keeps its waveform, its amplitude modulation (in place,
        like the RMS map of the noise) and its distribution of values, with the fringes shifted
        by a random fraction of their period. (Random phases mode by mode gave beating patterns
        with another value distribution: the source-free image of J1229, dominated by a fringe
        grid, was then rescaled wrongly by the later matchings, P x1.3; a circular translation
        of the whole pattern created a seam inside the image.)
    (B) INCOHERENT rest:
      1) local amplitude envelope E = local rms (Gaussian of env_fwhm x fwhm, normalized on the
         valid pixels): where it is strong/weak - the role of the RMS map of the noise simulation;
      2) rest/E -> new realization with the same Fourier amplitudes (spectra with the apodization
         window of the PS report, taper_pix, default 2 FWHM: without it the image border spreads
         power over all the frequencies) and random phases;
      3) remodulation by E, HF band only (k >= k_min), one correction of the 2D power spectrum
         (ratio of the spectra smoothed over smooth_modes Fourier modes), rms of the original;
      4) rank-order remapping onto the values of the rest (its flux distribution), then HF band
         and spectral correction once more (the remapping adds a faint broadband floor, also
         outside the HF band where the original has ~no power).
    Tests (power-spectrum ratio as in the PS report): P_sim/P_orig ~1.00-1.09 at < 1 beam (the HF
    band), ~1 outside it (negligible power).
    Returns the simulated HF patterns (0 outside 'valid').
    """
    rng = np.random.default_rng() if rng is None else rng
    v = np.asarray(valid, dtype=bool) & np.isfinite(hf)
    if np.sum(v) < 16:
        return np.zeros(np.shape(hf))
    H = np.where(v, hf, 0.)
    if not np.std(H[v]) > 0:
        return np.zeros(np.shape(hf))
    ny, nx = H.shape
    KY, KX = np.meshgrid(np.fft.fftfreq(ny), np.fft.fftfreq(nx), indexing='ij')
    KR = np.hypot(KX, KY)
    hfb = KR >= k_min
    # (A) coherent part
    F = np.fft.fft2(H)
    A0 = np.abs(F)
    nb = 80
    ib = np.clip(np.digitize(KR, np.linspace(0., KR.max() + 1e-9, nb + 1)) - 1, 0, nb - 1)
    # median amplitude at each |k| over the modes INSIDE the HF band only (the HF patterns are
    # already filtered: the rings crossing the cut contain empty modes, the median would be ~0)
    ref = np.array([np.median(A0[(ib == b) & hfb]) if np.any((ib == b) & hfb) else np.inf for b in range(nb)])
    P = binary_dilation(hfb & (A0 > coh_thr * ref[ib]), iterations=1) & hfb
    p_hf = np.sum(A0[hfb] ** 2)
    C_sim = np.zeros(H.shape)
    I = H
    if np.any(P) and p_hf > 0 and np.sum(A0[P] ** 2) / p_hf >= coh_min_frac:
        C = np.where(v, np.real(np.fft.ifft2(F * P)), 0.)
        I = np.where(v, H - C, 0.)
        lab, n_lab = ndi_label(P)
        th = np.full(n_lab + 1, np.nan)
        selfm = np.zeros(n_lab + 1, dtype=bool)
        for L in range(1, n_lab + 1):
            if np.isfinite(th[L]):
                continue
            iy, ix = np.argwhere(lab == L)[0]
            Lm = lab[(-iy) % ny, (-ix) % nx]
            th[L] = 2. * np.pi * rng.random()
            if Lm > 0 and Lm != L:
                th[Lm] = -th[L]
            elif Lm == L:
                selfm[L] = True
        TH = np.where(lab > 0, th[lab], 0.)
        # groups containing their own mirror (fringes of period ~2 pix: the peak at k
        # and the one at -k are joined across the Nyquist frequency, J1427/J1041/J1229): +theta on
        # the modes of one half of the Fourier plane, -theta on the mirror ones (theta = 0 would copy
        # the original fringes unchanged, correlation 0.76-0.96 with the original);
        # the modes exactly at the Nyquist frequency in both axes can not be rotated
        sgn = np.where((KY != 0.) & (KY != -0.5), np.sign(KY), np.where((KX != 0.) & (KX != -0.5), np.sign(KX), 0.))
        sm_ = (lab > 0) & selfm[lab]
        TH = np.where(sm_, TH * sgn, TH)
        # exact antisymmetry TH(-k) = -TH(k) (real image): groups crossing the Nyquist frequency
        # (fringes of period ~2 pix, J1041) could get inconsistent angles for a mode and its
        # mirror, and the real part then lost up to 98% of the power of that peak
        TH = 0.5 * (TH - TH[np.ix_((-np.arange(ny)) % ny, (-np.arange(nx)) % nx)])
        C_sim = np.where(v, np.real(np.fft.ifft2(F * P * np.exp(1j * TH))), 0.)
    # (B) incoherent rest
    I_sim = np.zeros(H.shape)
    if np.std(I[v]) > 1e-6 * np.std(H[v]):
        vf = v.astype(float)
        sg = env_fwhm * fwhm
        E = np.sqrt(gaussian_filter(I ** 2, sg) / np.maximum(gaussian_filter(vf, sg), 1e-6))
        E = np.maximum(E, 0.05 * np.median(E[v]))
        N = np.where(v, I / E, 0.)
        w = _apodization_window(v, 2. * fwhm if taper_pix is None else taper_pix)
        wn = np.sqrt(np.mean(w[v] ** 2)) if np.any(w[v] > 0) else 1.
        A = np.abs(np.fft.rfft2(N * w)) / wn
        R = np.fft.irfft2(A * np.exp(2j * np.pi * rng.random(A.shape)), s=N.shape)
        X = np.where(v, R * E, 0.)
        kr = np.hypot(np.fft.rfftfreq(nx)[None, :], np.fft.fftfreq(ny)[:, None])
        Po = gaussian_filter(np.abs(np.fft.fft2(I * w)) ** 2, smooth_modes, mode='wrap')
        def _band_and_spectrum(Y):
            Y = np.where(v, np.fft.irfft2(np.fft.rfft2(Y) * (kr >= k_min), s=Y.shape), 0.)
            Ps = gaussian_filter(np.abs(np.fft.fft2(Y * w)) ** 2, smooth_modes, mode='wrap')
            T = np.clip(np.sqrt(Po / np.maximum(Ps, 1e-30 * np.max(Po))), 0., 10.)
            Y = np.where(v, np.real(np.fft.ifft2(np.fft.fft2(Y) * T)), 0.)
            return Y * (np.std(I[v]) / np.std(Y[v]) if np.std(Y[v]) > 0 else 1.)
        X = _band_and_spectrum(X)
        o = np.argsort(X[v])
        out = np.empty(o.size)
        out[o] = np.sort(I[v])
        X[v] = out
        I_sim = _band_and_spectrum(X)
    return np.where(v, C_sim + I_sim, 0.)


def get_hf_patterns(input_array, FWHM_PIX, show_imgs=False, save_spec_to_file=False,filename='magnitude_spectrum.fits'):

    # Returns the high frequency patterns from an image.
    # The spatial scale below which the patterns are selected 
    # is defined by FWHM_PIX, corresponding to the Full Width
    # Half Maximum (in pixels) of the image considered)
    # The output is returned as an image with same shape as 
    # the input image
    # Note this function requires "get_filtered_img()", defined above

    LARGE_SCALE_THR=FWHM_PIX
    SMALL_SCALE_THR=0

    hf_patterns=get_filtered_img(input_array,SMALL_SCALE_THR,LARGE_SCALE_THR, show_imgs=show_imgs, save_spec_to_file=save_spec_to_file, filename=filename)

    return hf_patterns


def resize_to_shape(acf, out_shape, max_factor=(1,1)):
    """
    Resize an ACF patch to match out_shape by padding or cropping.

    Parameters
    ----------
    acf : 2D ndarray
        Input autocorrelation patch.
    out_shape : (Ny, Nx)
        Desired output shape.
    max_factor : (fy, fx)
        Maximum allowed enlargement factor (relative to out_shape).
        If acf is larger than (fy*Ny, fx*Nx), it will be cropped.

    Returns
    -------
    resized : 2D ndarray
        Resized ACF patch, same dtype as input.
    """
    ny, nx = acf.shape
    Ny, Nx = out_shape
    fy, fx = max_factor

    # allowed maximum sizes
    max_ny, max_nx = int(fy*Ny), int(fx*Nx)

    # crop if bigger than allowed
    crop_y = min(ny, max_ny)
    crop_x = min(nx, max_nx)

    y0_in = (ny - crop_y)//2
    x0_in = (nx - crop_x)//2
    acf_cropped = acf[y0_in:y0_in+crop_y, x0_in:x0_in+crop_x]

    # now pad/crop to exactly out_shape
    resized = np.zeros(out_shape, dtype=acf.dtype)

    sy = min(crop_y, Ny)
    sx = min(crop_x, Nx)

    y0_in = (crop_y - sy)//2
    x0_in = (crop_x - sx)//2
    y0_out = (Ny - sy)//2
    x0_out = (Nx - sx)//2

    resized[y0_out:y0_out+sy, x0_out:x0_out+sx] = \
        acf_cropped[y0_in:y0_in+sy, x0_in:x0_in+sx]

    return resized


def random_stamp_from_acf(acf_patch, out_shape, rng=None, eps=1e-16):
    """
    Generate a random image with the same local autocorrelation as `acf_patch`.
    The core idea is to manipulate the power spectral density (PSD) of the desired output image.
    The PSD describes the distribution of power of a signal over its frequency components.
    By controlling the PSD, we can indirectly control the autocorrelation of the resulting image.
    The autocorrelation function (ACF) and the power spectral density (PSD) are mathematically linked through the Fourier Transform.
    The acf_resized patch is shifted to be centered (ifftshift) and then the 2D Fast Fourier Transform (fft2) is applied.
    This transforms the ACF from the spatial domain to the frequency domain, giving us the PSD.
    Any negative values in the PSD (which can arise from numerical inaccuracies) are clipped to zero, as power cannot be negative.
    A random image of the desired out_shape is generated using white noise. White noise has equal power across all frequencies,
    meaning it's completely random and lacks any specific pattern.
    
    Parameters
    ----------
    acf_patch : 2D ndarray
        The local autocorrelation patch (real, centered).
    out_shape : tuple or None
        Output image shape. If None, use acf_patch.shape.
    rng : np.random.Generator or None
        Random number generator. Default: np.random.default_rng().
    eps : float
        Small stabilizer to avoid sqrt of zero/negatives.

    Returns
    -------
    out : 2D ndarray, float64
        Random realization with target autocorrelation.
    """
    if rng is None:
        rng = np.random.default_rng()

    # --- Step 1: resize ACF to desired shape
    acf_resized = resize_to_shape(acf_patch, out_shape, max_factor=(1,1))

    # --- Step 2: get PSD from ACF
    acf_centered = ifftshift(acf_resized)
    PSD = np.real(fft2(acf_centered))
    PSD[PSD < 0] = 0.0

    # --- Step 3: sqrt(PSD) filter
    amp = np.sqrt(PSD + eps)

    # --- Step 4: white noise
    white = rng.normal(size=out_shape)

    # --- Step 5: filter in Fourier domain
    W = fft2(white)
    Y = W * amp
    out = np.real(ifft2(Y))

    # --- Step 6: normalize
    out -= out.mean()
    out /= (out.std() + 1e-12)
    return out


def deterministic_stamp_from_acf(acf_patch, out_shape, eps=1e-16):
    """
    Generate a 2D deterministic image with the same local autocorrelation as `acf_patch`.
    Generate a random image with the same local autocorrelation as `acf_patch`.
    The core idea is to manipulate the power spectral density (PSD) of the desired output image.
    The PSD describes the distribution of power of a signal over its frequency components.
    By controlling the PSD, we can indirectly control the autocorrelation of the resulting image.
    The autocorrelation function (ACF) and the power spectral density (PSD) are mathematically linked through the Fourier Transform.
    The acf_resized patch is shifted to be centered (ifftshift) and then the 2D Fast Fourier Transform (fft2) is applied.
    This transforms the ACF from the spatial domain to the frequency domain, giving us the PSD.
    Any negative values in the PSD (which can arise from numerical inaccuracies) are clipped to zero, as power cannot be negative.
    It uses a fixed (zero) phase in the frequency domain (instead of a white noise image) to produce a deterministic realization
    that preserves the spatial correlation.

    Parameters
    ----------
    acf_patch : 2D ndarray
        Input autocorrelation patch (real, centered). Determines the spatial correlation.
    out_shape : tuple, optional
        Desired output image shape. If None, defaults to `acf_patch.shape`.
    eps : float
        Small stabilizer to avoid sqrt of zero or negative PSD values.

    Returns
    -------
    out : 2D ndarray, float64
        Deterministic realization with the same autocorrelation as `acf_patch`.
        The output is zero-mean and unit-variance.
    
    Notes
    -----
    - The autocorrelation is preserved exactly, but since we do not use
      any random phase, the realization is deterministic.
    - This can be used when you want to preserve small-scale patterns
      from the autocorrelation without adding random scatter.
    """

    # Resize ACF to output shape
    acf_resized = resize_to_shape(acf_patch, out_shape, max_factor=(1,1))

    # Center
    acf_centered = ifftshift(acf_resized)

    # PSD
    PSD = np.real(fft2(acf_centered))
    PSD[PSD < 0] = 0.0

    # sqrt(PSD) filter
    amp = np.sqrt(PSD + eps)

    # Use zero-phase (or constant-phase) instead of random
    phase = np.zeros_like(amp, dtype=np.complex128)
    Y = amp * np.exp(1j*phase)

    out = np.real(ifft2(Y))

    # Normalize
    out -= out.mean()
    out /= (out.std() + 1e-12)

    return out


def random_field_from_masked_psd(image, valid, taper_pix=2.0, smooth_modes=1.0, rng=None):
    """
    Random-phase realization (same shape as 'image') of the power spectrum of
    the pixels of 'image' flagged as valid. The edges of the valid area (holes,
    masked pixels, array borders) are apodized with a cosine taper of width
    taper_pix, so that the sharp edges of the holes do not add spurious power at
    small scales. The periodogram is smoothed over 'smooth_modes' Fourier modes.
    The output has zero median and arbitrary normalization (to be rescaled).
    """
    if rng is None:
        rng = np.random.default_rng()
    w = _apodization_window(valid, taper_pix)
    sw = np.sum(w)
    if sw <= 0:
        return None
    m = np.sum(np.where(valid, image, 0.) * w) / sw
    d = np.where(valid, image - m, 0.) * w
    P = np.abs(np.fft.fft2(d)) ** 2 / np.sum(w ** 2)
    if smooth_modes > 0:
        P = gaussian_filter(P, smooth_modes, mode='wrap')
    out = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=image.shape)) * np.sqrt(P)))
    return out - np.median(out)


def hf_coherent_component(img, known, k_min, thr=8., n_iter=300, dil=1, min_frac=0.1, tol=1e-5, label=''):
    """
    Coherent part of the high-frequency patterns (scales
    smaller than 1/k_min pixels, the same band as the HF patterns, get_hf_patterns()) estimated on
    the pixels 'known' and continued into the other pixels (holes of the removed sources).
    Coherent = Fourier modes above k_min whose amplitude is > thr x the median amplitude at the
    same |k| (sharp peaks: stripes, fringes, periodic ripples; their neighbours included, dil
    pixels in k, to account for the broadening by the holes). The pattern is extrapolated into
    the unknown pixels by band-limited iterations (Gerchberg-Papoulis): the unknown pixels are
    replaced, n_iter times at most, by the image restricted to these modes.
    Returns the coherent component C (whole image; on the known pixels: their coherent part) or
    None if its share of the HF power (known pixels) is < min_frac (nothing coherent: L24, MKAT).
    Fake-hole tests (holes with the shape of the brightest source in source-free areas, truth
    known): HF patterns inside the holes correlated with the true ones at 0.99 (J1229) and
    0.80-0.85 (J1427), rms ratio 0.97-1.16 (random patches: correlation ~0).
    """
    known = np.asarray(known, dtype=bool)
    if np.sum(known) < 100 or not np.any(~known):
        return None
    x = np.where(known, img, 0.)
    x = np.where(known, x - np.mean(x[known]), 0.)
    ny, nx = x.shape
    kr = np.hypot(np.fft.fftfreq(nx)[None, :], np.fft.fftfreq(ny)[:, None])
    A = np.abs(np.fft.fft2(x))
    nb = 80
    ib = np.clip(np.digitize(kr, np.linspace(0., kr.max() + 1e-9, nb + 1)) - 1, 0, nb - 1)
    ref = np.array([np.median(A[ib == b]) if np.any(ib == b) else 0. for b in range(nb)])
    hf = kr >= k_min
    P = binary_dilation(hf & (A > thr * ref[ib]), iterations=max(int(dil), 1)) & hf
    p_hf = np.sum(A[hf] ** 2)
    frac = np.sum(A[P] ** 2) / p_hf if p_hf > 0 else 0.
    if not np.any(P) or frac < min_frac:
        print(' [patches] coherent HF patterns%s: %.0f%% of the HF power (< %.0f%%): not used, random patches only' % ((' (' + label + ')'), 100. * frac, 100. * min_frac))
        return None
    unk = ~known
    est = x.copy()
    prev = None
    it = 0
    for it in range(1, n_iter + 1):
        rec = np.real(np.fft.ifft2(np.fft.fft2(est) * P))
        new_u = rec[unk]
        if prev is not None and np.sqrt(np.mean((new_u - prev) ** 2)) < tol * (np.std(rec[known]) + 1e-30):
            break
        prev = new_u
        est[unk] = new_u
    C = np.real(np.fft.ifft2(np.fft.fft2(est) * P))
    print(' [patches] coherent HF patterns%s (Fourier peaks above %.3g cyc/pix, > %g x the median amplitude): %.1f%% of the modes, %.0f%% of the HF power, rms %.3g; continued into the holes (%d iterations)'
          % ((' (' + label + ')'), k_min, thr, 100. * P.mean(), 100. * frac, np.std(C[known]), it))
    return C


def fill_image_holes(image, hole_mask, patch_scale=2, n_pix_contour=2, ob_val=-99, method=2, smooth_patch=False, smooth_scale=3,
                     patch_spectrum='ACF', blend_profile='LINEAR', taper_pix=2.0, rng=None, blend_max=None):


    # Fills the "holes" in an input image (numpy array) with patches copied 
    # from the neighbooring areas (method 1) or simulated by computing the ACF (method 2).
    #   method 1: The area with the highest likelihood is
    # selected. The likelihood is computed using the difference between the 
    # non-masked pixels in the pacth and the pixels in the original image.
    # Note: keyword ACF_TYPE does not influence the process using method 1
    #   method 2: the auto correlation function is computed from the neighboring pixels.
    # A random distribution of pixels is convolved with the Autocorrelation function (ACF)
    # to create the pacth. The ACF can be global or local
    #
    # ADVICE:
    # --> REPLACING backgound excesses in a background map:
    #     Use method 1 or method 2 with ACF_TYPE='GLOBAL'
    # --> REPLACING sources in the map (especially when dealing with crowded fields)
    #     Use method 2 with ACF_TYPE='LOCAL'
    #
    # smooth_patch=False Set to True if the patch needs to be smoothed a little bit
    #  in order to cut out small scale spurious noise introduced by the FFT computed
    #  over finite areas. Advice: use it only when using this function over the background
    #  (that is already smoothed). Not on the actual image, as it can originally have small scale
    #  patterns that would be erased.
    # smooth_scale=3 The smoothing scale applied in case smooth_patch=True
    # 
    # The function creates a transition effect between the original image and the 
    # computed patch, so that the borders of the patch (or the borders of the "holes")
    # are not visible at the end of the process.
    # The "holes" are identified by a boolean mask provided by the user (hole_mask)
    # pixels set to 1 in the hole_mask will be replaced with a patch.
    # The size of the patch is set using "patch_scale". By default, the size is 
    # set to twice the size of the "holes".
    # Using "n_pix_contour", a certain number of additional pixels can be considered
    # around each hole identified by the mask. This corresponds to increasing the area 
    # of the regions (holes) initially masked. This parameter must be larger that 0.
    # NOTE: the number of pixels cut out outher than the original hole border is
    # 2 x n_pix_contour. The borders of the patch will be smoothed out depending on
    # this parameter. A smoothing scale equal to n_pix_contour/2. will be used.
    #
    # Options used only with method=2:
    # patch_spectrum='ACF'        (default) the patch is a deterministic
    #                             (zero-phase) realization of the ACF of the stamp (the stamp
    #                             includes the zeros of the hole -> its sharp edges contaminate
    #                             the spectrum of the patch at small scales), then remapped with
    #                             normalize_distribution2() (non-linear).
    # patch_spectrum='GLOBAL_PSD' the power spectrum is estimated once on the whole image (all
    #                             holes masked, their edges apodized over taper_pix pixels); a single random
    #                             realization of the whole image is generated and each patch is
    #                             cut from it and linearly rescaled to the median and (p84-p16)/2
    #                             of the stamp. Better estimate of the spectrum than on the stamp
    #                             (many more pixels), no contamination from the hole edges.
    # blend_profile='LINEAR'      (default) linear transition between patch and
    #                             image + approximate variance correction.
    # blend_profile='COSINE'      raised-cosine transition (no slope discontinuity at the borders of
    #                             the transition band) + exact variance correction
    #                             1/sqrt(t^2+(1-t)^2) for independent fields.
    # rng                         numpy random Generator (None -> np.random.default_rng()).
    # blend_max                   maximum width [pixels] of the transition
    #                             band between patch and image (None: the minimum margin between the hole and
    #                             the patch - 1, i.e. ~0.75 x the hole size with patch_scale=2.5; around
    #                             the brightest sources, whose holes join many components, it reaches 35-50 FWHM
    #                             and replaces the real structure next to them, LOTSS280, SUMSS).
    #
    # The ob_val parameter (default=-99) indicates the values of the pixels outside
    # the borders of the scientific image (or other problematic pixels).
    # Patches should not be taken from this area.
    # image that should not be used to create the patch 
    # The function can be run iteratively, by identifying residual pixels that should 
    # be masked (pixels set to 0 in the output image).
    # Requires:
    # import cv2
    # import scipy
    # from scipy.ndimage import binary_dilation # expand a boolean mask of a few pixels
    # PLUS, the local functions:
    # sim_pix_distrib()
    # normalize_distribution2()


    if n_pix_contour<1:
        n_pix_contour=1

    hole_mask=hole_mask.astype(bool)

    # Out of border pixels
    OB_pix=np.where(image==ob_val)

    #----------------------------------------------------------
    # Set the number of pixels to add around each hole
    # Perform binary dilation on the mask
    if n_pix_contour>0:
        shrinked_mask = np.copy(hole_mask) # Copy original mask into a copy (shrinked version) - used for final renormalization
        dilated_mask = binary_dilation(hole_mask, iterations=n_pix_contour)

        # Dilated version used for final renormalization
        extended_mask = binary_dilation(hole_mask, iterations=n_pix_contour+n_pix_contour)
        # Outer corona: the ring between dilated_mask and extended_mask
        outer_corona_mask = np.logical_and(extended_mask, np.logical_not(dilated_mask))

        hole_mask=np.copy(dilated_mask)
    #----------------------------------------------------------
    # Create images with inner and outer coronas concentric to the holes in the image
    #------------------------------------------------------------------
    # GLOBAL_PSD option: one random realization of the whole image with the
    # power spectrum measured on the pixels outside the holes
    if (method==2 and patch_spectrum=='GLOBAL_PSD'):
        if rng is None:
            rng=np.random.default_rng()
        valid_g=(hole_mask==0) & (image!=ob_val) & (image!=0) & np.isfinite(image)
        GLOBAL_REALIZATION=None
        if np.sum(valid_g)>=16:
            GLOBAL_REALIZATION=random_field_from_masked_psd(image, valid_g, taper_pix=taper_pix, rng=rng)
    #------------------------------------------------------------------
    image_corona_masks=np.copy(image)
    image_corona_masks[:]=0
    image_corona_masks[outer_corona_mask==1]=+1
    #----------------------------------------------------------
    # set masked part of the image to 0
    image[hole_mask==1]=0.
    #----------------------------------------------------------

    image_out = np.copy(image)

    # Find connected components in the hole mask
    _, labels = cv2.connectedComponents(hole_mask.astype(np.uint8))

    #########################################################
    # Sort labels from the largest holes to the smallest ones
    # 2. Count pixels for each label
    num_pixels = np.bincount(labels.ravel())
    # 3. Exclude background (label 0) and sort remaining by pixel count (descending)
    # ascending order (smaller holes first)
    sorted_labels = np.argsort(num_pixels[1:]) + 1  # ascending
    # 4. Build remapping array: old_label -> new_label
    remap = np.zeros(np.max(labels) + 1, dtype=np.int32)
    remap[0] = 0  # Keep background as 0
    remap[sorted_labels] = np.arange(1, len(sorted_labels) + 1)
    # 5. Apply remapping in a vectorized way
    reordered_labels = remap[labels]
    # 6. Set labels to the reordered version
    labels =reordered_labels
    #########################################################


    # Iterate over each connected component (hole)
    # From the smallest hole to the largest one
    for hole_label in range(1, np.max(labels) + 1):
    # From the largest one to the smallest one
    #for hole_label in range(np.max(labels), 0, -1):
        # Find pixels belonging to the current hole
        hole_pixels = np.where(labels == hole_label)
        hole_OUT_pixels = np.where(labels != hole_label) # complementary index

        # Calculate hole center and bounding box coordinates
        y_center = int(np.mean(hole_pixels[0]))
        x_center = int(np.mean(hole_pixels[1]))
        min_y, max_y = np.min(hole_pixels[0]), np.max(hole_pixels[0])
        min_x, max_x = np.min(hole_pixels[1]), np.max(hole_pixels[1])

        # Compute the patch size based on the hole dimensions and scale factor
        patch_height = int((max_y - min_y + 1) * patch_scale)
        patch_width = int((max_x - min_x + 1) * patch_scale)
        if patch_height <=5 : patch_height=5
        if patch_width <=5 : patch_width=5

        # Calculate the patch coordinates
        patch_min_y = max(0, y_center - patch_height // 2)
        patch_max_y = min(image.shape[0], y_center + patch_height // 2)
        patch_min_x = max(0, x_center - patch_width // 2)
        patch_max_x = min(image.shape[1], x_center + patch_width // 2)

        size_x=patch_max_x-patch_min_x
        size_y=patch_max_y-patch_min_y

        # Initialize patch
        BCK_IMAGE_STAMP=np.copy(image_out[patch_min_y:patch_max_y, patch_min_x:patch_max_x])


        # Only include pixels belonging to the current hole label
        local_labels = labels[patch_min_y:patch_max_y, patch_min_x:patch_max_x]
        MASK = (local_labels == hole_label)

        # Patch
        PATCH=np.copy(BCK_IMAGE_STAMP)

        update_patch=0

        # Define the stamp to be replaced
        stamp_image=image[patch_min_y:patch_max_y, patch_min_x:patch_max_x]

        if (method == 1):

          # Initialize reference RMS
          ref_RMS=10.*np.sum(image**2)
          # Pixels out of the scientific image border (patches taken out of border should not be used) 
          ref_OOB=np.size(stamp_image[stamp_image==ob_val])

          # pixles with null values in the original image but not in this hole
          # (these pixels must be preserved at the end of the process
          null_pix_img=np.where((labels[patch_min_y:patch_max_y, patch_min_x:patch_max_x]!=hole_label) & (stamp_image==0.))

          CONVERGE=False
          while CONVERGE==False:
            for i in range(3):
              for j in range(3):
                  ########################################################################################
                  # Tweakreging around the i,j position
                  for i_tweak in range(10):
                      for j_tweak in range(10):
                          patch_corr_min_y=(i_tweak-5)+patch_min_y+(i-1)*min(patch_height,(patch_max_y-patch_min_y))
                          patch_corr_max_y=(i_tweak-5)+patch_corr_min_y+min(patch_height,(patch_max_y-patch_min_y))
                          patch_corr_min_x=(j_tweak-5)+patch_min_x+(j-1)*min(patch_width,(patch_max_x-patch_min_x))
                          patch_corr_max_x=(j_tweak-5)+patch_corr_min_x+min(patch_width,(patch_max_x-patch_min_x))

                          size_corr_x=patch_corr_max_x-patch_corr_min_x
                          size_corr_y=patch_corr_max_y-patch_corr_min_y

                          if patch_corr_min_y >= 0 and patch_corr_max_y<image.shape[0] and patch_corr_min_x >= 0 and patch_corr_max_x<image.shape[1] and size_x==size_corr_x and size_y==size_corr_y and not( abs(patch_corr_min_y-patch_min_y) < size_corr_y  and abs(patch_corr_min_x-patch_min_x) < size_corr_x  ) :

                            # REPLACEMENT ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
                            stamp_patch=image[patch_corr_min_y:patch_corr_max_y, patch_corr_min_x:patch_corr_max_x]
                            OOB=np.size(stamp_patch[stamp_patch==ob_val])
                            # Find suitable elements
                            OK_elem_mask=np.where((stamp_image!=0) & (stamp_image!=ob_val) & (stamp_patch>0) & (stamp_patch!=ob_val), True, False)

                            # number of suitable elements
                            N_ok=float(np.size(OK_elem_mask[OK_elem_mask==True]))
                            # V 1.0.3
                            #if N_ok>0:
                            # V 1.0.4
                            # if (N_ok>0 and np.size(stamp_patch[stamp_patch==0])<np.size(stamp_image[stamp_image==0])):
                            if (N_ok>0 and np.size(stamp_patch[stamp_patch==0])<np.size(stamp_image[stamp_image==0])):
                              # If there is one suitable element at least, compute RMS
                              diff=stamp_image[OK_elem_mask]-stamp_patch[OK_elem_mask]
                              RMS=np.sqrt(np.sum(diff**2)/(1.0+np.size(diff)))

                              DOIT=False
                              if OOB<ref_OOB:
                                DOIT=True
                              if (OOB<=ref_OOB and (RMS<ref_RMS and RMS!=0)):
                                DOIT=True
                              if DOIT==True:
                              #if (RMS<ref_RMS and RMS!=0 and OOB<=ref_OOB):
                                update_patch=1
                                ref_RMS=RMS
                                ref_OOB=OOB
                                PATCH=np.copy(image_out[patch_corr_min_y:patch_corr_max_y, patch_corr_min_x:patch_corr_max_x])
                                CONVERGE=True # One possible patch solution found for this hole
                            # REPLACEMENT END ::::::::::::::::::::::::::::::::::::::::::::::::::::::

            # Sometimes the procedure doesn't converge. This is
            #  because RMS doesn't decrease or because OOB increases
            # (some bad pixels are included in the patch). In this case,
            # the solution with bad pixels included must be taken into account
            # Bad pixels will be repaced by zeros.
            if ref_OOB>np.size(stamp_image):
              CONVERGE=True
            if CONVERGE==False:
              ref_OOB=ref_OOB+max(1,ref_OOB*0.1)

        ###########################################################
        ###########################################################
        # Method 2 (ACF)
        if method==2:

          # Create a random pixel distribution with same distribution as the non-zero pixels in the stamp


          # Get the ACF (only non-zero values are considered!) and convolve it with the random pixel image, to obtain a random stamp with similar pixel distribution

          #------------------------------------------------------------------
          # New options (v2.0.1 update): patch with the power spectrum of the
          # valid pixels (no contamination from the edges of the hole), linear
          # rescaling to the local statistics.
          NEW_PATCH=None
          valid_s=(stamp_image!=0) & (stamp_image!=ob_val) & np.isfinite(stamp_image)
          if patch_spectrum=='GLOBAL_PSD' and np.sum(valid_s)>=16 and np.size(np.unique(stamp_image[valid_s]))>=3:
              if GLOBAL_REALIZATION is not None:
                  NEW_PATCH=np.copy(GLOBAL_REALIZATION[patch_min_y:patch_max_y, patch_min_x:patch_max_x])
              if NEW_PATCH is not None:
                  if smooth_patch==True:
                      NEW_PATCH = gaussian_filter(NEW_PATCH, sigma=smooth_scale)
                  # linear rescaling to the median and (p84-p16)/2 of the valid pixels of the stamp
                  p_ref=np.percentile(stamp_image[valid_s],[16,50,84])
                  p_new=np.percentile(NEW_PATCH,[16,50,84])
                  if p_new[2]>p_new[0]:
                      NEW_PATCH=(NEW_PATCH-p_new[1])*(p_ref[2]-p_ref[0])/(p_new[2]-p_new[0])+p_ref[1]
                  else:
                      NEW_PATCH=None
          #------------------------------------------------------------------

          # LOCAL ACF 
          if (NEW_PATCH is None):

            # Compute local ACF
            # Note: it may not be sensible to the largest scales! Not suited for replacing large holes in background images (wide ACF)
            ACF_patch = scipy.signal.convolve2d(PATCH, np.flip(PATCH),mode='same',boundary='wrap')


          # GLOBAL ACF 


          # Obtain a random image with a PSF (ACF) similar to that measured in the PATCH to be replaced
          # The following one should be the proper way to obtain the result, but it doesn't work properly (it adds too contrast at the smallest scales (1-2 pixels), probably due to the impossibility to obtain an ACF over an infinite sampling area.
          if NEW_PATCH is None:
              RANDOM_stamp_image = deterministic_stamp_from_acf(ACF_patch, out_shape=stamp_image.shape)


          # TEST
          # TEST
          # TEST


          #-------------------------------
          # SHARPENING - ONLY FOR METHOD 2
          #-------------------------------
          # Need to increase the contrast of the output patch at very small scales,
          #  if the output patch is obtained by convolving the random pixels image
          #  with a PSF (an ACF, in this case).
          # The convolution would not preserve the small scale (pixel-scale) variation
          # as the smallest scale for the random pixel patch is the pixel size. 
          #-------------------------------
          if NEW_PATCH is None:
              if smooth_patch==True:
                  RANDOM_stamp_image = gaussian_filter(RANDOM_stamp_image, sigma=smooth_scale)

              # Define the PATCH to apply AND Normalize to the original distribution.
              PATCH=normalize_distribution2(RANDOM_stamp_image,stamp_image, perc1=16, perc2=84, precision=200, exclude_val=[0,ob_val], stepness=0.5)
          else:
              PATCH=NEW_PATCH


          ###########################################################
          ###########################################################


        ########################################################################################

        # Set remaining non valid pixels in the patch (when ref_OOB is still>0) to 0.
        PATCH[PATCH==ob_val]=0

        ########################################################################################

        # pixles with null values in the patch
        null_pix_patch=np.where(PATCH==0.)


        # --- Step 1: Place patch ---
        PATCHED_IMAGE_STAMP = np.copy(BCK_IMAGE_STAMP)
        PATCHED_IMAGE_STAMP[MASK] = PATCH[MASK]

        # --- Step 2: Define blending width ---
        # Distance from hole's bounding box to patch edges
        top_margin = min_y - patch_min_y
        bottom_margin = patch_max_y - max_y
        left_margin = min_x - patch_min_x
        right_margin = patch_max_x - max_x

        # This defines how many pixels outside the hole we want to blend over
        # Compute the minimum distance to any edge of the patch
        blend_width = int(min(top_margin, bottom_margin, left_margin, right_margin)) - 1
        if blend_max is not None and blend_max > 0:
            blend_width = min(blend_width, int(round(blend_max)))   # SRC_PATCH_BLEND_FWHM
        # Ensure blend_width is at least 1 to allow any blending
        # Ensure blend_width is at least 5 pixels to allow any blending
        blend_width = max(blend_width, 5)

        # --- Step 3: Compute transition band ---
        outside_mask = ~MASK

        # Distance from outside region to hole
        distance_out = distance_transform_edt(outside_mask)

        # Define transition mask: only within 'blend_width' from the hole boundary
        transition_band = (distance_out > 0) & (distance_out <= blend_width)

        # Normalize distance within the transition band only
        transition = np.zeros_like(distance_out)
        if blend_profile=='COSINE':
            # raised cosine: 1 at the hole boundary, 0 at blend_width, zero slope at both ends
            transition[transition_band] = 0.5*(1.0 + np.cos(np.pi*distance_out[transition_band]/blend_width))
        else:
            transition[transition_band] = 1.0 - (distance_out[transition_band] / blend_width)

        # Ensure transition is 1 at hole boundary, 0 at blend boundary
        transition = np.clip(transition, 0, 1)

        # --- Step 4: Apply blending only within transition band ---
        blend_region = transition_band

        PATCHED_IMAGE_STAMP[blend_region] = (
            PATCH[blend_region] * transition[blend_region]
            + BCK_IMAGE_STAMP[blend_region] * (1 - transition[blend_region])
        )


        # Apply optional correction factor, but only in the blend region
        if blend_profile=='COSINE':
            # exact variance correction for the weighted sum of two independent fields
            correction_factor = 1.0/np.sqrt(transition**2 + (1.0-transition)**2)
        else:
            correction_factor = 1.0 + (np.sqrt(2) - 1) * (2.0 * (0.5 - np.abs(transition - 0.5)))
        PATCHED_IMAGE_STAMP[blend_region] *= correction_factor[blend_region]

        #--------------------------------------------------------
        # Restore null pixels that were not in this specific hole
        # pixles with null values but not in this hole (these pixels must be preserved at the end of the process

        # (also these pixels must be preserved at the end of the process
        PATCHED_IMAGE_STAMP[null_pix_patch]=0.
        #--------------------------------------------------------

        # Set out image to patch values
        image_out[patch_min_y:patch_max_y, patch_min_x:patch_max_x] = PATCHED_IMAGE_STAMP


        # Restore out-of-border pixels to their original value
        image_out[OB_pix]=ob_val


    return image_out


def get_wpeak(xx,yy,fract=0.5):
    # measures the weighted peak of a x, y distribution by considering 
    # all (and only) the x values corresponding to y values higher than
    # y > fract*peak
    # where peak is the maximum of the distribution
    # IT RETURNS:
    # - the value of x corresponding to the weighted peak of the
    #   distribution
    # --------------------------------------------------------------
    PEACK_IDX=np.where(yy>fract*max(yy))
    PEACK_IDX=PEACK_IDX[0]
    X_PEACK=np.sum(xx[PEACK_IDX]*yy[PEACK_IDX])/np.sum(yy[PEACK_IDX])
    return X_PEACK


def normalize_distribution2(in_data_norm, in_data_ref, perc1=16, perc2=84, precision=100, exclude_val=None, stepness=0.5):

    # Normalizes and recenter the distribution of the values in a
    # numpy 2D array (data_norm) using a reference 2D array (data_ref)
    # as a reference. Even if the images look different, the distribution 
    # of values in them will be similar at the end of the process.
    # ------------------------------------------------------------
    # After an initial width normalization (performed using  
    # percentiles perc1 and perc2) and recentering of the 
    # distribution's peak, the function goes through an iterative 
    # procedure where the percentiles of the distribution are shifted
    # one by one to recreate the reference distribution
    # Available options:
    # precision=100 Set this value to the number of percentiles that 
    #               should be considered in the fine-tuning process.
    #               The higher the precision, the slower the process
    #               (The computational time scales linearly with this 
    #               parameter)
    # recenter='Peak' Initial recentering is performed using the peak
    #                   of the reference distribution as a reference
    #                   This option works better with Gaussian-like 
    #                   distributions
    # recenter='Median' Initial recentering is performed using the median
    #                   of the reference distribution as a reference.
    #                   This option works better with general distributions
    # - "exclude_val" Set this parameter to the value(s) that should not
    # be considered in the process (i.e., that will not be replicated).
    # These values will be left as they already are both in the original
    # and in the replicated (renormalized) distribution.
    # - sample='logistic' or 'linear'. In order to sample and replicate the
    # original distribution, the user can select between  an even
    # distribution of the sample bins ("linear") or a logistic one. In this
    # second case, extreme bins (the "wings" of the distribution) will be
    # sampled better than the central ones. The stepness of the logistic
    # function is set using the "stepness" parameter.
    # - stepness=0.5 When a logistic distribution of the bins is used to
    # sample the input distribution, this paraemter is used to select the
    # stepness of the logistic function (0-->almost linear, 1->step function.
    ############################################################
    # IMPORTANT: work on a copy of the input arrays (otherwise they will
    #            both be modified at the end of the process)
    data_norm=np.copy(in_data_norm)
    data_ref=np.copy(in_data_ref)

    # Flattened input arrays:
    F_data_ref=data_ref.flatten()
    F_data_norm=data_norm.flatten()
    # Remove NaNs:
    F_data_ref=F_data_ref[np.where(np.isnan(F_data_ref)==False)]
    F_data_norm=F_data_norm[np.where(np.isnan(F_data_norm)==False)]
    # Remove values that were asked to be excluded (exclude_val)
    if exclude_val!=None:
      for i in range(np.size(exclude_val)):
        if np.size(exclude_val)==1:
          F_data_ref=F_data_ref[F_data_ref!=exclude_val]
          F_data_norm=F_data_norm[F_data_norm!=exclude_val]
        if np.size(exclude_val)>1:
          F_data_ref=F_data_ref[F_data_ref!=exclude_val[i]]
          F_data_norm=F_data_norm[F_data_norm!=exclude_val[i]]

    #-----------------------------------------
    # INITIAL NORMALIZATION AND RECENTERING
    #-----------------------------------------
    perc_min=2.5
    perc_max=97.5
    xhist_ref, yhist_ref, bin_width_ref, minmax_hs_ref,perc_val_ref = get_histogram(F_data_ref,perc_min,perc_max,get_perc=[perc1, perc2], exclude_val=exclude_val)
    xhist_norm, yhist_norm, bin_width_norm, minmax_hs_norm,perc_val_norm = get_histogram(F_data_norm,perc_min,perc_max,get_perc=[perc1, perc2], exclude_val=exclude_val)

    PERC_DIFF_ref=perc_val_ref[1]-perc_val_ref[0]
    PERC_DIFF_norm=perc_val_norm[1]-perc_val_norm[0]

    #-----------------------------------------
    # Get weighted peaks (x values) of the distributions
    #-----------------------------------------
    X_PEAK_ref=get_wpeak(xhist_ref,yhist_ref,fract=0.5)
    X_PEAK_norm=get_wpeak(xhist_norm,yhist_norm,fract=0.5)


    #---------------------------------------------------------
    # USE ONE UNIQUE "exclude" value for successive analysis
    #---------------------------------------------------------
    # NVN (Non valid Numbers)
    NVN_ref=int(np.max(data_ref)+abs(np.max(data_ref)))+2 # this is a value that is not present in the array for sure, to avoid conflicts
    NVN_norm=int(np.max(data_norm)+abs(np.max(data_norm)))+2 # this is a value that is not present in the array for sure, to avoid conflicts
    if exclude_val!=None:
      for i in range(np.size(exclude_val)):
        if np.size(exclude_val)==1:
          IDX_NVN_norm=np.where(data_norm==exclude_val)
          IDX_NVN_ref=np.where(data_ref==exclude_val)
        if np.size(exclude_val)>1:
          IDX_NVN_norm=np.where(data_norm==exclude_val[i])
          IDX_NVN_ref=np.where(data_ref==exclude_val[i])

        # Set every non valid Number identified to NVN
        # (it automatically checks if the index array is empty).
        data_norm[IDX_NVN_norm]=NVN_norm
        data_ref[IDX_NVN_ref]=NVN_ref

    # All the non valid indexes identified
    IDX_NVN_norm_all=np.where(data_norm==NVN_norm)
    IDX_NVN_ref_all=np.where(data_ref==NVN_ref)
    #---------------------------------------------------------

    # PRE-NORMALIZATION:    
    data_norm[data_norm!=NVN_norm]=(((data_norm[data_norm!=NVN_norm]-X_PEAK_norm)/PERC_DIFF_norm)*PERC_DIFF_ref)+X_PEAK_ref

    #-----------------------------------------
    # PERCENTILES FINE-TUNING
    #-----------------------------------------
    tmp1=np.copy(data_norm)
    tmp1[:]=0
    VECT_PERC=(np.arange(precision+1)/float(precision))*100.
    # Apply the logistic function to get non-linear spacing.
    stepn=1/(1-max(min(abs(stepness),1-1e-6),1e-6))
    stepn=(stepn-1)*10.
    logistic_vec = 1 / (1 + np.exp(-stepn * (VECT_PERC/100. - 0.5)))
    logistic_vec = logistic_vec/(max(logistic_vec)-min(logistic_vec))
    logistic_vec = 100.*(logistic_vec-min(logistic_vec))
    VECT_PERC=logistic_vec


    ###############################
    # NEW VERSION (1.0.4)
    ###############################
    # Compute percentiles
    X_NORM_perc = np.percentile(data_norm[data_norm!=NVN_norm], VECT_PERC)
    X_REF_perc  = np.percentile(data_ref[data_ref!=NVN_ref], VECT_PERC)

    # Apply continuous mapping using interpolation
    valid_mask = (data_norm != NVN_norm) & (~np.isnan(data_norm))
    data_norm[valid_mask] = np.interp(
        data_norm[valid_mask],   # values to transform
        X_NORM_perc,             # source percentiles
        X_REF_perc               # target percentiles
    )

    # Restore NVNs originally present in the input image
    data_norm[IDX_NVN_norm_all] = in_data_norm[IDX_NVN_norm_all]
    ###############################

    return data_norm


def plot_compare_distrib(array1, array2, array3=[], exclude_val=None, label1='Array1', label2='Array2', label3=None, xlabel='Values', ylabel='Quantity', title='Array1 Vs Array2'):

    # given two (or threee) 2D arrays, it visualizes the comparison
    # among the distributions of their values.
    #
    # Using the norm keyword, the user can chose the preferred way 
    # to compare the distributions
    # - norm=None # Default option: the distributions are not normalized
    # - norm=area # the distributions are normalized by their area
    # - norm=peak # the distributions are normalized by their peak
    #
    # - "exclude_val" Set this parameter to the value(s) that should not
    # be considered in the process (i.e., that will not be replicated).
    # These values will be left as they already are both in the original
    # and in the replicated (renormalized) distribution.
    # Nan values are automatically excluded from the comparison
    #-----------------------------------------------------------

    # Flattened input arrays:
    F_array1=array1.flatten()
    F_array2=array2.flatten()
    if np.size(array3)!=0:
      F_array3=array3.flatten()
    # Remove NaNs:
    F_array1=F_array1[np.where(np.isnan(F_array1)==False)]
    F_array2=F_array2[np.where(np.isnan(F_array2)==False)]
    if np.size(array3)!=0:
      F_array3=F_array3[np.where(np.isnan(F_array3)==False)]
    # Remove values that were asked to be excluded (exclude_val)
    if exclude_val!=None:
      for i in range(np.size(exclude_val)):
        if np.size(exclude_val)==1:
          F_array1=F_array1[F_array1!=exclude_val]
          F_array2=F_array2[F_array2!=exclude_val]
          if np.size(array3)!=0:
            F_array3=F_array3[F_array3!=exclude_val] 
        if np.size(exclude_val)>1:
          F_array1=F_array1[F_array1!=exclude_val[i]]
          F_array2=F_array2[F_array2!=exclude_val[i]]
          if np.size(array3)!=0:
            F_array3=F_array3[F_array3!=exclude_val[i]] 
    #-----------------------------------------------------------

    perc_min=2.5
    perc_max=97.5
    xhist_1, yhist_1, bin_width_1, minmax_1 = get_histogram(F_array1,perc_min,perc_max,exclude_val=exclude_val)
    xhist_2, yhist_2, bin_width_2, minmax_2 = get_histogram(F_array2,perc_min,perc_max,exclude_val=exclude_val)
    if np.size(array3)!=0:
        xhist_3, yhist_3, bin_width_3, minmax_3 = get_histogram(F_array3,perc_min,perc_max,exclude_val=exclude_val)

    norm_val_1=1.
    norm_val_2=1.
    norm_val_3=1.


    norm_val_1=np.max(yhist_1)
    norm_val_2=np.max(yhist_2)
    if np.size(array3)!=0:
        norm_val_3=np.max(yhist_3)

    # Plot - histogram of image/array 1
    plt.plot(xhist_1, yhist_1/norm_val_1,color='blue', label=label1)
    # Plot - histogram of image/array 2
    plt.plot(xhist_2, yhist_2/norm_val_2,color='red', label=label2)
    if np.size(array3)!=0:
        plt.plot(xhist_3, yhist_3/norm_val_3,color='green', label=label3)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel(xlabel) 
    plt.legend()
    plt.show()
    return None


#########################################################################
# POWER SPECTRUM + FLUX DISTRIBUTION DIAGNOSTICS (added in v2.0.1 update)
#########################################################################
# For each component isolated from the original image and then simulated,
# the pixel-flux distribution and the power spectrum (2D and azimuthally
# averaged 1D) of the original and of the simulated component are
# computed and compared. The results are collected during the run by a
# PSReport object and written at the end of the run to a multi-page PDF
# (plus an ASCII table with the 1D power spectra).
#
# Power spectrum estimate (identical for original and simulated arrays):
#  - only pixels that are valid in BOTH arrays are used (common mask);
#  - the mean of the valid pixels is subtracted;
#  - the valid area is apodized with a cosine taper (width taper_pix)
#    to limit leakage from image borders / masked regions
#    (e.g. the primary-beam cut in interferometric images);
#  - P(k) = |FFT(window*(img-mean))|^2 / sum(window^2)
#    [flux^2 per pixel-mode], k in cycles/pixel;
#  - 1D P(k) = average of P(kx,ky) in logarithmic annuli of |k|.
# Since the same window is applied to both arrays, the ratio
# P_sim(k)/P_orig(k) is not biased by the window itself.
#########################################################################

import matplotlib
from matplotlib.figure import Figure  # GUI-independent figures (no display needed)
from matplotlib.backends.backend_pdf import PdfPages
import warnings
import datetime
# astropy warnings about non-standard/obsolete header keywords (RADECSYS, MJD-OBS,
# 4 WCS axes for a 2D image, ...): harmless, repeated at every FITS read -> silenced
from astropy.wcs import FITSFixedWarning
warnings.simplefilter('ignore', category=FITSFixedWarning)


def _valid_pixels(image, exclude_val=None):
    """Boolean map of finite pixels not equal to any of exclude_val."""
    valid = np.isfinite(image)
    if exclude_val is not None:
        for v in np.atleast_1d(exclude_val):
            valid &= (image != v)
    return valid


def _apodization_window(valid, taper_pix):
    """Cosine taper going from 0 (at the edge of the valid area or at the
    image border) to 1 (at a distance >= taper_pix from it)."""
    if taper_pix is None or taper_pix <= 0:
        return valid.astype(float)
    padded = np.pad(valid, 1, mode='constant', constant_values=False)
    dist = distance_transform_edt(padded)[1:-1, 1:-1]
    w = np.clip((dist - 0.5) / float(taper_pix), 0., 1.)
    return 0.5 * (1. - np.cos(np.pi * w))


def fft_filter_linear(img, filt):
    """Apply a Fourier filter as a LINEAR (non-circular) convolution.
    filt is defined on the Fourier grid of img (np.fft.fft2 order, real, as the filters built from
    the 2D power spectra): img is padded with zeros to (at least) twice its size, the filter is
    interpolated (linearly, periodic) on the finer frequency grid of the padded image, and the
    result is cropped to the original size. With the plain FFT the convolution is circular: what
    the filter spreads beyond one side of the image re-enters from the opposite side (simulated
    radial/elliptical patterns of a source near the bottom border of J1427: stripes over the top
    rows, rms ~30% of that of the patterns, where they should be ~0)."""
    from scipy.ndimage import map_coordinates
    import scipy.fft as _sfft
    img = np.asarray(img, dtype=float)
    ny, nx = img.shape
    Py, Px = _sfft.next_fast_len(2 * ny), _sfft.next_fast_len(2 * nx)
    iy = np.mod(np.fft.fftfreq(Py) * ny, ny)
    ix = np.mod(np.fft.fftfreq(Px) * nx, nx)
    IY, IX = np.meshgrid(iy, ix, indexing='ij')
    fp = map_coordinates(np.asarray(filt, dtype=float), [IY, IX], order=1, mode='grid-wrap')
    del IY, IX
    b = np.zeros((Py, Px))
    b[:ny, :nx] = img
    return np.real(np.fft.ifft2(np.fft.fft2(b) * fp))[:ny, :nx]


def _block_reduce_nanmean(arr, max_size=256):
    """Downsample a 2D array by block-averaging (NaN-aware) so that its
    largest side is <= max_size. Used only for the previews in the PDF."""
    ny, nx = arr.shape
    f = int(np.ceil(max(ny, nx) / float(max_size)))
    if f <= 1:
        return np.array(arr, dtype=float)
    ny2, nx2 = (ny // f) * f, (nx // f) * f
    a = np.array(arr[:ny2, :nx2], dtype=float).reshape(ny2 // f, f, nx2 // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(np.nanmean(a, axis=3), axis=1)


def compute_power_spectrum(image, valid=None, window=None, nbins=40):
    """
    Compute the 2D power spectrum and the azimuthally averaged 1D power
    spectrum of an image.

    image  : 2D array
    valid  : boolean map of pixels to be used (default: finite pixels)
    window : apodization window (default: valid.astype(float))
    nbins  : number of logarithmic |k| bins between 1/max(nx,ny) and 0.5

    Returns a dictionary with:
     k        : bin centers [cycles/pixel]
     P        : 1D power spectrum (mean of P(kx,ky) in each annulus)
     P_err    : standard error of the mean in each annulus
     Nmodes   : number of Fourier modes in each annulus
     P2D      : fftshifted 2D power spectrum
    """
    img = np.asarray(image, dtype=float)
    if valid is None:
        valid = np.isfinite(img)
    if window is None:
        window = valid.astype(float)
    window = np.where(valid, window, 0.)
    sw = np.sum(window)
    sw2 = np.sum(window ** 2)
    if sw <= 0 or sw2 <= 0:
        raise ValueError('compute_power_spectrum(): no valid pixels')

    data = np.where(valid, img, 0.)
    mean = np.sum(data * window) / sw
    data = (data - mean) * window

    P2 = np.abs(np.fft.fft2(data)) ** 2 / sw2

    ny, nx = img.shape
    KX, KY = np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny))
    K = np.hypot(KX, KY).ravel()
    kmin = 1. / max(nx, ny)
    kmax = 0.5
    edges0 = np.logspace(np.log10(kmin), np.log10(kmax), nbins + 1)
    # Logarithmic bins, but never narrower than the Fourier-mode spacing
    # (otherwise some bins at low k would be empty)
    edges = [edges0[0]]
    for e_ in edges0[1:]:
        if e_ - edges[-1] >= kmin:
            edges.append(e_)
    if edges[-1] < kmax:
        edges[-1] = kmax
    edges = np.array(edges)
    nbins = len(edges) - 1
    idx = np.digitize(K, edges) - 1
    good = (idx >= 0) & (idx < nbins)
    Pflat = P2.ravel()
    Nmodes = np.bincount(idx[good], minlength=nbins).astype(float)
    S1 = np.bincount(idx[good], weights=Pflat[good], minlength=nbins)
    S2 = np.bincount(idx[good], weights=Pflat[good] ** 2, minlength=nbins)
    with np.errstate(invalid='ignore', divide='ignore'):
        Pmean = S1 / Nmodes
        var = S2 / Nmodes - Pmean ** 2
        Perr = np.sqrt(np.clip(var, 0, None) / Nmodes)
    Pmean[Nmodes == 0] = np.nan
    Perr[Nmodes == 0] = np.nan
    kc = np.sqrt(edges[:-1] * edges[1:])

    return {'k': kc, 'P': Pmean, 'P_err': Perr, 'Nmodes': Nmodes,
            'k_edges': edges, 'P2D': np.fft.fftshift(P2)}


class PSReport:
    """
    Collects, during a noisempire run, the comparisons between components
    isolated from the original image and the corresponding simulated
    components (flux distribution + power spectrum), and writes them to
    a multi-page PDF (and the 1D power spectra to an ASCII table).

    Only small summary products (histograms, 1D spectra, downsampled
    previews) are stored, so memory usage stays low.
    Any error raised while computing a comparison is caught and reported
    as a warning: the diagnostics never stop the simulation.
    """

    def __init__(self, enabled=True, valid_mask=None, exclude_val=None,
                 pix_scale=None, beam_fwhm_pix=None, taper_pix=None,
                 nbins=40, preview_size=256):
        self.enabled = enabled
        self.valid_mask = valid_mask
        self.exclude_val = exclude_val
        self.pix_scale = pix_scale              # [arcsec/pixel]
        self.beam_fwhm_pix = beam_fwhm_pix      # [pixels] (max beam FWHM)
        self.taper_pix = taper_pix
        self.nbins = nbins
        self.preview_size = preview_size
        self.entries = []
        self.notes = []
        self._k = None

    # --------------------------------------------------------------
    def add_note(self, text):
        if self.enabled:
            self.notes.append(text)

    # --------------------------------------------------------------
    def add(self, name, original, simulated, description='', priority=10, valid=None, hist_nonzero=False, sig_stat='sigma',
            extras=None, note=None):
        """Compare an original component with its simulated counterpart.
        valid (optional): additional boolean mask of the pixels to be compared (combined with
        the global one), e.g. pixels excluded in either image -> excluded in both.
        hist_nonzero: flux distributions (and statistics) computed only on the non-zero pixels
        of each map (sparse maps, e.g. isolated sources); the power spectra always use all the
        valid pixels.
        extras: further maps drawn on the same page (flux distribution and power spectrum,
        same pixels and bins), list of dicts: label, map, color, ls, tag (column name in the table),
        ratio=(num, den) with num/den in 'orig', 'sim', 'self' (ratio drawn in the lower panel) and
        ratio_label; note: list of text lines written at the bottom of the page (e.g. the factors by
        which the injected radial/elliptical patterns were multiplied)."""
        if not self.enabled:
            return
        try:
            self.entries.append(self._compare(name, original, simulated, description, priority, valid, hist_nonzero, extras=extras))
            e = self.entries[-1]
            # sig_stat='std': standard deviation instead of (p84-p16)/2 for maps that are
            # mostly ~0 (radial/elliptical patterns: the percentiles see almost only zeros, and they
            # depend on the fraction of the image covered, J1229 x6-8 with the same rms)
            e['sig_stat'] = sig_stat
            e['note'] = list(note) if note else []
            print(' [PS report] ' + name + ': ' + self._summary_string(e))
        except Exception as err:
            print(' [PS report] WARNING: comparison "' + name + '" skipped (' + repr(err) + ')')

    # --------------------------------------------------------------
    def _compare(self, name, original, simulated, description, priority, extra_valid=None, hist_nonzero=False, extras=None):
        orig = np.asarray(original, dtype=float)
        sim = np.asarray(simulated, dtype=float)
        if orig.shape != sim.shape:
            raise ValueError('shape mismatch ' + str(orig.shape) + ' vs ' + str(sim.shape))

        valid = _valid_pixels(orig, self.exclude_val) & _valid_pixels(sim, self.exclude_val)
        if self.valid_mask is not None:
            valid &= self.valid_mask
        if extra_valid is not None:
            valid &= np.asarray(extra_valid, dtype=bool)
        if np.sum(valid) < 16:
            raise ValueError('too few valid pixels')

        taper = self.taper_pix
        if taper is None:
            taper = 0
        window = _apodization_window(valid, taper)

        ps_o = compute_power_spectrum(orig, valid=valid, window=window, nbins=self.nbins)
        ps_s = compute_power_spectrum(sim, valid=valid, window=window, nbins=self.nbins)
        self._k = ps_o['k']

        # Flux distributions (common bins)
        vo = orig[valid]
        vs = sim[valid]
        if hist_nonzero:
            vo = orig[valid & (orig != 0)]
            vs = sim[valid & (sim != 0)]
            if vo.size < 2 or vs.size < 2:
                vo = orig[valid]
                vs = sim[valid]
        # further maps (extras): same valid pixels, window and bins
        ex_in = []
        for x_ in (extras or []):
            a_ = np.asarray(x_['map'], dtype=float)
            if a_.shape != orig.shape:
                continue
            ex_in.append((x_, np.where(np.isfinite(a_), a_, 0.)))
        vex = [a_[valid & (a_ != 0)] if (hist_nonzero and np.sum(valid & (a_ != 0)) >= 2) else a_[valid] for _, a_ in ex_in]
        # Bins uniformly spaced in asinh((x-x0)/s): linear inside ~ +-1 sigma, logarithmic in
        # the tails, so both the noise peak and the source tail are resolved.
        lo = min([np.min(vo), np.min(vs)] + [np.min(v_) for v_ in vex if v_.size])
        hi = max([np.max(vo), np.max(vs)] + [np.max(v_) for v_ in vex if v_.size])
        if not hi > lo:
            hi = lo + 1.
        p16, x0, p84 = np.percentile(vo, [16, 50, 84])
        s_lin = (p84 - p16) / 2.
        if not s_lin > 0:
            s_lin = np.std(vo) if np.std(vo) > 0 else (hi - lo) / 100.
        t = np.linspace(np.arcsinh((lo - x0) / s_lin), np.arcsinh((hi - x0) / s_lin), 151)
        bins = x0 + s_lin * np.sinh(t)
        bins[0], bins[-1] = lo, hi
        h_o, _ = np.histogram(vo, bins=bins, density=True)
        h_s, _ = np.histogram(vs, bins=bins, density=True)

        def _stats(v):
            p = np.percentile(v, [2.5, 16, 50, 84, 97.5])
            return {'median': p[2], 'sigma': (p[3] - p[1]) / 2., 'p2.5': p[0], 'p97.5': p[4],
                    'mean': np.mean(v), 'std': np.std(v),
                    'flux': np.sum(v), 'max': np.max(v), 'npix': int(v.size)}

        # Previews (masked pixels -> NaN)
        prev_o = _block_reduce_nanmean(np.where(valid, orig, np.nan), self.preview_size)
        prev_s = _block_reduce_nanmean(np.where(valid, sim, np.nan), self.preview_size)
        with np.errstate(divide='ignore'):
            p2o = _block_reduce_nanmean(np.log10(ps_o['P2D'] + 1e-300), self.preview_size)
            p2s = _block_reduce_nanmean(np.log10(ps_s['P2D'] + 1e-300), self.preview_size)

        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = ps_s['P'] / ps_o['P']

        ex_out = []
        for (x_, a_), v_ in zip(ex_in, vex):
            if v_.size < 2:
                continue
            ps_x = compute_power_spectrum(a_, valid=valid, window=window, nbins=self.nbins)
            h_x, _ = np.histogram(v_, bins=bins, density=True)
            num, den = x_.get('ratio', ('self', 'orig'))
            pick = {'orig': ps_o['P'], 'sim': ps_s['P'], 'self': ps_x['P']}
            with np.errstate(invalid='ignore', divide='ignore'):
                r_x = pick[num] / pick[den]
            ex_out.append({'label': x_.get('label', 'extra'), 'color': x_.get('color', 'tab:green'), 'ls': x_.get('ls', '--'),
                           'tag': x_.get('tag', 'extra'), 'ratio_label': x_.get('ratio_label', ''),
                           'ps': {k: ps_x[k] for k in ('k', 'P', 'P_err', 'Nmodes')}, 'h': h_x, 'stats': _stats(v_), 'ratio': r_x})

        # patterns calibrated on the isolated patterns: the injected patterns are the
        # detected ones x calibration factors (they compensate the part that the isolation does not recover), so
        # injected / detected differs from 1 by construction; the summary table and the overview page use
        # injected / (detected x factors) = the injected patterns WITHOUT the factors vs the detected ones
        xd_ = next((x_ for x_ in ex_out if x_.get('tag') == 'detXfac'), None)
        sm_diag = self._scale_metrics(ps_o['k'], xd_['ratio'], ps_o['P']) if xd_ is not None else None
        return {'name': name, 'description': description, 'priority': priority, 'extras': ex_out,
                'scale_metrics_diag': sm_diag,
                'shape': orig.shape, 'n_valid': int(np.sum(valid)),
                'ps_o': {k: ps_o[k] for k in ('k', 'P', 'P_err', 'Nmodes')},
                'ps_s': {k: ps_s[k] for k in ('k', 'P', 'P_err', 'Nmodes')},
                'ratio': ratio,
                'hist_bins': bins, 'h_o': h_o, 'h_s': h_s, 'hist_lin': s_lin,
                'stats_o': _stats(vo), 'stats_s': _stats(vs), 'hist_nonzero': bool(hist_nonzero),
                'prev_o': prev_o, 'prev_s': prev_s, 'p2o': p2o, 'p2s': p2s,
                'scale_metrics': self._scale_metrics(ps_o['k'], ratio, ps_o['P'])}

    # --------------------------------------------------------------
    def _scale_ranges(self):
        """k ranges (cycles/pixel) used to summarize P_sim/P_orig."""
        if self.beam_fwhm_pix is not None and self.beam_fwhm_pix > 0:
            kb = 1. / self.beam_fwhm_pix
            return [('> 4 beams', 0., kb / 4.),
                    ('1-4 beams', kb / 4., kb),
                    ('< 1 beam', kb, 0.5)]
        return [('large', 0., 0.05), ('intermediate', 0.05, 0.2), ('small', 0.2, 0.5)]

    # relative power floor of the k ranges summaries
    P_FLOOR = 1e-6

    def _scale_metrics(self, k, ratio, p_orig=None):
        """Mean of log10(P_sim/P_orig) in each k range and rms [dex] over all the k bins.
        Only the k bins where the ORIGINAL power is >= P_FLOOR x its maximum are used:
        below the beam scale the power of the images falls to 1e-10-1e-12 of the maximum (precision
        floor), where tiny absolute differences give large ratios; these bins dominated the mean
        (MKAT cutout, final image < 1 beam: 2.4, while the power-carrying bins give 0.40)."""
        out = []
        ok = np.isfinite(ratio) & (ratio > 0)
        if p_orig is not None:
            pmax = np.nanmax(p_orig) if np.any(np.isfinite(p_orig)) else 0.
            ok &= np.isfinite(p_orig) & (p_orig >= self.P_FLOOR * pmax)
        for label, k1, k2 in self._scale_ranges():
            sel = (k >= k1) & (k < k2) & ok
            if np.any(sel):
                out.append((label, 10 ** np.mean(np.log10(ratio[sel]))))
            else:
                out.append((label, np.nan))
        rms_dex = np.sqrt(np.mean(np.log10(ratio[ok]) ** 2)) if np.any(ok) else np.nan
        out.append(('rms [dex]', rms_dex))
        return out

    def _summary_string(self, e):
        so, ss = e['stats_o'], e['stats_s']
        if e.get('hist_nonzero'):
            # source maps: (p84-p16)/2 of the source pixels depends mostly on how many faint
            # pixels of the wings are included in the segmentation (ALMA calibrators: x0.01-x50
            # with identical power spectra) -> total flux, peak and number of pixels
            txt = 'total flux orig=%.4g sim=%.4g, peak orig=%.4g sim=%.4g, source pixels orig=%d sim=%d | P_sim/P_orig: ' % (
                so['flux'], ss['flux'], so['max'], ss['max'], so['npix'], ss['npix'])
        else:
            q_ = 'std' if e.get('sig_stat') == 'std' else 'sigma'
            txt = '%s orig=%.4g sim=%.4g | P_sim/P_orig: ' % ('rms' if q_ == 'std' else 'sigma', so[q_], ss[q_])
        txt += ', '.join(['%s %.3g' % (l, v) for l, v in e['scale_metrics']])
        if e.get('scale_metrics_diag') is not None:
            # the value used in the summary table and in the overview page
            txt += ' | injected / (detected x factors): ' + ', '.join(['%s %.3g' % (l, v) for l, v in e['scale_metrics_diag']])
        for x_ in e.get('extras', []):
            q_ = 'std' if e.get('sig_stat') == 'std' else 'sigma'
            txt += ' | %s: %s %.4g' % (x_['label'], 'rms' if q_ == 'std' else 'sigma', x_['stats'][q_])
        return txt

    # --------------------------------------------------------------
    def _add_angular_axis(self, ax, compact=False):
        """Top axis with the scale 1/k in pixels and, if the pixel scale is known, in arcsec (pix_scale / k).
       
        compact=True (small panels of the pages of the components): pixels only on the ticks, one line, the
        conversion to arcsec in the label."""
        from matplotlib import ticker as mticker
        ps = float(self.pix_scale) if (self.pix_scale is not None and self.pix_scale > 0) else None

        def k2s(k):
            k = np.asarray(k, dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.where(k > 0, 1. / np.where(k > 0, k, 1.), np.inf)

        sec = ax.secondary_xaxis('top', functions=(k2s, k2s))
        sec.xaxis.set_minor_locator(mticker.NullLocator())
        if compact:
            sec.xaxis.set_major_locator(mticker.FixedLocator([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]))
            sec.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: '%g' % v))
            sec.set_xlabel('scale = 1/k [pixels]' + (('   (1 pixel = %.3g")' % ps) if ps is not None else ''), fontsize=7, labelpad=2)
            sec.tick_params(labelsize=6.5, pad=1)
            return
        sec.xaxis.set_major_locator(mticker.FixedLocator([2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]))
        if ps is not None:
            sec.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: '%g px\n%.3g"' % (v, v * ps)))
            sec.set_xlabel('scale = 1/k  [pixels; arcsec]', fontsize=8)
        else:
            sec.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: '%g px' % v))
            sec.set_xlabel('scale = 1/k  [pixels]', fontsize=8)
        sec.tick_params(labelsize=7)

    def _mark_beam(self, ax, label=False, fontsize=7):
        if self.beam_fwhm_pix is not None and self.beam_fwhm_pix > 0:
            ax.axvline(1. / self.beam_fwhm_pix, color='gray', ls='--', lw=0.8)
            if label:
                # label of the line: beam FWHM (major axis)
                ps = float(self.pix_scale) if (self.pix_scale is not None and self.pix_scale > 0) else None
                t_ = 'beam FWHM = %.2f px' % self.beam_fwhm_pix + ((' = %.3g"' % (self.beam_fwhm_pix * ps)) if ps is not None else '')
                ax.text(1. / self.beam_fwhm_pix, 0.97, t_, transform=ax.get_xaxis_transform(), rotation=90,
                        ha='right', va='top', fontsize=fontsize, color='0.3',
                        bbox=dict(facecolor='white', alpha=0.75, lw=0, pad=1.0))

    # --------------------------------------------------------------
    def _page_summary(self, pdf, title_info, ordered):
        fig = Figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.95, 'NOISEMPIRE - flux distribution & power spectrum report',
                 fontsize=15, weight='bold')
        y = 0.91
        for line in title_info:
            fig.text(0.05, y, line, fontsize=9, family='monospace')
            y -= 0.022
        y -= 0.01
        ranges = [r[0] for r in self._scale_ranges()]
        header = '%-46s %10s %10s %10s ' % ('Component', 'sig_orig', 'sig_sim', 'sig_ratio')
        header += ' '.join(['%11s' % r for r in ranges]) + ' %10s' % 'rms[dex]'
        fig.text(0.05, y, 'P_sim/P_orig (geometric mean in k ranges; beam scale k=1/FWHM_max):',
                 fontsize=9, family='monospace')
        y -= 0.025
        fig.text(0.05, y, header, fontsize=8, family='monospace', weight='bold')
        y -= 0.022
        for e in ordered:
            so, ss = e['stats_o'], e['stats_s']
            q, nm_ = ('flux', e['name'][:43] + ' (*)') if e.get('hist_nonzero') else (('std', e['name'][:43] + ' (r)') if e.get('sig_stat') == 'std' else ('sigma', e['name'][:46]))
            # patterns: injected without the calibration factors, flag (f)
            sm_ = e['scale_metrics_diag'] if e.get('scale_metrics_diag') is not None else e['scale_metrics']
            if e.get('scale_metrics_diag') is not None:
                nm_ = nm_[:-1] + ',f)' if nm_[-4:] in (' (r)', ' (*)') else nm_[:42] + ' (f)'
            sr = ss[q] / so[q] if so[q] != 0 else np.nan
            row = '%-46s %10.4g %10.4g %10.3f ' % (nm_, so[q], ss[q], sr)
            # '-': no k bin of that range carries power (P_FLOOR)
            row += ' '.join([('%11.3f' % v) if np.isfinite(v) else '%11s' % '-' for _, v in sm_[:-1]])
            row += (' %10.3f' % sm_[-1][1]) if np.isfinite(sm_[-1][1]) else ' %10s' % '-'
            fig.text(0.05, y, row, fontsize=8, family='monospace')
            y -= 0.02
        y -= 0.015
        # notes wrapped at the page width;
        # 165 characters of 8-pt text fit in the 0.05-0.97 width of the A4 landscape page
        import textwrap
        for n in self.notes:
            for j_, l_ in enumerate(textwrap.wrap('- ' + n, width=165, subsequent_indent='  ')):
                fig.text(0.05, y, l_, fontsize=8)
                y -= 0.017
            y -= 0.004
        if any(e.get('hist_nonzero') for e in ordered):
            fig.text(0.05, 0.05, '(*) source maps: total flux of the source pixels instead of sigma '
                     '(sigma of the source pixels depends on the number of faint wing pixels in the segmentation).',
                     fontsize=7, style='italic')
        if any(e.get('sig_stat') == 'std' for e in ordered):
            fig.text(0.05, 0.065, '(r) pattern maps (mostly ~0): standard deviation instead of sigma = (p84-p16)/2.',
                     fontsize=7, style='italic')
        if any(e.get('scale_metrics_diag') is not None for e in ordered):
            fig.text(0.05, 0.094, '(f) patterns: P_sim/P_orig = injected / (detected x calibration factors), i.e. the injected patterns without the factors that compensate '
                     'the part not recovered by the isolation', fontsize=7, style='italic')
            fig.text(0.05, 0.08, '     (= 1 if the injection does what is intended); factors and the other comparisons on the pages of the patterns.',
                     fontsize=7, style='italic')
        fig.text(0.05, 0.03, 'sigma = (p84-p16)/2 of valid pixels. Power spectra computed on the '
                 'pixels valid in both images, mean subtracted, cosine-tapered edges '
                 '(taper = %s pix).' % (('%.1f' % self.taper_pix) if self.taper_pix else '0'),
                 fontsize=7, style='italic')
        pdf.savefig(fig)

    def _page_overview(self, pdf, ordered):
        fig = Figure(figsize=(11.69, 8.27))
        ax1 = fig.add_axes([0.08, 0.55, 0.86, 0.35])
        ax2 = fig.add_axes([0.08, 0.08, 0.86, 0.38], sharex=ax1)
        cmap = matplotlib.colormaps['tab10']
        for i, e in enumerate(ordered):
            c = cmap(i % 10)
            # patterns calibrated on the isolated patterns: simulated side = injected
            # patterns WITHOUT the calibration factors (P_injected x P_detected / P_(detected x factors)), ratio =
            # injected / (detected x factors); the factors (by construction != 1) are on the pages of the patterns
            xd_ = next((x_ for x_ in e.get('extras', []) if x_.get('tag') == 'detXfac'), None)
            if xd_ is not None:
                with np.errstate(invalid='ignore', divide='ignore'):
                    P_s_ = e['ps_s']['P'] * e['ps_o']['P'] / xd_['ps']['P']
                r_, lab_ = xd_['ratio'], e['name'] + ': injected without the calibration factors'
            else:
                P_s_, r_, lab_ = e['ps_s']['P'], e['ratio'], e['name']
            ax1.loglog(e['ps_o']['k'], e['ps_o']['P'], color=c, lw=1.4, label=lab_)
            ax1.loglog(e['ps_s']['k'], P_s_, color=c, lw=1.0, ls='--')
            ax2.semilogx(e['ps_o']['k'], r_, color=c, lw=1.2, label=lab_)
        ax1.set_ylabel('P(k)')
        ax1.set_title('All components: original (solid) vs simulated (dashed)', fontsize=11, pad=34)
        ax1.legend(fontsize=7, ncol=2)
        self._add_angular_axis(ax1)
        self._add_angular_axis(ax2)
        ax1.tick_params(labelbottom=False)
        ax2.axhline(1, color='k', lw=0.8)
        ax2.axhspan(0.8, 1.25, color='0.9', zorder=0)
        ax2.set_yscale('log')
        ax2.set_ylim(0.1, 10)
        ax2.set_ylabel('P_sim / P_orig')
        ax2.set_xlabel('k [cycles/pixel]')
        for ax in (ax1, ax2):
            self._mark_beam(ax, label=True)
            ax.grid(alpha=0.3, which='both')
        pdf.savefig(fig)

    # share of the power of each component of the image per scale band (page after the overview):
    # name of the page of the component, label, colour (fixed order: categorical palette validated for
    # colour-vision deficiencies on adjacent pairs, light background)
    SHARE_COMPONENTS = (('Noise - real RMS', 'noise', '#2a78d6'),
                        ('Background - large scale (bck1)', 'background, large scale (bck1)', '#eb6834'),
                        ('Background - small scale (bck2)', 'background, small scale (bck2)', '#1baf7a'),
                        ('High-frequency (HF) patterns', 'high-frequency patterns', '#eda100'),
                        ('Radial patterns (REP)', 'radial patterns', '#e87ba4'),
                        ('Elliptical patterns (REP)', 'elliptical patterns', '#008300'),
                        ('Sources only', 'sources', '#6250d6'),
                        ('Bowls around the sources', 'bowls around the sources', '#e34948'))   # slot 8 of the palette
    SHARE_TOTAL = 'Original image vs final simulation'

    def _share_bands(self):
        kb = 1. / self.beam_fwhm_pix
        return [('> 8 beams', 0., kb / 8.), ('4-8 beams', kb / 8., kb / 4.), ('2-4 beams', kb / 4., kb / 2.),
                ('1-2 beams', kb / 2., kb), ('< 1 beam', kb, np.inf)]

    def _component_shares(self, ordered):
        """Power of each component per scale band (bands in units of the beam FWHM): sum over
        the Fourier modes of the band of the power spectrum of the component map (1D bins assigned by their
        central k), for the original and the simulated component, and of the whole image. None if fewer
        than 2 components or no beam size."""
        if self.beam_fwhm_pix is None or not self.beam_fwhm_pix > 0:
            return None
        by = {e['name']: e for e in ordered}
        comps = [(lab, col, by[n]) for n, lab, col in self.SHARE_COMPONENTS if n in by]
        if len(comps) < 2:
            return None
        bands = self._share_bands()

        def bandpow(ps):
            k, P, N = np.asarray(ps['k']), np.asarray(ps['P']), np.asarray(ps['Nmodes'])
            ok = np.isfinite(P)
            return np.array([float(np.sum((P * N)[ok & (k >= k1) & (k < k2)])) for _, k1, k2 in bands])

        def orig_ps(e):
            # radial/elliptical patterns: the isolation recovers only part of the patterns, the simulation contains the
            # complete (injected) ones; on the original side the detected patterns x the calibration factors (same
            # estimate of the complete patterns), when available
            for x_ in e.get('extras', []):
                if x_.get('tag') == 'detXfac':
                    return x_['ps']
            return e['ps_o']

        res = dict(bands=[b[0] for b in bands], comps=[(lab, col) for lab, col, _ in comps],
                   orig=np.array([bandpow(orig_ps(e)) for _, _, e in comps]).T, sim=np.array([bandpow(e['ps_s']) for _, _, e in comps]).T,
                   tot_o=None, tot_s=None)
        if self.SHARE_TOTAL in by:
            res['tot_o'], res['tot_s'] = bandpow(by[self.SHARE_TOTAL]['ps_o']), bandpow(by[self.SHARE_TOTAL]['ps_s'])
        return res

    def _page_shares(self, pdf, ordered):
        """Stacked bars: for each scale band, the share of the power of each component in the
        original (left bar) and in the simulation (right bar); upper panel: all the components; lower panel:
        without the sources (in images with a bright source the sources carry ~100% of the power at every
        scale and the other components are invisible in the upper panel)."""
        sh = self._component_shares(ordered)
        if sh is None:
            return
        import textwrap as _tw
        fig = Figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.955, 'Contribution of each component to the power of the image, per scale band', fontsize=13, weight='bold')
        nb = len(sh['bands'])
        x = np.arange(nb)
        dx, w = 0.21, 0.38
        ink, ink2 = '#0b0b0b', '#52514e'
        labs = [lab for lab, _ in sh['comps']]
        i_src = [i for i, l in enumerate(labs) if l == 'sources']
        panels = [('whole image (all the components)', list(range(len(labs))), True)]
        if i_src and len(labs) > 2:
            panels.append(('image without the sources', [i for i in range(len(labs)) if i not in i_src], False))
        h_, l_ = [], []
        for ip, (title, idx, with_tot) in enumerate(panels):
            ax = fig.add_axes([0.08, 0.57 - 0.45 * ip, 0.60, 0.31] if len(panels) > 1 else [0.08, 0.25, 0.60, 0.62])
            for side, off in (('orig', -dx), ('sim', dx)):
                M = sh[side][:, idx]
                S = M.sum(axis=1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    F = np.where(S[:, None] > 0, M / np.where(S[:, None] > 0, S[:, None], 1.), 0.)
                bot = np.zeros(nb)
                for jc, ic in enumerate(idx):
                    lab, col = sh['comps'][ic]
                    b_ = ax.bar(x + off, 100. * F[:, jc], w, bottom=100. * bot, color=col, edgecolor='white', linewidth=1.2, zorder=2)
                    if side == 'orig' and lab not in l_:
                        h_.append(b_)
                        l_.append(lab)
                    # share printed on the segments >= 7% (dark ink on the light fills, white on the dark ones)
                    rgb = matplotlib.colors.to_rgb(col)
                    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                    for ib in range(nb):
                        if F[ib, jc] >= 0.07:
                            ax.text(x[ib] + off, 100. * (bot[ib] + 0.5 * F[ib, jc]), '%.0f%%' % (100. * F[ib, jc]), ha='center', va='center',
                                    fontsize=7, color=(ink if lum > 0.45 else 'white'), zorder=3)
                    bot = bot + F[:, jc]
                tot = sh['tot_o' if side == 'orig' else 'tot_s'] if with_tot else None
                for ib in range(nb):
                    ax.text(x[ib] + off, -4., 'orig' if side == 'orig' else 'sim', ha='center', va='top', fontsize=8, color=ink)
                    if tot is not None and tot[ib] > 0:
                        ax.text(x[ib] + off, -12., '%.2f' % (S[ib] / tot[ib]), ha='center', va='top', fontsize=7.5, color=ink2)
            for ib, bl_ in enumerate(sh['bands']):
                ax.text(x[ib], -21. if with_tot else -13., bl_, ha='center', va='top', fontsize=9, color=ink, weight='bold')
            if with_tot and sh['tot_o'] is not None:
                ax.text(-0.62, -12., 'sum / image:', ha='right', va='top', fontsize=7.5, color=ink2)
            ax.set_title(title, fontsize=10, loc='left', color=ink)
            ax.set_xlim(-0.6, nb - 0.4)
            ax.set_ylim(0., 100.)
            ax.set_xticks([])
            ax.set_ylabel('share of the power [%]', color=ink, fontsize=9)
            ax.yaxis.grid(True, color='0.88', lw=0.6, zorder=0)
            for sp_ in ('top', 'right', 'bottom'):
                ax.spines[sp_].set_visible(False)
            ax.spines['left'].set_color('0.6')
            ax.tick_params(colors=ink2, labelsize=8)
        # legend in the order of the stack (top to bottom)
        order_ = [l_.index(lab) for lab in labs[::-1] if lab in l_]
        fig.legend([h_[i] for i in order_], [l_[i] for i in order_], loc='upper left', bbox_to_anchor=(0.72, 0.89), fontsize=8.5, frameon=False,
                   title='component (top to bottom)', title_fontsize=8.5)
        txt = ('For each band of spatial scales (in units of the beam FWHM; "< 1 beam" = scales smaller than the beam), the power of each '
               'component is the sum of its power spectrum over the Fourier modes of the band; the bars show its share of the sum over the '
               'components, in the original image (left bar) and in the simulation (right bar). The components are the maps compared in '
               'the pages of this report (the simulated ones at the stage where they are generated; the later corrections of the sums of '
               'components are not split among them). Radial/elliptical patterns: simulation = injected patterns; original = detected '
               'patterns x the calibration factors (the isolation recovers only part of the patterns; the part it misses is still in the '
               'noise of the original, whose share is therefore slightly overestimated). The image is not the sum of independent components '
               '(e.g. the large- and small-scale backgrounds are anticorrelated at large scales): the number under each bar of the upper '
               'panel is the sum of the powers of the components divided by the power of the whole image in the band (1 = no net '
               'correlation among the components).')
        yy = 0.55
        for line_ in _tw.wrap(txt, 52):
            fig.text(0.72, yy, line_, fontsize=7.5, color=ink2)
            yy -= 0.021
        pdf.savefig(fig)

    def _page_component(self, pdf, e):
        fig = Figure(figsize=(11.69, 8.27))
        # note lines at the bottom of the page (wrapped)
        import textwrap
        note_l = []
        for n_ in e.get('note', []):
            note_l += textwrap.wrap(n_, 185) or ['']
        gs = fig.add_gridspec(2, 3, left=0.05, right=0.97, bottom=0.07 + 0.0165 * len(note_l), top=0.88,
                              wspace=0.28, hspace=0.40)
        for i_, l_ in enumerate(note_l):
            fig.text(0.05, 0.036 + 0.0165 * (len(note_l) - 1 - i_), l_, fontsize=6.8)
        fig.text(0.05, 0.955, e['name'], fontsize=14, weight='bold')
        if e['description']:
            # wrapped (long descriptions went beyond the right edge of the page)
            for i_, l_ in enumerate(textwrap.wrap(e['description'], 175)[:2]):
                fig.text(0.05, 0.927 - 0.019 * i_, l_, fontsize=8.5)

        # --- images (common color scale, from the original)
        po, pss = e['prev_o'], e['prev_s']
        fin = np.isfinite(po)
        if np.any(fin):
            vmin, vmax = np.percentile(po[fin], [1, 99.5])
        else:
            vmin, vmax = None, None
        for j, (arr, ttl) in enumerate(((po, 'Original'), (pss, 'Simulated'))):
            ax = fig.add_subplot(gs[0, j])
            im = ax.imshow(arr, origin='lower', cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
            ax.set_title(ttl + ' (same color scale)', fontsize=9)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)

        # --- flux distributions
        ax = fig.add_subplot(gs[0, 2])
        b = e['hist_bins']
        xc = 0.5 * (b[1:] + b[:-1])
        ax.step(xc, e['h_o'], where='mid', color='tab:blue', label='original')
        ax.step(xc, e['h_s'], where='mid', color='tab:red', label='simulated')
        for x_ in e.get('extras', []):
            ax.step(xc, x_['h'], where='mid', color=x_['color'], ls=x_['ls'], lw=1.1, label=x_['label'])
        ax.set_yscale('log')
        try:
            ax.set_xscale('asinh', linear_width=e['hist_lin'])
        except Exception:
            pass
        ax.set_xlabel('flux [original image units]  (asinh scale)', fontsize=8)
        ax.set_ylabel('PDF', fontsize=8)
        ax.set_title('Pixel flux distribution', fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6 if e.get('extras') else 7, loc='upper right')
        so, ss = e['stats_o'], e['stats_s']
        exs = e.get('extras', [])
        ax.text(0.02, 0.98, 'median  %.3g / %.3g\nsigma   %.3g / %.3g\nstd     %.3g / %.3g'
                % (so['median'], ss['median'], so['sigma'], ss['sigma'], so['std'], ss['std'])
                + (('\nflux    %.4g / %.4g\npeak    %.3g / %.3g\nNpix    %d / %d'
                    % (so['flux'], ss['flux'], so['max'], ss['max'], so['npix'], ss['npix']))
                   if e.get('hist_nonzero') else '')
                + '\n(orig / sim)'
                + ''.join('\nstd %s: %.3g' % (x_['tag'], x_['stats']['std']) for x_ in exs),
                transform=ax.transAxes, fontsize=6.5, family='monospace',
                va='top', bbox=dict(facecolor='white', alpha=0.8, lw=0))

        # --- 2D power spectra (common color scale)
        p2o, p2s = e['p2o'], e['p2s']
        fin = np.isfinite(p2o)
        vmin, vmax = np.percentile(p2o[fin], [20, 99.9]) if np.any(fin) else (None, None)
        ny, nx = e['shape']
        for j, (arr, ttl) in enumerate(((p2o, 'Original'), (p2s, 'Simulated'))):
            ax = fig.add_subplot(gs[1, j])
            im = ax.imshow(arr, origin='lower', cmap='magma', vmin=vmin, vmax=vmax,
                           extent=[-0.5, 0.5, -0.5, 0.5], interpolation='nearest')
            ax.set_title(ttl + ': log10 P(kx,ky)', fontsize=9)
            ax.set_xlabel('kx [cyc/pix]', fontsize=7)
            ax.set_ylabel('ky [cyc/pix]', fontsize=7)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)

        # --- 1D power spectrum + ratio
        sub = gs[1, 2].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.05)
        ax = fig.add_subplot(sub[0])
        axr = fig.add_subplot(sub[1], sharex=ax)
        for ps, c, lab in ((e['ps_o'], 'tab:blue', 'original'), (e['ps_s'], 'tab:red', 'simulated')):
            ax.loglog(ps['k'], ps['P'], color=c, lw=1.3, label=lab)
            lo = np.clip(ps['P'] - ps['P_err'], 1e-300, None)
            ax.fill_between(ps['k'], lo, ps['P'] + ps['P_err'], color=c, alpha=0.25, lw=0)
        for x_ in exs:
            ax.loglog(x_['ps']['k'], x_['ps']['P'], color=x_['color'], ls=x_['ls'], lw=1.1, label=x_['label'])
        ax.set_ylabel('P(k)', fontsize=8)
        ax.tick_params(labelsize=7, labelbottom=False)
        ax.legend(fontsize=6 if exs else 7)
        self._add_angular_axis(ax, compact=True)
        axr.semilogx(e['ps_o']['k'], e['ratio'], color='k', lw=1.2, label='simulated / original' if exs else None)
        for x_ in exs:
            axr.semilogx(x_['ps']['k'], x_['ratio'], color=x_['color'], ls=x_['ls'], lw=1.1, label=x_['ratio_label'] or None)
        if exs:
            axr.legend(fontsize=5.5, loc='lower left')
        axr.axhline(1, color='tab:blue', lw=0.8)
        axr.axhspan(0.8, 1.25, color='0.9', zorder=0)
        axr.set_yscale('log')
        r = np.concatenate([e['ratio']] + [x_['ratio'] for x_ in exs])
        r = r[np.isfinite(r) & (r > 0)]
        if r.size:
            axr.set_ylim(max(0.05, min(0.5, r.min() / 1.3)), min(20., max(2., r.max() * 1.3)))
        axr.set_ylabel('sim/orig', fontsize=8)
        axr.set_xlabel('k [cycles/pixel]   (dashed: beam FWHM)', fontsize=8)
        axr.tick_params(labelsize=7)
        for a in (ax, axr):
            self._mark_beam(a, label=(a is ax), fontsize=6)
            a.grid(alpha=0.3, which='both')
        txt = '   '.join(['%s: %.2f' % (l, v) for l, v in e['scale_metrics']])
        fig.text(0.05, 0.015, 'P_sim/P_orig  ' + txt, fontsize=8, family='monospace')
        pdf.savefig(fig)

    # --------------------------------------------------------------
    def write(self, pdf_filename, txt_filename=None, title_info=()):
        if not self.enabled:
            return
        if len(self.entries) == 0:
            print(' [PS report] nothing to write')
            return
        ordered = sorted(self.entries, key=lambda e: e['priority'])  # stable sort
        try:
            with PdfPages(pdf_filename) as pdf:
                self._page_summary(pdf, list(title_info), ordered)
                self._page_overview(pdf, ordered)
                try:
                    self._page_shares(pdf, ordered)     #
                except Exception as err_:
                    print(' [PS report] WARNING: page of the component shares skipped (' + repr(err_) + ')')
                for e in ordered:
                    self._page_component(pdf, e)
                d = pdf.infodict()
                d['Title'] = 'NOISEMPIRE power spectrum report'
            print(' [PS report] PDF written: ' + pdf_filename)
        except Exception as err:
            print(' [PS report] WARNING: PDF not written (' + repr(err) + ')')

        if txt_filename is not None:
            try:
                cols = [self._k, ordered[0]['ps_o']['Nmodes']]
                names = ['k[cyc/pix]', 'Nmodes']
                for i, e in enumerate(ordered):
                    cols += [e['ps_o']['P'], e['ps_s']['P']]
                    names += ['C%d_orig' % (i + 1), 'C%d_sim' % (i + 1)]
                    # further curves of the page (e.g. radial/elliptical patterns: detected x
                    # factors, re-isolated in the simulation)
                    for x_ in e.get('extras', []):
                        cols += [x_['ps']['P']]
                        names += ['C%d_%s' % (i + 1, x_['tag'])]
                hdr = 'NOISEMPIRE 1D power spectra (azimuthal average, flux^2 per mode)\n'
                # shares of the power of the components per scale band (page after the overview)
                try:
                    sh_ = self._component_shares(ordered)
                except Exception:
                    sh_ = None
                if sh_ is not None:
                    hdr += 'share of the power of each component per scale band (%s), original | simulated:\n' % ' / '.join(sh_['bands'])
                    for side_, lab_s in (('orig', 'original'), ('sim', 'simulated')):
                        S_ = sh_[side_].sum(axis=1)
                        for ic_, (lab_c, _) in enumerate(sh_['comps']):
                            hdr += '   %-9s %-32s %s\n' % (lab_s, lab_c, ' '.join('%6.3f' % (v_ / s_ if s_ > 0 else np.nan) for v_, s_ in zip(sh_[side_][:, ic_], S_)))
                        tt_ = sh_['tot_o' if side_ == 'orig' else 'tot_s']
                        if tt_ is not None:
                            hdr += '   %-9s %-32s %s\n' % (lab_s, 'sum of components / image', ' '.join('%6.3f' % (s_ / t_ if t_ > 0 else np.nan) for s_, t_ in zip(S_, tt_)))
                for i, e in enumerate(ordered):
                    hdr += 'C%d = %s\n' % (i + 1, e['name'])
                    for x_ in e.get('extras', []):
                        hdr += '   C%d_%s = %s\n' % (i + 1, x_['tag'], x_['label'])
                    for n_ in e.get('note', []):
                        hdr += '   note: %s\n' % n_
                hdr += ' '.join(names)
                np.savetxt(txt_filename, np.column_stack(cols), header=hdr, fmt='%.6e')
                print(' [PS report] table written: ' + txt_filename)
            except Exception as err:
                print(' [PS report] WARNING: table not written (' + repr(err) + ')')


def limit_power_spectrum(img_in, ref_in, valid, smooth_modes=3.0, taper_pix=0., min_gain=1e-3,
                         label=''):
    """
    "Spectral ceiling": attenuates the Fourier modes of img_in whose (smoothed)
    2D power exceeds that of ref_in, leaving all the other modes untouched:
        T(kx,ky) = min( 1, sqrt( P_ref_smooth / P_img_smooth ) )
    Used on the source-free image (sources replaced by patches): removing the
    sources can only remove power, so at no scale the source-free image should
    have more power than the original image. Power in excess (e.g. at the
    smallest scales, created by the edges of the holes/patches) is an artefact.
    The reference is the original image itself (no mask -> no spectral leakage).
    Pixels outside 'valid' are returned unchanged.
    """
    img = np.array(img_in, dtype=float)
    ref = np.array(ref_in, dtype=float)
    valid = valid & np.isfinite(img) & np.isfinite(ref)
    if np.sum(valid) < 16:
        return img
    window = _apodization_window(valid, taper_pix)
    sw = np.sum(window)

    def _ps2d(a):
        m = np.sum(np.where(valid, a, 0.) * window) / sw
        return np.abs(np.fft.fft2(np.where(valid, a - m, 0.) * window)) ** 2

    P_ref = gaussian_filter(_ps2d(ref), smooth_modes, mode='wrap')
    P_img = gaussian_filter(_ps2d(img), smooth_modes, mode='wrap')
    tiny = 1e-30 * np.max(P_ref) if np.max(P_ref) > 0 else 1e-300
    T = np.clip(np.sqrt((P_ref + tiny) / (P_img + tiny)), min_gain, 1.)
    T[0, 0] = 1.
    m = np.mean(img[valid])
    out = np.real(np.fft.ifft2(np.fft.fft2(np.where(valid, img - m, 0.)) * T)) + m
    img[valid] = out[valid]
    frac = np.sum(T < 0.99) / T.size
    print(' [PS ceiling] %s: %.1f%% of the Fourier modes attenuated (min gain %.3g)' % (label, 100 * frac, np.min(T)))
    return img


def match_power_spectrum(sim_in, ref_in, valid, n_iter=5, smooth_modes=3.0, taper_pix=0.,
                         max_gain=30., end_with_filter=False, label=''):
    """
    Power-spectrum matching of a simulated component to the corresponding
    original component (IAAFT-like scheme, Schreiber & Schmitz 1996):

      repeat n_iter times:
       1) T(kx,ky) = sqrt( P_ref_smooth(kx,ky) / P_sim_smooth(kx,ky) )
          (2D power spectra smoothed with a Gaussian of 'smooth_modes'
           Fourier modes, so that only the expected shape of the power
           spectrum - including its anisotropy - is imposed, and not the
           mode-by-mode amplitudes of the original realization);
       2) sim <- IFFT( FFT(sim) * T )   (phases of the simulation are kept);
       3) sim <- rank-order remapping onto the pixel values of the reference
          (the flux distribution of the reference is restored exactly).

    sim_in, ref_in : 2D arrays (same shape)
    valid          : boolean map of the pixels to be used/modified
                     (pixels outside 'valid' are returned unchanged)
    max_gain       : maximum amplitude gain (and 1/max_gain minimum) of T
    end_with_filter: if True, after the iterations a last filtering step is applied
                     and the flux distribution is restored only with a linear
                     rescaling (median and (p84-p16)/2 of the reference). Useful for
                     very smooth fields (backgrounds), where the non-linear rank
                     remapping re-creates power at small scales.
    log_smooth     : if True the 2D spectra are smoothed in log(P) (geometric
                     mean): for steep spectra (backgrounds) this avoids that the
                     power at low k "leaks" to high k through the smoothing.
    Returns the corrected simulated array.
    """
    sim = np.array(sim_in, dtype=float)
    ref = np.array(ref_in, dtype=float)
    valid = valid & np.isfinite(sim) & np.isfinite(ref)
    nv = int(np.sum(valid))
    if nv < 16:
        return sim
    ref_sorted = np.sort(ref[valid])
    window = _apodization_window(valid, taper_pix)
    sw = np.sum(window)

    def _ps2d(img):
        m = np.sum(np.where(valid, img, 0.) * window) / sw
        d = np.where(valid, img - m, 0.) * window
        return np.abs(np.fft.fft2(d)) ** 2

    def _smooth(P):
        # FFT grid is periodic -> wrap
        return gaussian_filter(P, smooth_modes, mode='wrap')

    def _rms_dex(P1, P2):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.log10(P1 / P2)
        r = r[np.isfinite(r)]
        return np.sqrt(np.mean(r ** 2)) if r.size else np.nan

    P_ref = _smooth(_ps2d(ref))
    tiny = 1e-30 * np.max(P_ref) if np.max(P_ref) > 0 else 1e-300
    x = np.copy(sim)
    for it in range(n_iter):
        P_sim = _smooth(_ps2d(x))
        if it == 0:
            dex0 = _rms_dex(P_sim, P_ref)
        T = np.sqrt((P_ref + tiny) / (P_sim + tiny))
        T = np.clip(T, 1. / max_gain, max_gain)
        T[0, 0] = 1.
        m = np.mean(x[valid])
        d = np.where(valid, x - m, 0.)
        y = np.real(np.fft.ifft2(np.fft.fft2(d) * T)) + m
        # rank-order remapping onto the reference values
        out = np.empty(nv)
        out[np.argsort(y[valid], kind='stable')] = ref_sorted
        x[valid] = out
    if end_with_filter:
        P_sim = _smooth(_ps2d(x))
        T = np.clip(np.sqrt((P_ref + tiny) / (P_sim + tiny)), 1. / max_gain, max_gain)
        T[0, 0] = 1.
        m = np.mean(x[valid])
        y = np.real(np.fft.ifft2(np.fft.fft2(np.where(valid, x - m, 0.)) * T))
        py = np.percentile(y[valid], [16, 50, 84])
        pr = np.percentile(ref[valid], [16, 50, 84])
        if py[2] > py[0]:
            x[valid] = (y[valid] - py[1]) * (pr[2] - pr[0]) / (py[2] - py[0]) + pr[1]
    dex1 = _rms_dex(_smooth(_ps2d(x)), P_ref)
    print(' [PS match] %s: rms|log10(P_sim/P_orig)| (2D, smoothed) %.3f -> %.3f dex after %d iterations'
          % (label, dex0, dex1, n_iter))
    return x


def match_power_spectrum_1d(sim_in, ref_in, valid, taper_pix=0., n_iter=3, label=''):
    """
    Isotropic correction of the azimuthally averaged (1D) power spectrum of a
    simulated image to that of the reference image, used after match_power_spectrum().
    The 2D matching smooths the spectra over a few Fourier modes: near k=0 (few modes) this
    mixes the lowest k with higher k, so that a deep minimum of the original spectrum at the
    largest scales (e.g. bck1 and bck2 cancelling each other) cannot be reproduced.
    Here, n_iter times:
      T(|k|) = sqrt(P1D_ref/P1D_sim) in the logarithmic |k| bins of compute_power_spectrum()
               (>= 1 mode spacing wide), log-interpolated in |k|;
      sim <- IFFT(FFT(sim) * T(|k|))   (isotropic: the anisotropy imposed by the 2D
               matching and the phases are kept);
      linear rescaling to the median and (p84-p16)/2 of the reference.
    Spectra measured on the 'valid' pixels with the apodization window of the PS report.
    Pixels outside 'valid' are returned unchanged.
    """
    x = np.array(sim_in, dtype=float)
    ref = np.array(ref_in, dtype=float)
    valid = valid & np.isfinite(x) & np.isfinite(ref)
    if np.sum(valid) < 16:
        return x
    window = _apodization_window(valid, taper_pix)
    p_ref = compute_power_spectrum(ref, valid, window)
    k = p_ref['k']
    ny, nx = x.shape
    K = np.hypot(*np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny)))
    logK = np.log(np.maximum(K, 1e-9))
    pr = np.percentile(ref[valid], [16, 50, 84])

    def _dev(P):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.log10(P / p_ref['P'])
        r = r[np.isfinite(r)]
        return np.sqrt(np.mean(r ** 2)) if r.size else np.nan

    dex0 = None
    for it in range(n_iter):
        p_sim = compute_power_spectrum(x, valid, window)
        if dex0 is None:
            dex0 = _dev(p_sim['P'])
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.sqrt(p_ref['P'] / p_sim['P'])
        ok = np.isfinite(r) & (r > 0)
        if np.sum(ok) < 2:
            break
        T = np.exp(np.interp(logK, np.log(k[ok]), np.log(r[ok])))
        T[0, 0] = 1.
        m = np.mean(x[valid])
        y = np.real(np.fft.ifft2(np.fft.fft2(np.where(valid, x - m, 0.)) * T))
        py = np.percentile(y[valid], [16, 50, 84])
        if py[2] > py[0]:
            x[valid] = (y[valid] - py[1]) * (pr[2] - pr[0]) / (py[2] - py[0]) + pr[1]
    if dex0 is not None:
        print(' [PS match 1D] %s: rms|log10(P_sim/P_orig)| (1D) %.3f -> %.3f dex after %d iterations'
              % (label, dex0, _dev(compute_power_spectrum(x, valid, window)['P']), n_iter))
    return x


def src_bowl_profiles(bkg, valid, src_map, sigma, fwhm, thr=1., dil=6, d_edges_fwhm=(0., .5, 1., 1.5, 2., 3., 4., 6.),
                      peak_edges=(0., 10., 30., 100., 300., np.inf), excl=None, stat='median'):
    """
    Mean profile of a source-free (background) image around the
    sources, as a function of the distance from the edge of the source footprints and of the
    source peak: the 'bowls' (negative depressions around the sources of interferometric images,
    or left by the background subtraction of IR images).
    footprints: pixels where src_map > thr x sigma, dilated by dil pixels (dil=6: the area
    replaced/blended by the patches of the removed sources, see fill_image_holes()); one source
    per connected footprint, peak = max of src_map in it / sigma. Each background pixel is
    assigned to the NEAREST footprint; rings of distance d_edges_fwhm x fwhm; level relative to
    the median of the pixels farther than the last ring from all the sources. Every source has
    the same weight (mean over the sources of its ring means). excl: pixels not to be used.
    Returns dict(prof, err [sigma units, (n_peak_bins, n_rings)], nsrc, ring edges [pix], and the
    maps footprint, dist (distance from the nearest footprint), near_bin (peak bin of it)).
    """
    from scipy.ndimage import maximum as _ndi_max
    src = np.where(valid & np.isfinite(src_map), src_map, 0.)
    F = binary_dilation(src > thr * sigma, iterations=dil) & valid
    lab, n = ndi_label(F)
    if n == 0:
        return None
    pk = np.asarray(_ndi_max(src, lab, index=np.arange(1, n + 1)), dtype=float) / sigma
    dist, ind = distance_transform_edt(~F, return_indices=True)
    near = lab[ind[0], ind[1]]
    d_edges = np.asarray(d_edges_fwhm, dtype=float) * fwhm
    nr = len(d_edges) - 1
    use = valid & ~F & np.isfinite(bkg)
    if excl is not None:
        use &= ~excl
    far = use & (dist > d_edges[-1])
    ref = np.median(bkg[far]) if np.sum(far) > 100 else np.median(bkg[use])
    r_idx = np.digitize(dist, d_edges) - 1
    ok = use & (r_idx >= 0) & (r_idx < nr) & (near > 0)
    key = (near[ok] - 1) * nr + r_idx[ok]
    ssum = np.bincount(key, weights=bkg[ok] - ref, minlength=n * nr).reshape(n, nr)
    cnt = np.bincount(key, minlength=n * nr).reshape(n, nr)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    b_src = np.digitize(pk, peak_edges) - 1
    nb = len(peak_edges) - 1
    prof = np.full((nb, nr), np.nan)
    err = np.full((nb, nr), np.nan)
    nsrc = np.zeros(nb, dtype=int)
    for b in range(nb):
        sel = b_src == b
        nsrc[b] = int(np.sum(sel))
        if nsrc[b] == 0:
            continue
        mm = m[sel]
        c_ = np.sum(np.isfinite(mm), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            if stat == 'median':
                # robust: median over the sources, error from the MAD (x1.253 for the median)
                prof[b] = np.nanmedian(mm, axis=0)
                err[b] = 1.253 * 1.4826 * np.nanmedian(np.abs(mm - prof[b]), axis=0) / np.sqrt(np.maximum(c_, 1))
            else:
                prof[b] = np.nanmean(mm, axis=0)
                err[b] = np.nanstd(mm, axis=0) / np.sqrt(np.maximum(c_, 1))
    near_bin = np.where(near > 0, b_src[np.clip(near - 1, 0, n - 1)], -1)
    return dict(prof=prof / sigma, err=err / sigma, nsrc=nsrc, d_edges=d_edges, footprint=F, dist=dist, near_bin=near_bin)


def src_bowl_correction(orig_bkg, orig_srcs, sim_bkg, sim_srcs, valid, sigma, fwhm, n_min=10, s_lo=2., s_hi=3., d_max_fwhm=3., **kw):
    """
    Correction of the bowls around the injected sources: the mean
    profiles of the background around the sources are measured, with the same procedure
    (src_bowl_profiles()), in the original image (source-free image around the removed sources;
    the pixels of the patches are excluded) and in the simulation (final image minus the source
    models, around the injected sources); the difference (original - simulation, per peak bin
    and ring) is added around each injected source (assigned to the nearest one; inside the
    footprint: the value of the first ring; linear interpolation between the ring centres, 0 at
    the last edge). Bins with < n_min sources on either side are not corrected; each ring is
    weighted by its significance (0 below s_lo x the error of the difference, 1 above s_hi);
    rings beyond d_max_fwhm are not corrected (the bowls are within ~2-3 FWHM; farther, the
    profiles follow the environment of the sources). Profiles: medians over the sources.
    Null test (original sources split at random in two halves, no real difference): with
    n_min=5, 1-2 sigma and means, 29-57% of the rings were 'corrected' (rms 0.06-0.14 sigma);
    with medians, n_min=10, 2-3 sigma, d <= 4 FWHM: 4-9% (21% in the crowded MKAT_A field),
    rms 0.01-0.06 sigma; the real bowls (e.g. -0.4 sigma, MKAT region) are well above.
    The correction map is smoothed over one beam (jumps where sources of different peak bins meet).
    Returns the correction map (zeros if nothing is corrected) and a list of log lines.
    """
    excl = binary_dilation(np.where(valid & np.isfinite(orig_srcs), orig_srcs, 0.) != 0, iterations=kw.get('dil', 6))
    po = src_bowl_profiles(orig_bkg, valid, orig_srcs, sigma, fwhm, excl=None, **kw)
    if po is not None:
        po = src_bowl_profiles(orig_bkg, valid, orig_srcs, sigma, fwhm, excl=excl & ~po['footprint'], **kw)
    ps = src_bowl_profiles(sim_bkg, valid, sim_srcs, sigma, fwhm, **kw)
    corr = np.zeros(np.shape(sim_bkg))
    lines = []
    if po is None or ps is None:
        return corr, lines
    d_edges = ps['d_edges']
    rc = 0.5 * (d_edges[:-1] + d_edges[1:])
    pe = kw.get('peak_edges', (0., 10., 30., 100., 300., np.inf))
    for b in range(len(po['nsrc'])):
        if po['nsrc'][b] < n_min or ps['nsrc'][b] < n_min:
            if po['nsrc'][b] or ps['nsrc'][b]:
                lines.append('peak %g-%g sigma: %d original / %d simulated sources (< %d): not corrected' % (pe[b], pe[b + 1], po['nsrc'][b], ps['nsrc'][b], n_min))
            continue
        dlt = po['prof'][b] - ps['prof'][b]
        e = np.sqrt(po['err'][b] ** 2 + ps['err'][b] ** 2)
        w = np.clip((np.abs(dlt) / np.where(e > 0, e, np.inf) - s_lo) / max(s_hi - s_lo, 1e-6), 0., 1.)
        w[rc > d_max_fwhm * fwhm] = 0.
        dlt = np.where(np.isfinite(dlt), dlt * w, 0.)
        msk = valid & (ps['near_bin'] == b)
        corr[msk] = sigma * np.interp(ps['dist'][msk], np.r_[0., rc, d_edges[-1]], np.r_[dlt[0], dlt, 0.])
        lines.append('peak %g-%g sigma (%d original, %d simulated sources): original %s | simulation %s | added %s'
                     % (pe[b], pe[b + 1], po['nsrc'][b], ps['nsrc'][b], ' '.join('%+.2f' % v for v in po['prof'][b]),
                        ' '.join('%+.2f' % v for v in ps['prof'][b]), ' '.join('%+.2f' % v for v in dlt)))
    if np.any(corr):
        # smoothing over one beam (Gaussian of FWHM = fwhm, normalized on the valid pixels): the
        # nearest-source assignment makes the map jump where sources of different peak bins meet
        # (spurious sub-beam power: MKAT region x3 -> x11 at < 1 beam); the bowls are broader
        sg = fwhm / 2.3548
        vf = valid.astype(float)
        corr = np.where(valid, gaussian_filter(corr * vf, sg) / np.maximum(gaussian_filter(vf, sg), 1e-6), 0.)
    return corr, lines


def correlate_with_partner(sim_in, partner_in, ref_in, ref_partner_in, valid, smooth_modes=3.0,
                           taper_pix=0., max_corr=0.99, k_max=None, label=''):
    """
    Impose on a simulated component the same scale-by-scale correlation with a
    'partner' component that is observed between the two original components.

    Why: the components isolated from the original image are not independent.
    For example, the small-scale background (bck2) is measured on the image
    after subtraction of the large-scale background (bck1): wherever bck1
    contains structures that are not in the image, bck2 contains the same
    structures with opposite sign, and they cancel out in bck1+bck2
    (typical correlation coefficient -0.7/-0.8 at scales > ~10 beams).
    If the two components are simulated independently, their powers add up
    instead of cancelling, and the simulated total background has several
    times the power of the original one at those scales.

    Method (joint Gaussian field, Fourier domain):
      rho(k) = Re<F_ref F_refp*> / sqrt(P_ref P_refp)          (original components)
      sim_new = IFFT[ rho(k) sqrt(P_sim/P_partner) FFT(partner)
                      + sqrt(1-rho(k)^2) FFT(sim) ]
    All spectra are 2D, smoothed with a Gaussian of 'smooth_modes' Fourier
    modes, and measured on the 'valid' pixels with the apodization window used
    in the PS report. If sim and partner are independent, sim_new has the
    same power spectrum as sim (rho^2 P_sim + (1-rho^2) P_sim), and its cross
    spectrum with the partner is rho sqrt(P_sim P_partner), as in the original.
    The flux distribution is then restored with a linear rescaling (median and
    (p84-p16)/2 of the input simulation).

    sim_in        : simulated component to be modified
    partner_in    : component it must be correlated with (simulated or original)
    ref_in        : original component corresponding to sim_in
    ref_partner_in: original component corresponding to partner_in
    valid         : boolean map of the pixels to be used/modified
                    (pixels outside 'valid' are returned unchanged)
    k_max         : if set, no correlation is imposed at |k| > k_max [cycles/pixel]
                    (e.g. 1/FWHM for the sources: below the beam scale the original source map
                    is a segmentation map with sharp edges, its correlation coefficient is
                    meaningless, and H*FFT(partner) injected spurious sub-beam power: MKAT
                    final image x4-x15 at k>0.25)
    pad_partner   : if True, the term proportional to the partner,
                    H*FFT(partner), is applied as a LINEAR convolution (fft_filter_linear(): zero
                    padding, same filter H): a partner cut by a border of the image (radial/elliptical
                    patterns of a simulated source near the border) does not re-enter from the
                    opposite side. The term of the simulation itself is circular.
    Returns the corrected simulated array.
    """
    sim = np.array(sim_in, dtype=float)
    par = np.array(partner_in, dtype=float)
    ref = np.array(ref_in, dtype=float)
    rfp = np.array(ref_partner_in, dtype=float)
    valid = valid & np.isfinite(sim) & np.isfinite(par) & np.isfinite(ref) & np.isfinite(rfp)
    if np.sum(valid) < 16:
        return sim
    window = _apodization_window(valid, taper_pix)
    sw = np.sum(window)

    def _fft_w(img):  # windowed FFT (spectra estimation)
        m = np.sum(np.where(valid, img, 0.) * window) / sw
        return np.fft.fft2(np.where(valid, img - m, 0.) * window)

    def _fft_d(img):  # plain FFT of the valid pixels (filtering)
        return np.fft.fft2(np.where(valid, img - np.mean(img[valid]), 0.))

    sm = lambda P: gaussian_filter(P, smooth_modes, mode='wrap')
    F1, F2 = _fft_w(ref), _fft_w(rfp)
    P1, P2 = sm(np.abs(F1) ** 2), sm(np.abs(F2) ** 2)
    C12 = sm(np.real(F1 * np.conj(F2)))
    tiny = 1e-30 * max(np.max(P1), np.max(P2), 1e-300)
    rho = np.clip(C12 / np.sqrt(P1 * P2 + tiny), -max_corr, max_corr)
    rho[0, 0] = 0.

    Gs, Gp = _fft_w(sim), _fft_w(par)
    Ps, Pp = sm(np.abs(Gs) ** 2), sm(np.abs(Gp) ** 2)
    # No correlation imposed on the Fourier modes where one of the components has a
    # negligible power (< 1e-10 of its maximum: numerical round-off, e.g. sources convolved
    # with the beam at k > ~0.3 cyc/pix): there rho is meaningless and H=rho*sqrt(Ps/Pp)
    # would amplify the round-off noise of the partner.
    rel = 1e-10
    negligible = ((P1 < rel * np.max(P1)) | (P2 < rel * np.max(P2)) |
                  (Ps < rel * np.max(Ps)) | (Pp < rel * np.max(Pp)))
    rho[negligible] = 0.
    if k_max is not None:
        _ny, _nx = sim.shape
        rho[np.hypot(np.fft.fftfreq(_ny)[:, None], np.fft.fftfreq(_nx)[None, :]) > k_max] = 0.
    H = rho * np.sqrt((Ps + tiny) / (Pp + tiny))
    y = np.real(np.fft.ifft2(H * _fft_d(par) + np.sqrt(1. - rho ** 2) * _fft_d(sim)))

    ps = np.percentile(sim[valid], [16, 50, 84])
    py = np.percentile(y[valid], [16, 50, 84])
    out = np.copy(sim)
    if py[2] > py[0]:
        out[valid] = (y[valid] - py[1]) * (ps[2] - ps[0]) / (py[2] - py[0]) + ps[1]

    # Diagnostics in k bands [cycles/pixel]: original correlation coefficient and
    # P(sim+partner)/P(ref+ref_partner) before -> after the correction
    ny, nx = sim.shape
    kk = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :])
    bands = [(a, b) for a, b in [(0., 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.71)]
             if np.any((kk >= a) & (kk < b) & (kk > 0))]
    P_ref_sum = np.abs(_fft_w(ref + rfp)) ** 2
    P_old_sum = np.abs(_fft_w(sim + par)) ** 2
    P_new_sum = np.abs(_fft_w(out + par)) ** 2
    txt_r, txt_p = [], []
    for a, b in bands:
        s = (kk >= a) & (kk < b) & (kk > 0)
        txt_r.append('k=%g-%g:%+.2f' % (a, b, np.mean(rho[s])))
        txt_p.append('k=%g-%g:%.2f->%.2f' % (a, b, np.sum(P_old_sum[s]) / np.sum(P_ref_sum[s]),
                                              np.sum(P_new_sum[s]) / np.sum(P_ref_sum[s])))
    print(' [Correlation] %s: original correlation coefficient %s' % (label, ' '.join(txt_r)))
    print(' [Correlation] %s: P_sum_sim/P_sum_orig %s' % (label, ' '.join(txt_p)))
    return out


def compute_bck1_ls(np_file, bck_file, filter_name, pix_scale, FWHM_PIX_x, FWHM_PIX_y, BACK_SIZE_LS, BACK_FILTERSIZE, bkg_weight_kw,
                    data, Masked_P_data, Mask_P_val, outside_SCI_A, PSF_img, LS_BCK_TH_P, SHOW_PLOT=False):
    """Large-scale background (bck1) of the image in the file np_file. SEP background (meshes BACK_SIZE_LS,
    filter BACK_FILTERSIZE, weight map in bkg_weight_kw); values above / below LS_BCK_TH_P x sigma cut (the positive ones
    are source residuals, returned in data_source_res1) and the holes filled with smooth patches; bad pixels inside the
    scientific area replaced by the average of their neighbours; convolution with the PSF and renormalization to the
    median and sigma before the convolution. Written to bck_file. data: image used as template of data_source_res1.
    Returns (data_bck1, header_bck1, data_source_res1, data_bck1_99)."""
    # Run SExtractor here
    run_sex1(np_file, bck_file, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="BACKGROUND", **bkg_weight_kw)

    #°°°°°°°°°°°°°°°°°°°°°°°°
    # Background map clean-up
    #°°°°°°°°°°°°°°°°°°°°°°°°
    # In this section:
    # - cut extreme values in the background map (above +2 sigma and below -3 sigma)
    # - replace holes with patches
    # - remove high frequency noise generated in the previous steps

    data_bck1, header_bck1 = read_fits_image(bck_file)
    wcs_bck1=WCS(header_bck1)
    # Set non valid values to 0:
    data_bck1[Masked_P_data==Mask_P_val]=0 #Mask_P_val
    data_source_res1=np.copy(data)
    data_source_res1[:]=0.

    # cut everything in the Background image above LS_BCK_TH_P times sigma (percentile). These things should be mostly source residuals
    # NOTE: we are not cutting the x-percentile corresponding to LS_BCK_TH_P sigma, but we compute 1 (positive) sigma from the percentiles and then we remove everything is above LS_BCK_TH_P x sigma. This is a different operation. In fact, maybe none of the pixels are removed!
    TH_BK_LS=LS_BCK_TH_P*(np.percentile(data_bck1[data_bck1!=0],[84])-np.median(data_bck1[data_bck1!=0])) + np.median(data_bck1[data_bck1!=0])# This is LS_BCK_TH_P times sigma one (positive) above the average
    # Set map of the residuals to values of the pixels identified as excess
    data_source_res1[data_bck1>TH_BK_LS]=data_bck1[data_bck1>TH_BK_LS]
    # Set bck map to zero in the same pixels
    data_bck1[data_bck1>TH_BK_LS]=0.#np.median(data_bck1[data_bck1<TH_BK_LS])
    # Now, same thing on the negative side: cut everything below minus 5 sigma (bad background computation usually around sources):
    TH_BK_LS_=np.median(data_bck1[data_bck1!=0]) - LS_BCK_TH_P*(np.median(data_bck1[data_bck1!=0])-np.percentile(data_bck1[data_bck1!=0],[0.16]))
    data_bck1[data_bck1<TH_BK_LS_]=0.#np.median(data_bck1[data_bck1<TH_BK_LS])

    # Replace holes with patches as if they were normal sources in the scientific image (and not "hot spots in the background image)
    #---------------------------------------------------------------
    # Set problematic pixels (which position is found in the original map) of the image with no sources to -99.
    data_bck1=np.copy(data_bck1) # bck img without sources residuals
    data_bck1[Masked_P_data==Mask_P_val]=Mask_P_val # Mask problematic pixels that should not be modified during the process
    n_max_iter=10
    for tt in range(n_max_iter):
        mask = np.zeros_like(data_bck1) # Create a binary mask indicating regions to fill
        mask[data_bck1 == 0] = 1 #  zero values in the image (i.e., only the sources) will be filled

        # Use smoothing to fill the "holes" in the background (no high frequency patterns as it is the background...)
        data_bck1=fill_image_holes(data_bck1, mask, patch_scale=2.0,n_pix_contour=round(BACK_SIZE_LS/2.), ob_val=Mask_P_val , method=2, smooth_patch=True, smooth_scale=round(BACK_SIZE_LS/4.))


        if np.size(mask[mask==1])==0 : break
    #---------------------------------------------------------------

    # Identify bad pixels inside the scientific area and replace them with reasonable values
    # before smoothing the bck image. This is to prevent smoothing the bad pixel values too.
    # To make the replacemente process faster, we must ignore the pixels outside tyhe scientific area.
    # "outside_SCI_A" is the mask identifying these pixels located outside the scientific area.
    data_bck1[outside_SCI_A]=0 # Set pixels outside scientific area to 0, so that "replace_with_neighbor_average" will not run on them.
    # Replace bad pixels located INSIDE the scientific area:
    data_bck1=replace_with_neighbor_average(data_bck1, Mask_P_val)
    #----------------------------------------------------------------------------


    #°°°°°°°°°°°°°°°°°°°°°°°°
    # Background map clean-up - END
    #°°°°°°°°°°°°°°°°°°°°°°°°

    ##################################################


    ###################################################
    # CONVOLVE LARGE SCALE (LS) BACKGROUND with PSF stamp
    ###################################################
    # Large scale background is convolved with PSF to improve the 
    # "boxy" shape of the background computed by SExtractor and make it
    # more "natural" i.e., similar to the original background pattern. 
    # Convolve bck and PSF (mode=same to obtain the same image size)
    # -----------------------------------------------------------------
    # Compute relevant quantities excluding non valid values (borders or other)
    med_bck1_orig=np.median(data_bck1[Masked_P_data!=Mask_P_val]) # median bck value (for successive re-normalization)
    sigma_bck1_orig=np.std(data_bck1[Masked_P_data!=Mask_P_val])  # sigma of bck (for successive re-normalization)
    # -----------------------------------------------------------------
    data_bck1_orig=np.copy(data_bck1)  # save original SExtractor bck to another array
    # -----------------------------------------------------------------
    # Convolve large scale BCK with PSF
    data_bck1 = scipy.signal.convolve2d(data_bck1,PSF_img,mode='same',boundary='wrap')
    # re-Set non valid values to 0
    data_bck1[Masked_P_data==Mask_P_val]=0 #Mask_P_val
    #-------------------------------------------------------------
    if SHOW_PLOT==True:
        plt.imshow(data_bck1, cmap='gray')
        plt.title("Large scale background")
        # invert the y-axis (to make it consistent with visualization in ds9)
        plt.gca().invert_yaxis()
        plt.show()
    #-------------------------------------------------------------
    # re-normalize convolved BCK to its original Flux distribution. Relevant quantities computed only on valid pixels.
    data_bck1 = ( ( (data_bck1-np.median(data_bck1[Masked_P_data!=Mask_P_val])) / np.std(data_bck1[Masked_P_data!=Mask_P_val]) )*sigma_bck1_orig ) + med_bck1_orig
    #-------------------------------------------------------------
    # Cut background image borders as in the original image
    #-------------------------------------------------------------
    # re-Set non valid values to 0
    data_bck1[Masked_P_data==Mask_P_val]=0 #Mask_P_val
    #-------------------------------------------------------------

    # CHECK: PLOT BCK DISTRIBUTIONS BEFORE AND AFTER PSF CONVOLUTION

    if SHOW_PLOT==True:
        perc_min=2.5
        perc_max=97.5
        # get histogram of original background distribution (only valid values considered)
        xhist_bck1_orig, yhist_bck1_orig, bin_width_bck1_orig, minmax_hs_bck1_orig= get_histogram(data_bck1_orig[Masked_P_data!=Mask_P_val],perc_min,perc_max,exclude_val=None) #exclude_val=None becasue we are already masking the input using [Masked_P_data!=Mask_P_val]
        # get histogram of the PSF_convolved background distribution (only valid values considered)
        xhist_bck1, yhist_bck1, bin_width_bck1, minmax_hs_bck1 = get_histogram(data_bck1[Masked_P_data!=Mask_P_val],perc_min,perc_max,exclude_val=None)#exclude_val=None becasue we are already masking the input using [Masked_P_data!=Mask_P_val]
        # Plot - histogram of the original background image
        plt.plot(xhist_bck1_orig,yhist_bck1_orig,color='blue', label='Bck from SExtractor')
        # Plot - histogram of the PSF-convolverd background image
        plt.plot(xhist_bck1,yhist_bck1,color='red', label='Bck from SExtractor convolved with PSF')
        plt.title("Large scale background Flux distribution")
        plt.ylabel("Number of  pixels")
        plt.xlabel("Flux [original image units]")
        plt.legend()
        plt.show()
    #-------------------------------------------------------------

    #-------------------------------------------------------------
    # Compute a new version of bck1 with non valid numbers and pixels out of borders set to -99
    # This version WILL NOT BE SAVED
    data_bck1_99=np.copy(data_bck1)
    data_bck1_99[Masked_P_data==Mask_P_val]=Mask_P_val

    #-------------------------------------------------------------
    # Overwrite modified LS background image to a file
    fits.writeto(bck_file, data_bck1, header_bck1, overwrite=True)
    return data_bck1, header_bck1, data_source_res1, data_bck1_99


def main():


    # --------------------------/
    # -------------------------/
    # PARAMETERS              |
    # -------------------------\
    # --------------------------\

    Prog_Descript_Text='''
-------------------------------------------------
 Run noisempire.py using the following syntax:
-------------------------------------------------
 Configuration 1
 All the parameters are specified in the configuration file:
 $ python noisempire.py config_file.txt
-------------------------------------------------
 Configuration 2
 Some parameters are specified in the configuration file, 
 while others are specified in the command line. Example:
 $ python noisempire.py config_file.txt --INPUT_IMAGE=input_image.fits --REAL_SKY_IMAGE=real_sky.fits --DEBUG=False
-------------------------------------------------
    '''

    parser = argparse.ArgumentParser(description=Prog_Descript_Text, formatter_class=argparse.RawTextHelpFormatter)

    # POSITIONAL ARGUMENTS
    parser.add_argument('CONFIG_FILE', help='Configuration file /path/name')
    # OPTIONAL ARGUMENTS
    parser.add_argument('--INPUT_IMAGE',    help='Input image (/path/name)')
    parser.add_argument('--WORKDIR',        help='Working directory. Simulated images, temporary files \n and other stuff is put here (/path/dirname) ')
    parser.add_argument('--SHOW_PLOT',      help='Show useful plots during run (True or False)')
    parser.add_argument('--DEBUG',          help='Produce additional images for debugging purposes (True or False)')
    parser.add_argument('--END_IN_PDB',     help='Stop in python debugging mode (pdb) at the end of the process (True or False)')
    parser.add_argument('--PS_REPORT',      help='Produce a PDF report comparing flux distributions and power spectra \n of the original and simulated components (True or False)')
    parser.add_argument('--REAL_SKY_IMAGE', help='Real sky image (/path/name or None)')
    parser.add_argument('--NSIGMA_RSKY',    help='Approximate significance of the simulated real sky \n  detection in sigma')
    parser.add_argument('--ADD_SIM_SOURCES',    help='Set to True if simulated sources need to be added. \n Note: if a real sky image is also provided, both the real sky image and \n the simulated sources will be added to the simulated noise. \n Sources will be added following a power law in flux and \n using a Flux-size relation')
    parser.add_argument('--SRCS_SIM_METHOD',    help='Simulation method: \n "AUTO" will automatically draw a distribution of sources similar to that characterizing the \n        input image\n "USER" option allows the user to set some specific paramters to adjust the simulation itself.\n        With the USER option the user can set the relation between flux and size of the input \n        sources, number of injected sources, minimum and maximum fluxes and sizes.')
    parser.add_argument('--SIM_REF_DEPTH',    help='Simulation will be performed including sources extracted down to SIM_REF_DEPTH sigmas.\n  Requires ADD_SIM_SOURCES True')
    parser.add_argument('--SIM_SRCS_BORDER_CUT', help='Sources cut by the border of the science area (AUTO mode, Random positions): \n True (the sources cut by the border in the input image are cut in the simulation too, \n same number, random positions and depths) or False (all the sources inside)')
    parser.add_argument('--SIM_SRCS_PSF',       help='PSF of the simulated sources (SRCS_TYPE Simulate): \n Beam (the beam of IMG_PARAMS), Image (measured on the image), \n Auto (measured only if the compact sources are narrower than the beam)')
    parser.add_argument('--SRCS_TYPE',          help='Sources of the simulation (ADD_SIM_SOURCES True): \n SimpleGauss (Gaussian models of the catalog components), \n Fitted (as SimpleGauss, but the sources that the catalog Gaussians do not describe are reproduced \n with multi-Gaussian models fitted to the input image: same shape, new noise), \n Realistic (as Fitted, with the multi-component sources randomly deformed: similar, not identical), \n Original (the sources removed from the input image copied into the simulation)')
    parser.add_argument('--SRCS_POSITION', '--SIM_SRCS_POSITION', dest='SRCS_POSITION', help='Positions of the injected sources (AUTO mode; old name SIM_SRCS_POSITION): \n Random (random positions within the science area), \n Original (all at their original positions), \n Original_REP (only the sources with radial/elliptical patterns at their original positions)')
    parser.add_argument('--N_SIM_SRCS',         help='Number of simulated sources to add \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_SIGMA_MIN', help='Minimum flux of the simulated sources \n [in units of underlying noise sigma] \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_SIGMA_MAX', help='Maximum flux of the simulated sources \n [in units of underlying noise sigma] \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_POWER_LAW_IDX',  help='Simulated number counts slope, considering dN/dS ~ S^-alpha \n Larger values of SIM_POWER_LAW_IDX implies a larger amount \n of faint sources \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_SIZE_MIN',  help='Minimum size of the injected sources in units of the PSF (1.0 = input PSF) \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_SIZE_MAX',  help='Maximum size of the injected sources in units of the PSF (1.0 = input PSF) \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_BETA',      help='Correlation strength (higher --> stronger flux-size link). It controls the \n systematic trend: how strongly size grows with flux on average. \n 0 -->  no trend, all sources have nearly the same size. \n 1 --> sizes scale steeply with flux. \n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--SIM_SRCS_SIGMA',     help='Sigma in the lognormal scatter. Controls the spread around that trend at fixed flux. \n Small sigma (~0.1) --> tight relation (all bright sources have nearly the same size). \n Large sigma (~2.0) --> flux-size relation almost meaningles\n (only if ADD_SIM_SOURCES True)')
    parser.add_argument('--IMG_PARAMS',     help='Read image parameters from header (header), provide \n them using the appropriate parameters (CDELT1, CDELT2, BMAJ, BMIN, BPA) (user), or measure the beam on the image itself (image)')
    parser.add_argument('--CDELT1_KEY',     help='Pixel scale along x [deg/pixel] - header keyword to be read')
    parser.add_argument('--CDELT2_KEY',     help='Pixel scale along y [deg/pixel] - header keyword to be read')
    parser.add_argument('--BMAJ_KEY',       help='Beam FWHM along major axis [deg] - header keyword to be read')
    parser.add_argument('--BMIN_KEY',       help='Beam FWHM along minor axis [deg] - header keyword to be read')
    parser.add_argument('--BPA_KEY',        help='Beam position angle [deg] - header keyword to be read')
    parser.add_argument('--USER_CDELT1',    help='Pixel scale along x [deg/pixel]. \n Ignored if IMG_PARAMS set to "header"')
    parser.add_argument('--USER_CDELT2',    help='Pixel scale along y [deg/pixel]. \n Ignored if IMG_PARAMS set to "header"')
    parser.add_argument('--USER_BMAJ',      help='Beam FWHM along major axis [deg]. \n Ignored if IMG_PARAMS set to "header"')
    parser.add_argument('--USER_BMIN',      help='Beam FWHM along minor axis [deg]. \n Ignored if IMG_PARAMS set to "header"')
    parser.add_argument('--USER_BPA',       help='Beam position angle [deg]. \n Ignored if IMG_PARAMS set to "header"')
    parser.add_argument('--MIN_VAL',        help='Minimum Value to be considered in the image (set an \n appropriate value or leave it to None)')
    parser.add_argument('--MAX_VAL',        help='Maximum Value to be considered in the image (set an \n appropriate value or leave it to None)')
    parser.add_argument('--CUTOUT',         help='Set to True to cut out a sub-image ("stamp") from \n the original image and to work only on this cutout.')
    parser.add_argument('--PIX_X_MIN',      help='If set to a positive number, it defines the lower x \n boundary of the cutotut (only if CUTOUT is set to True) ')
    parser.add_argument('--PIX_X_MAX',      help='If set to a positive number, it defines the upper x \n boundary of the cutotut (only if CUTOUT is set to True) ')
    parser.add_argument('--PIX_Y_MIN',      help='If set to a positive number, it defines the lower y \n boundary of the cutotut (only if CUTOUT is set to True) ')
    parser.add_argument('--PIX_Y_MAX',      help='If set to a positive number, it defines the upper x \n boundary of the cutotut (only if CUTOUT is set to True) ')
    parser.add_argument('--REP_STRIP_LENGTH',help='Scale length over which the radial and/or elliptical \n patterns are computed. Measured in units of image (maximum) FWHM')
    parser.add_argument('--REP_THRESH',     help='Patterns are considered as existing only where the \n pixel value inside a strip is larger than REP_THRESH \n times the sigma computed over an isotropic (square) \n with similar area centered in the same position')
    parser.add_argument('--RAD_PATT_ISOLATE',help='Isolate and remove the radial patterns component from \n the original image. They are added back into the simulated image (True or False)')
    parser.add_argument('--ELL_PATT_ISOLATE',help='Isolate and remove the elliptical (PSF_shaped) patterns \n component from the original image. They are added back \n into the simulated image (True or False)')
    parser.add_argument('--NOISE_CONV',     help='Pixel-scale noise generated with the local noise ACF, with the PSF as ACF, or both \n (LOCAL_ACF/PSF/PSF_&_LOCAL_ACF)')
    parser.add_argument('--BCK1_TYPE',      help='keep the original Background measured on Larger scales or \n simulate it (Original or Simulate)')
    parser.add_argument('--BCK2_TYPE',      help='keep the original Background measured on small scale or \n simulate it (Original or Simulate)')
    parser.add_argument('--REP_TYPE',       help='radial/elliptical patterns added to the final simulated image: \n the ones isolated from the original image (Original) \n or a simulated version of them (Simulate)')
    parser.add_argument('--HFN_TYPE',       help='high-frequency (HF) patterns of the final image: the ones isolated from \n the original image (Original) or a simulated version of them (Simulate)')
    parser.add_argument('--HFN_SCALE',      help="Maximum spatial scale (in units FWHM) of the high \n frequency patterns isolated in the input image. \n Default should be ~1.0 - 1.2 times the PSF's size \n of the input image.")
    parser.add_argument('--LS_BCK_TH_P',      help="Threshold in units of sigma, above which large scale \n background deviations are considered sources residuals \n and removed. Negative excesses are also removed as \n bad background subtractions.S igma thresholds are \n  computed as the 16th and the 84th percentiles")

    parser.add_argument('--ALL_IMG_PREFIX', help='Prefix added to all the output images created')

    parser.add_argument('--IMG_SIM',        help='if True (Default), it saves the simulated image (noise only) to a file. \n  filename = ALL_IMG_PREFIX+sim0+imagename.fits ')
    parser.add_argument('--IMG_SIM1',        help='if True (Default), it saves the simulated image (noise + Real sky) to a file. \n This option is available only if a real sky image is provided (--REAL_SKY_IMAGE). \n  filename = ALL_IMG_PREFIX+sim1+imagename.fits')
    parser.add_argument('--IMG_SIM2',        help='if True (Default) it saves the simulated image (noise + Real sky + Simulated sources) to a file. \n This option is available only if ADD_SIM_SOURCES is set to True. \n If REAL_SKY_IMAGE is set to None, no real sky will be added.\n  filename = ALL_IMG_PREFIX+sim2+imagename.fits')
    parser.add_argument('--IMG_FLC',        help='if True, outputs the flattened input cube image. This is \n identical to input image if this is already flat (FLAT_imagename.fits)')
    parser.add_argument('--IMG_NP',         help='if True, outputs the Flattened image with problematic pixels \n such as NaN or repeated values set to zero (NP=Non Problematic)')
    parser.add_argument('--IMG_BCK1',       help='if True, outputs the original image background - large scale \n (bck1_imagename.fits)')
    parser.add_argument('--IMG_BCK2',       help='if True, outputs the original image background - small scale \n  (bck2_imagename.fits)')
    parser.add_argument('--IMG_HFN',        help='if True, outputs the High frequency Noise patterns isolated from \n  the original image (HFN_imagename.fits)')
    parser.add_argument('--IMG_FLAT_NOISE', help='if True, outputs the original image after all noise patterns \n  are  subtracted (Flat_noise_imagename.fits)')
    parser.add_argument('--IMG_PSF',        help='if True, outputs the modeled PSF of the input image  \n (PSF_sim_imagename.fits)')
    parser.add_argument('--IMG_RMS',        help='if True, outputs the rms map of the input image  \n (rms1_imagename.fits)')
    parser.add_argument('--IMG_SRCS1',      help='if True, outputs the sources identified in the original image \n step 1 - mostly point like (srcs_only1_imagename.fits)')
    parser.add_argument('--IMG_SRCS2',      help='if True, outputs the sources identified in the original image \n step 2 - point like and more extended components (srcs_only2_imagename.fits)')
    parser.add_argument('--IMG_SRCS3',      help='if True, outputs the sources identified in the original image \n step 3 - extended components/bck residuals (srcs_only2_imagename.fits)')
    parser.add_argument('--IMG_SRCS_ALL',      help='if True, outputs the sources identified in the original image \n - all the sources identified (compact/extended/bck residuals \n (srcs_only_imagename.fits)' )
    parser.add_argument('--IMG_SRCS_4SIM',      help='if True, outputs the sources identified in the original image \n using the threshold SIM_REF_DEPTH. These sources are used as  \n a reference to simulate a similar set of sources in the simulated image, \n if ADD_SIM_SOURCES True and SRCS_SIM_METHOD AUTO. \n (srcs_only_deep_imagename.fits)' )
    parser.add_argument('--IMG_ELL',        help='if True, outputs the Elliptical (PSF-like patterns) isolated from \n the original image (Elliptical_Patterns_imagename.fits) \n Note: This parameter only allows the user to compute the \n       elliptical patterns found in the original image. In order \n       to actually isolate them and add them to the simulated \n       image ELL_PATT_ISOLATE must be set to True')
    parser.add_argument('--IMG_RAD',        help='if True, outputs the Radial patterns isolated from the original \n image (Radial_Patterns_imagename.fits) \n Note: This parameter only allows the user to compute the \n       radial patterns found in the original image. In order \n       to actually isolate them and add them to the simulated \n       image RAD_PATT_ISOLATE must be set to True')
    parser.add_argument('--IMG_SIM_BCK1',   help='if True, outputs the simulated image background - large scale \n (sim_bck1_imagename.fits). Computed only if BCK1_TYPE set to "Simulate"')
    parser.add_argument('--IMG_SIM_RAD',    help='if True, outputs the simulated radial patterns \n (sim_Radial_Patterns_imagename.fits)')
    parser.add_argument('--IMG_SIM_ELL',    help='if True, outputs the simulated elliptical patterns \n (sim_Elliptical_Patterns_imagename.fits)')
    parser.add_argument('--IMG_SIM_BCK2',   help='if True, outputs the simulated image background - small scale \n (sim_bck2_imagename.fits). Computed only if BCK2_TYPE set to "Simulate"')


    parser.add_argument('--version', action='version', version=Name+' '+ Version+'\n'+Developer+' '+ Years)

    args = parser.parse_args()


    print("----------------------------------------")
    if len(sys.argv) == 1:
        print("ERROR:")
        print("A configuration file must be provided!")
        print("Use the followig sintax:")
        print("python noisempire.py config_file.txt")
        sys.exit(1)

    # Configuration file
    if len(sys.argv) >= 2:
        print("Configuration file: " + sys.argv[1] )
        if not(os.path.isfile(sys.argv[1])):
            print("NOT FOUND")
            sys.exit(1) 

    print("----------------------------------------")

    ###################################################
    # Read configuration file
    ###################################################
    config_file=Readcol(args.CONFIG_FILE,'a,a',skipline=0,skipcol=0,string_length=200)
    PARAMS=np.char.upper(config_file.col(0)) # ALl upper case
    VALUES=config_file.col(1)
    ############################################

    ##########################################################
    # INTERNAL PARAMETERS - NOT TO BE MODIFIED BY THE USER
    ##########################################################
    # --------------------------------------------------------
    # Local Autocorrelation function parameters
    #-------------------------------------------------------
    N_FWHM_ACF=10 # Size, in FWHM, of the blocks inside which the Local ACF is computed
    shrink_factor=1.0 # scale factor (zoom) of the local ACFs: 1 = as measured
    #---------------------------------------------------------
    ##########################################################


    ##########################################################
    # PARAMETERS FROM CONFIG FILE
    ##########################################################

    #-------------------------------------------------------
    # Retrieve parameters from the configuration file. 
    #-------------------------------------------------------
    # Any parameter specified in the command line will override those from the configuration file."
    # Input image
    INPUT_IMAGE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='INPUT_IMAGE')

    # Input image
    WORKDIR=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='WORKDIR')

    # See plots during processing
    SHOW_PLOT=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SHOW_PLOT')

    # Produces additional images for debugging purposes
    DEBUG=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='DEBUG')
    # Stop in pdb at the end of the process (default False if missing from the config file)
    if 'END_IN_PDB' in PARAMS:
        END_IN_PDB=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='END_IN_PDB')
    else:
        END_IN_PDB=False

    # PDF report with flux-distribution and power-spectrum comparisons
    # (original vs simulated components). Default True if missing from the config file.
    if 'PS_REPORT' in PARAMS:
        PS_REPORT=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='PS_REPORT')
    else:
        PS_REPORT=True

    # Real sky image
    REAL_SKY_IMAGE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='REAL_SKY_IMAGE')

    # Approximate significance of the detection
    NSIGMA_RSKY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='NSIGMA_RSKY')

    # Set to True if simulated sources need to be added. Note: if a real sky image is also provided, both the real sky image and the simulated sources will be added to the simulated noise. Sources will be added following a power law in flux and \n using a Flux-size relation
    ADD_SIM_SOURCES=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='ADD_SIM_SOURCES')

    # Simulation method:  "AUTO" will automatically draw a distribution of sources similar to that characterizing the input image. "USER" option allows the user to set some specific paramters to adjust the simulation itself. With the USER option the user can set the relation between flux and size of the input sources, number of injected sources, minimum and maximum fluxes and sizes.
    SRCS_SIM_METHOD=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SRCS_SIM_METHOD')

    # Simulation will be performed including sources extracted down to SIM_REF_DEPTH sigmas.\n  Requires ADD_SIM_SOURCES True
    SIM_REF_DEPTH=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_REF_DEPTH')

    # Positions of the injected sources (AUTO mode): Random, Original or Original_REP
    # (default Random if missing from the configuration file)
    # sources cut by the border of the science area (AUTO mode); True if missing
    if 'SIM_SRCS_BORDER_CUT' in PARAMS:
        SIM_SRCS_BORDER_CUT=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_BORDER_CUT')
    else:
        SIM_SRCS_BORDER_CUT=True
    # Positions of the injected sources (also with SRCS_TYPE Original; the old name SIM_SRCS_POSITION is still
    # accepted; default Random if missing)
    if 'SRCS_POSITION' in PARAMS:
        SRCS_POSITION=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SRCS_POSITION')
    elif 'SIM_SRCS_POSITION' in PARAMS:
        SRCS_POSITION=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_POSITION')
    else:
        SRCS_POSITION='Random'
    # Sources of the simulation: SimpleGauss, Fitted, Realistic or Original (default Realistic if missing from the
    # configuration file)
    if 'SRCS_TYPE' in PARAMS:
        SRCS_TYPE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SRCS_TYPE')
    else:
        SRCS_TYPE='Realistic'
    # PSF of the simulated sources: Beam, Image or Auto (default Auto if missing from the
    # configuration file, see src_psf_choice())
    if 'SIM_SRCS_PSF' in PARAMS:
        SIM_SRCS_PSF=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_PSF')
    else:
        SIM_SRCS_PSF='Auto'

    # Number of simulated sources to add (only if ADD_SIM_SOURCES True)
    N_SIM_SRCS=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='N_SIM_SRCS')

    # Minimum flux of the simulated sources [in units of underlying noise sigma] (only if ADD_SIM_SOURCES True)
    SIM_SRCS_SIGMA_MIN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_SIGMA_MIN')

    # Maximum flux of the simulated sources [in units of underlying noise sigma] (only if ADD_SIM_SOURCES True)
    SIM_SRCS_SIGMA_MAX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_SIGMA_MAX')

    # Simulated number counts slope, considering dN/dS ~ S^-alpha. Larger values of SIM_POWER_LAW_IDX implies a larger amount of faint sources (only if ADD_SIM_SOURCES True)
    SIM_POWER_LAW_IDX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_POWER_LAW_IDX')

    # Minimum size of the injected sources in units of the PSF (1.0 = input PSF)  (only if ADD_SIM_SOURCES True)
    SIM_SRCS_SIZE_MIN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_SIZE_MIN')

    # Maximum size of the injected sources in units of the PSF (1.0 = input PSF) (only if ADD_SIM_SOURCES True)
    SIM_SRCS_SIZE_MAX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_SIZE_MAX')

    # Correlation strength (higher --> stronger flux-size link). It controls the systematic trend: how strongly size grows with flux on average. 0 -->  no trend, all sources have nearly the same size. 1 --> sizes scale steeply with flux.  (only if ADD_SIM_SOURCES True)')
    SIM_SRCS_BETA=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_BETA')

    # Sigma in the lognormal scatter. Controls the spread around that trend at fixed flux.  Small sigma (~0.1) --> tight relation (all bright sources have nearly the same size). Large sigma (~2.0) --> flux-size relation almost meaningles (only if ADD_SIM_SOURCES True)')
    SIM_SRCS_SIGMA=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='SIM_SRCS_SIGMA')

    # Read image parameters from header (header) using the appropriate parameters
    IMG_PARAMS=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_PARAMS')

    # Pixel scale along x [deg/pixel] - header keyword to be read
    CDELT1_KEY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='CDELT1_KEY')

    # Pixel scale along y [deg/pixel] - header keyword to be read
    CDELT2_KEY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='CDELT2_KEY')

    # Beam FWHM along major axis [deg] - header keyword to be read
    BMAJ_KEY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='BMAJ_KEY')

    # Beam FWHM along minor axis [deg] - header keyword to be read
    BMIN_KEY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='BMIN_KEY')

    # Beam position angle [deg] - header keyword to be read
    BPA_KEY=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='BPA_KEY')

    # Pixel scale along x [deg/pixel] provided by the user. Ignored if IMG_PARAMS set to "header"
    USER_CDELT1=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='USER_CDELT1')

    # Pixel scale along y [deg/pixel]. Ignored if IMG_PARAMS set to "header"
    USER_CDELT2=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='USER_CDELT2')

    # Beam FWHM along major axis [deg]. Ignored if IMG_PARAMS set to "header"
    USER_BMAJ=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='USER_BMAJ')

    # Beam FWHM along minor axis [deg]. Ignored if IMG_PARAMS set to "header"
    USER_BMIN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='USER_BMIN')

    # Beam position angle [deg]. Ignored if IMG_PARAMS set to "header"
    USER_BPA=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='USER_BPA')

    # Minimum Value to be considered in the image (set an appropriate value or leave to None)
    MIN_VAL=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='MIN_VAL')

    # Maximum Value to be considered in the image (set an appropriate value or leave to None)
    MAX_VAL=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='MAX_VAL')

    # Cut out a sub-image ("stamp") from the original image and works only on tis stamp.
    CUTOUT=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='CUTOUT')

    # If set >0, it defines the pixel boundaries of a sub-image ("stamp") where noisempire will work (x min)
    PIX_X_MIN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='PIX_X_MIN')

    # If set >0, it defines the pixel boundaries of a sub-image ("stamp") where noisempire will work (x max)
    PIX_X_MAX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='PIX_X_MAX')

    # If set >0, it defines the pixel boundaries of a sub-image ("stamp") where noisempire will work (y min)
    PIX_Y_MIN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='PIX_Y_MIN')

    # If set >0, it defines the pixel boundaries of a sub-image ("stamp") where noisempire will work (y max)
    PIX_Y_MAX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='PIX_Y_MAX')

    #Scale length over which the radial and/or elliptical patterns are computed.
    REP_STRIP_LENGTH=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='REP_STRIP_LENGTH')

    # Patterns detection threshold
    REP_THRESH=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='REP_THRESH')

    # Isolate and remove radial patterns from original image before noise simulation and add them back at the end to simulated image
    RAD_PATT_ISOLATE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='RAD_PATT_ISOLATE')

    # Isolate and remove elliptical patterns from original image before noise simulation and add them back at the end to simulated image
    ELL_PATT_ISOLATE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='ELL_PATT_ISOLATE')
    # Convolve pixel-scale noise with PSF, local ACF, Global ACF or ACF and PSF combined
    NOISE_CONV=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='NOISE_CONV')

    # Background Large scale simulated / original? 
    BCK1_TYPE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='BCK1_TYPE')

    # Background small scale simulated / original? 
    BCK2_TYPE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='BCK2_TYPE')

    # Radial/elliptical patterns added to the final image: original or simulated?
    # (default Simulate if missing from the configuration file)
    if 'REP_TYPE' in PARAMS:
        REP_TYPE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='REP_TYPE')
    else:
        REP_TYPE='Simulate'

    # Maximum spatial scale (in units FWHM) of the
    # high frequency patterns isolated in the input image.
    # Default should be ~1.0 - 1.2 times the PSF's size
    # of the input image.
    # High-frequency patterns added to the final image: original or simulated?
    # (default Simulate if missing from the configuration file)
    if 'HFN_TYPE' in PARAMS:
        HFN_TYPE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='HFN_TYPE')
    else:
        HFN_TYPE='Simulate'
    HFN_SCALE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='HFN_SCALE')

    # Threshold in units of sigma, above which large scale
    # background deviations are considered sources residuals
    # and removed. Negative excesses are also removed as
    # bad background subtractions. Sigma thresholds are
    # computed as the 16th and the 84th percentiles
    LS_BCK_TH_P=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='LS_BCK_TH_P')

    # Prefix added to all the output images created (nothing added if NONE)
    ALL_IMG_PREFIX=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='ALL_IMG_PREFIX')

    # Main output: it saves the simulated image (noise only) to a file. 
    IMG_SIM=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM')

    # Main output: it saves the simulated image (noise + Real sky) to a file. 
    IMG_SIM1=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM1')

    # Main output: it saves the simulated image (noise + Real sky + Simulated sources) to a file. 
    IMG_SIM2=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM2')

    # outputs the flattened input cube (identical to the input image if this is already flat)
    IMG_FLC=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_FLC')

    # Flattened image with problematic pixels removed (NP=Non Problematic)
    IMG_NP=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_NP')

    # outputs the original image background - large scale \n (bck1_imagename.fits)
    IMG_BCK1=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_BCK1')

    #outputs the original image background - small scale \n  (bck2_imagename.fits)
    IMG_BCK2=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_BCK2')

    # outputs the High frequency Noise patterns isolated from \n  the original image (HFN_imagename.fits)')
    IMG_HFN=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_HFN')

    # outputs the original image after all noise patterns \n  are  subtracted (Flat_noise_imagename.fits)
    IMG_FLAT_NOISE=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_FLAT_NOISE')

    # outputs the modeled PSF of the input image  \n (PSF_sim_imagename.fits)
    IMG_PSF=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_PSF')

    # outputs the rms map of the input image  \n (rms1_imagename.fits)
    IMG_RMS=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_RMS')

    # outputs the sources identified in the original image \n step 1 - mostly point like (srcs_only1_imagename.fits)
    IMG_SRCS1=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SRCS1')

    # outputs the sources identified in the original image \n step 2 - point like and more extended components (srcs_only2_imagename.fits)
    IMG_SRCS2=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SRCS2')

    # outputs the sources identified in the original image \n step 3 - extended components / bck residuals (srcs_only3_imagename.fits)'
    IMG_SRCS3=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SRCS3')

    # outputs the sources identified in the original image \n all the sources identified (compact/extended/bck residuals (srcs_only_imagename.fits)'
    IMG_SRCS_ALL=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SRCS_ALL')

    # outputs the sources identified in the original image using the threshold SIM_REF_DEPTH. These sources are used as a reference to simulate a similar set of sources in the simulated image, if ADD_SIM_SOURCES True and SRCS_SIM_METHOD AUTO.
    IMG_SRCS_4SIM=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SRCS_4SIM')

    # outputs the Elliptical (PSF-like patterns) isolated from \n the original image (Elliptical_Patterns_imagename.fits)# Note: This parameter only allows the user to compute the elliptical patterns found in the original image. In order to actually isolate them and add them to the simulated image ELL_PATT_ISOLATE must be set to True
    IMG_ELL=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_ELL')

    # outputs the Radial patterns isolated from the original \n image (Radial_Patterns_imagename.fits) Note: This parameter only allows the user to compute the radial patterns found in the original image. In order to actually isolate them and add them to the simulated image RAD_PATT_ISOLATE must be set to True
    IMG_RAD=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_RAD')

    # outputs the simulated image background - large scale \n (bck1_imagename.fits)'. Computed only if BCK1_TYPE set to "Simulate"
    IMG_SIM_BCK1=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM_BCK1')

    # outputs the simulated image background - small scale \n (bck2_imagename.fits)'. Computed only if BCK2_TYPE set to "Simulate"
    IMG_SIM_BCK2=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM_BCK2')
    # simulated radial / elliptical patterns saved separately (False if missing)
    IMG_SIM_RAD=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM_RAD') if 'IMG_SIM_RAD' in PARAMS else False
    IMG_SIM_ELL=get_param_value(PARAMS=PARAMS, VALUES=VALUES, param_name='IMG_SIM_ELL') if 'IMG_SIM_ELL' in PARAMS else False


    ##########################################################
    # PARAMETERS FROM CONFIG FILE - END
    ##########################################################


    ##########################################################
    # PARAMETERS FROM COMMAND LINE 
    ##########################################################

    if args.INPUT_IMAGE:
        INPUT_IMAGE=get_type_and_convert(args.INPUT_IMAGE)
    if args.WORKDIR:
        WORKDIR=get_type_and_convert(args.WORKDIR)
    if args.SHOW_PLOT:
        SHOW_PLOT=get_type_and_convert(args.SHOW_PLOT)
    if args.DEBUG:
        DEBUG=get_type_and_convert(args.DEBUG)
    if args.END_IN_PDB:
        END_IN_PDB=get_type_and_convert(args.END_IN_PDB)
    if args.PS_REPORT:
        PS_REPORT=get_type_and_convert(args.PS_REPORT)

    ###################################################
    # INTERNAL OPTIONS (developers only)
    ###################################################
    # Parameters of the methods, not read from the configuration file nor from the command line. Several values are
    # arbitrary choices, stated as such. The methods tried and discarded during the development (and the switches that
    # selected them) are not part of this version.
    #..................................................
    # Parallel computing
    # REP_NPROC: worker processes for the parallel parts of the analysis of the radial/elliptical patterns (the
    #   REP_ISO_NAVG isolations averaged around each source; the detection statistic at the random positions).
    #   'AUTO' -> as many as the CPUs usable by this process (CPU affinity mask, CPU quota of a container, 1 GB of
    #   available memory per worker; available_workers()); an integer -> at most that many; 1 -> no parallel
    #   computing. The results do not depend on it (same random numbers as the sequential computation, sums in the
    #   same order).
    REP_NPROC='AUTO'
    n_w_, txt_w_ = available_workers(REP_NPROC)
    par_setup(n_w_)
    print(' [parallel] analysis of the radial/elliptical patterns: %d worker processes (%s)' % (n_w_, txt_w_))
    #..................................................
    # Source-free image (holes left by the removed sources, fill_image_holes())
    # SRC_PATCH_BLEND_FWHM: maximum width of the transition band between each patch and the image, in units of the
    #   beam FWHM (the noise is correlated over ~1 beam: a transition over 2 beams leaves no visible edge; arbitrary)
    SRC_PATCH_BLEND_FWHM=2.
    # SRC_PATCH_HF_THR: high-frequency patterns inside the patches (hf_coherent_component()): a Fourier mode belongs to
    #   their coherent part (stripes, fringes) if its amplitude exceeds SRC_PATCH_HF_THR x the median amplitude at the
    #   same |k| (arbitrary)
    SRC_PATCH_HF_THR=8.
    #..................................................
    # Simulated sources
    # SIM_SRC_POINT_NSIG: a source is point-like (injected as the beam itself) if size_factor - 1 <= SIM_SRC_POINT_NSIG
    #   x its error (from FLUXERR_AUTO and the local RMS at the peak; src_deconv_shapes(); 3 = conventional
    #   significance, arbitrary)
    SIM_SRC_POINT_NSIG=3.
    # SRC_PSF_NSIG: SIM_SRCS_PSF Auto uses the PSF measured on the image if the smallest eigenvalue of (covariance of
    #   the measured PSF - covariance of the beam) is below -SRC_PSF_NSIG standard errors (src_psf_choice(); 3 =
    #   conventional significance, arbitrary)
    SRC_PSF_NSIG=3.
    # SRC_MULTIGAUSS_Z, SRC_MULTIGAUSS_KADD (SRCS_TYPE Fitted and Realistic; src_multigauss_population()): an island of
    #   the source map whose catalog Gaussians leave a residual with z = (chi^2 - N)/sqrt(2 N omega_c) > SRC_MULTIGAUSS_Z
    #   (omega_c: correlation area of the noise; 5 = conventional significance) is refitted, and Gaussian components (of
    #   either sign) are added while they are significant; at most SRC_MULTIGAUSS_KADD attempts per island (limit of
    #   the computing time, arbitrary)
    SRC_MULTIGAUSS_Z=5.
    SRC_MULTIGAUSS_KADD=20
    # SRC_REALISTIC_DIFF, SRC_REALISTIC_TMAX (SRCS_TYPE Realistic; src_realistic_deform()): every source with >= 2
    #   components is deformed at random (smooth displacement of its components, variation of their fluxes, total flux
    #   kept) until the fraction of its flux that changes place is SRC_REALISTIC_DIFF ("similar, not identical"), with
    #   displacements of at most SRC_REALISTIC_TMAX x the size of the source and flux variations of at most
    #   SRC_REALISTIC_TMAX (sources dominated by a compact core stay at this limit); then flipped by 180 deg around its
    #   peak with probability 1/2. 0.3 and 0.3: arbitrary
    SRC_REALISTIC_DIFF=0.3
    SRC_REALISTIC_TMAX=0.3
    # SRC_SPUR_CELL, SRC_SPUR_K, SRC_SPUR_ARC: spurious detections (crests of the artefacts around the bright sources,
    #   noise peaks; spur_height_maps(), spur_fractions()). Their number is estimated with the same deep extraction on
    #   the sign-inverted image, per class of height in units of the local fluctuation level, measured in cells of
    #   SRC_SPUR_CELL FWHM (level within ~11%), with SRC_SPUR_K negative detections per class (fraction within ~16%).
    #   In the zones of the bright sources with radial/elliptical patterns the expected fraction of the injected groups
    #   is chosen as spurious and moved with the simulated counterpart of that source (same distance, angle perturbed
    #   within +- SRC_SPUR_ARC FWHM of arc, at most 30 deg). Values arbitrary
    SRC_SPUR_CELL=10.
    SRC_SPUR_K=40
    SRC_SPUR_ARC=1.0
    spur_=None; spur_follow={}
    #..................................................
    # Bowls around the sources and uniform part of the radial/elliptical patterns
    # SRC_ATTACH_BG_CHECK: final control of the bowls (src_bowl_population()): their amplitude is measured in the same
    #   way on the original image (measured bowls) and on the simulated one (injected bowls), and the injected ones are
    #   multiplied by the factor that makes the two equal (both directions), this number of times; the backgrounds take
    #   the difference
    SRC_ATTACH_BG_CHECK=2
    src_att_bg=None
    data_srcs_only_iso=None
    #..................................................
    # Radial/elliptical patterns around the bright sources (rep_isolate_on_sources() and following)
    # REP_SRC_SNR, REP_SRC_CAP, REP_SRC_STOP, REP_SRC_AMP: the sources with peak > REP_SRC_SNR x noise (at most
    #   REP_SRC_CAP, a safety limit for crowded fields) are examined in order of decreasing peak, until the patterns are
    #   not detected (significant and consistent with those of the brighter sources: amplitude per unit flux within a
    #   factor REP_SRC_AMP) around REP_SRC_STOP consecutive sources (radial and elliptical independently). The
    #   threshold of the patterns is the peak of the faintest source with detected patterns. Values arbitrary
    REP_SRC_SNR=100.
    REP_SRC_CAP=30
    REP_SRC_STOP=2
    REP_SRC_AMP=3.
    # REP_RMAX_FWHM: patterns measured and applied up to REP_RMAX_FWHM beams from the source (arbitrary)
    REP_RMAX_FWHM=60.
    # REP_MASK_SNR: compact sources brighter than REP_MASK_SNR x noise masked during the isolation (arbitrary)
    REP_MASK_SNR=10.
    # REP_CORE_FRAC: emission of a source with patterns masked down to REP_CORE_FRAC x its peak (arbitrary)
    REP_CORE_FRAC=0.01
    # REP_NULL_NRC, REP_NULL_NRC_MIN, REP_NULL_SPACING, REP_NULL_EXCL, REP_NULL_ANNULI, REP_NULL_SECTORS: significance of
    #   the patterns around a source. The same measurement is made at REP_NULL_NRC random positions of the same image
    #   (at least REP_NULL_SPACING FWHM apart, > 3 FWHM from masked sources and borders, > REP_NULL_EXCL FWHM from the
    #   other candidate sources): significant if above all of them (false positives ~1 in REP_NULL_NRC + 1). Statistic:
    #   rms of the strip averages in annuli (edges REP_NULL_ANNULI FWHM), median over REP_NULL_SECTORS angular sectors
    #   (a structure in one corner of the image is not a pattern of the source); largest ratio over the annuli to the
    #   median of the random positions. The patterns extend over the consecutive significant annuli from the one next
    #   to the source (smooth taper over 3 FWHM beyond). Values arbitrary
    REP_NULL_NRC=40
    REP_NULL_SPACING=6.
    REP_NULL_EXCL=20.
    REP_NULL_ANNULI=(10., 30.)
    REP_NULL_SECTORS=8
    # REP_NULL_NRC_MIN, REP_NULL_N_FB, REP_NULL_FACTOR: if fewer than REP_NULL_NRC_MIN random positions are available,
    #   the reference is made of REP_NULL_N_FB noise-only copies of the box with random Fourier phases, and the
    #   patterns are significant above REP_NULL_FACTOR x their median (message printed). Values arbitrary
    REP_NULL_NRC_MIN=10
    REP_NULL_N_FB=10
    REP_NULL_FACTOR=2.
    # REP_NULL_DEBIAS_NRC, REP_NULL_DEBIAS_NAVG: the reference of the significance test is corrected for the noise
    #   removed together with the isolated patterns of the first source (factor measured with the same operation on a
    #   noise-only copy of the image): random positions (the first REP_NULL_DEBIAS_NRC of the reference) and isolations
    #   averaged (None: REP_ISO_NAVG) used for the factor. Computing time; 20 positions: factor within 0.009 on average
    #   of the full computation (33 test images)
    REP_NULL_DEBIAS_NRC=20
    REP_NULL_DEBIAS_NAVG=None
    # REP_ISO_NAVG: independent isolations averaged for the patterns of each source (the significance weighting uses
    #   random noise-only copies: one isolation varied by 5-30% from run to run, 4 by 1-7%)
    REP_ISO_NAVG=4
    # REP_SIM_CLIP, REP_SIM_ELL_ARC, REP_SIM_ELL_ARC_RESTORE: simulated pattern kernels (rep_extend_kernel(), REP_TYPE
    #   Simulate). Soft limit (x the envelope) of the patterns before the random phases (outliers next to the core
    #   spread into bands across the simulated source); smoothing of the simulated elliptical patterns along each ring
    #   over an arc of REP_SIM_ELL_ARC FWHM (sigma; rebuilds whole rings next to the core); REP_SIM_ELL_ARC_RESTORE: the
    #   power removed by this smoothing is not restored in the kernel of each source (its amplitude is calibrated
    #   afterwards, REP_ISO_*); the average kernel used for the other sources keeps the restoration (default of
    #   rep_extend_kernel()). 3 and 2: arbitrary
    REP_SIM_CLIP=3.
    REP_SIM_ELL_ARC=2.
    REP_SIM_ELL_ARC_RESTORE=False
    # REP_ISO_ITER, REP_ISO_CLIM, REP_ISO_MIN_COMMON, REP_ISO_LEAK_N, REP_ISO_LEAK_MIN: calibration of the simulated
    #   patterns on the isolated patterns (rep_iso_calibrate()): the patterns are re-isolated from the simulated image
    #   around each counterpart with the same procedure as in the original, and the injected patterns are multiplied by
    #   gains per scale band (> 8, 4-8, 2-4, 1-2 beams; limits REP_ISO_CLIM) and by a radial profile (annuli 3-10,
    #   10-30, 30-60 FWHM) until power per band and rms per annulus equal those of the original; REP_ISO_ITER updates
    #   of the factors (3: power per band within +-25% in 62 of 64 test cases). Only the part of the patterns is
    #   compared: the 'leakage' of the isolation (noise and other structures passing through the strip averages) is
    #   measured on REP_ISO_LEAK_N cyclically shifted copies of the original minus the detected patterns; a band is
    #   calibrated only if at least the first fraction of REP_ISO_LEAK_MIN of its detected power is above the leakage,
    #   a counterpart only if the second fraction of the whole detected power is, and only if at least
    #   REP_ISO_MIN_COMMON of the zone of the patterns is available around both the source and the counterpart
    #   (otherwise factors 1, reported). Values arbitrary
    REP_ISO_ITER=3
    REP_ISO_CLIM=(0.5, 3.)
    REP_ISO_MIN_COMMON=0.5
    REP_ISO_LEAK_N=8
    REP_ISO_LEAK_MIN=(0.3, 0.5)
    # NOISE_HALO_MIN: the excess of local noise around a source with patterns (noise halo) is moved with the source if,
    #   in at least one ring (3-10, 10-30, 30-60 FWHM), the noise rms is at least NOISE_HALO_MIN x that around it (toy
    #   images without errors: <= 1.07; arbitrary)
    NOISE_HALO_MIN=1.1
    ###################################################
    #------------------------------------------------------------
    if args.REAL_SKY_IMAGE:
        REAL_SKY_IMAGE=get_type_and_convert(args.REAL_SKY_IMAGE)
    if args.NSIGMA_RSKY:
        NSIGMA_RSKY=get_type_and_convert(args.NSIGMA_RSKY)
    #------------------------------------------------------------
    if args.ADD_SIM_SOURCES:
        ADD_SIM_SOURCES=get_type_and_convert(args.ADD_SIM_SOURCES)
    if args.SIM_REF_DEPTH:
        SIM_REF_DEPTH=get_type_and_convert(args.SIM_REF_DEPTH)
    if args.SRCS_SIM_METHOD:
        SRCS_SIM_METHOD=get_type_and_convert(args.SRCS_SIM_METHOD)
    if args.SRCS_POSITION:
        SRCS_POSITION=get_type_and_convert(args.SRCS_POSITION)
    if args.SRCS_TYPE:
        SRCS_TYPE=get_type_and_convert(args.SRCS_TYPE)
    if args.SIM_SRCS_PSF:
        SIM_SRCS_PSF=get_type_and_convert(args.SIM_SRCS_PSF)
    if args.SIM_SRCS_BORDER_CUT:
        SIM_SRCS_BORDER_CUT=get_type_and_convert(args.SIM_SRCS_BORDER_CUT)
    if args.N_SIM_SRCS:
        N_SIM_SRCS=get_type_and_convert(args.N_SIM_SRCS)
    if args.SIM_SRCS_SIGMA_MIN:
        SIM_SRCS_SIGMA_MIN=get_type_and_convert(args.SIM_SRCS_SIGMA_MIN)
    if args.SIM_SRCS_SIGMA_MAX:
        SIM_SRCS_SIGMA_MAX=get_type_and_convert(args.SIM_SRCS_SIGMA_MAX)
    if args.SIM_POWER_LAW_IDX:
        SIM_POWER_LAW_IDX=get_type_and_convert(args.SIM_POWER_LAW_IDX)
    if args.SIM_SRCS_SIZE_MIN:
        SIM_SRCS_SIZE_MIN=get_type_and_convert(args.SIM_SRCS_SIZE_MIN)
    if args.SIM_SRCS_SIZE_MAX:
        SIM_SRCS_SIZE_MAX=get_type_and_convert(args.SIM_SRCS_SIZE_MAX)
    if args.SIM_SRCS_BETA:
        SIM_SRCS_BETA=get_type_and_convert(args.SIM_SRCS_BETA)
    if args.SIM_SRCS_SIGMA:
        SIM_SRCS_SIGMA=get_type_and_convert(args.SIM_SRCS_SIGMA)
    #------------------------------------------------------------
    if args.IMG_PARAMS:
        IMG_PARAMS=get_type_and_convert(args.IMG_PARAMS)
    if args.CDELT1_KEY:
        CDELT1_KEY=get_type_and_convert(args.CDELT1_KEY)
    if args.CDELT2_KEY:
        CDELT2_KEY=get_type_and_convert(args.CDELT2_KEY)
    if args.BMAJ_KEY:
        BMAJ_KEY=get_type_and_convert(args.BMAJ_KEY)
    if args.BMIN_KEY:
        BMIN_KEY=get_type_and_convert(args.BMIN_KEY)
    if args.BPA_KEY:
        BPA_KEY=get_type_and_convert(args.BPA_KEY)
    if args.USER_CDELT1:
        USER_CDELT1=get_type_and_convert(args.USER_CDELT1)
    if args.USER_CDELT2:
        USER_CDELT2=get_type_and_convert(args.USER_CDELT2)
    if args.USER_BMAJ:
        USER_BMAJ=get_type_and_convert(args.USER_BMAJ)
    if args.USER_BMIN:
        USER_BMIN=get_type_and_convert(args.USER_BMIN)
    if args.USER_BPA:
        USER_BPA=get_type_and_convert(args.USER_BPA)
    if args.MIN_VAL:
        MIN_VAL=get_type_and_convert(args.MIN_VAL)
    if args.MAX_VAL:
        MAX_VAL=get_type_and_convert(args.MAX_VAL)
    if args.CUTOUT:
        CUTOUT=get_type_and_convert(args.CUTOUT)
    if args.PIX_X_MIN:
        PIX_X_MIN=get_type_and_convert(args.PIX_X_MIN)
    if args.PIX_X_MAX:
        PIX_X_MAX=get_type_and_convert(args.PIX_X_MAX)
    if args.PIX_Y_MIN:
        PIX_Y_MIN=get_type_and_convert(args.PIX_Y_MIN)
    if args.PIX_Y_MAX:
        PIX_Y_MAX=get_type_and_convert(args.PIX_Y_MAX)
    #------------------------------------------------------------
    if args.REP_STRIP_LENGTH:
        REP_STRIP_LENGTH=get_type_and_convert(args.REP_STRIP_LENGTH)
    if args.REP_THRESH:
        REP_THRESH=get_type_and_convert(args.REP_THRESH)
    if args.RAD_PATT_ISOLATE:
        RAD_PATT_ISOLATE=get_type_and_convert(args.RAD_PATT_ISOLATE)
    if args.ELL_PATT_ISOLATE:
        ELL_PATT_ISOLATE=get_type_and_convert(args.ELL_PATT_ISOLATE)
    #------------------------------------------------------------
    if args.NOISE_CONV:
        NOISE_CONV=get_type_and_convert(args.NOISE_CONV)
    if args.BCK1_TYPE:
        BCK1_TYPE=get_type_and_convert(args.BCK1_TYPE)
    if args.BCK2_TYPE:
        BCK2_TYPE=get_type_and_convert(args.BCK2_TYPE)
    if args.REP_TYPE:
        REP_TYPE=get_type_and_convert(args.REP_TYPE)
    #------------------------------------------------------------
    if args.HFN_TYPE:
        HFN_TYPE=get_type_and_convert(args.HFN_TYPE)
    if args.HFN_SCALE:
        HFN_SCALE=get_type_and_convert(args.HFN_SCALE)
    if args.LS_BCK_TH_P:
        LS_BCK_TH_P=get_type_and_convert(args.LS_BCK_TH_P)
    #------------------------------------------------------------
    if args.ALL_IMG_PREFIX:
        ALL_IMG_PREFIX=get_type_and_convert(args.ALL_IMG_PREFIX)
    #------------------------------------------------------------
    if args.IMG_SIM:
        IMG_SIM=get_type_and_convert(args.IMG_SIM)
    if args.IMG_SIM1:
        IMG_SIM1=get_type_and_convert(args.IMG_SIM1)
    if args.IMG_SIM2:
        IMG_SIM2=get_type_and_convert(args.IMG_SIM2)
    #------------------------------------------------------------
    if args.IMG_FLC:
        IMG_FLC=get_type_and_convert(args.IMG_FLC)
    if args.IMG_NP:
        IMG_NP=get_type_and_convert(args.IMG_NP)
    if args.IMG_BCK1:
        IMG_BCK1=get_type_and_convert(args.IMG_BCK1)
    if args.IMG_BCK2:
        IMG_BCK2=get_type_and_convert(args.IMG_BCK2)
    if args.IMG_HFN:
        IMG_HFN=get_type_and_convert(args.IMG_HFN)
    if args.IMG_FLAT_NOISE:
        IMG_FLAT_NOISE=get_type_and_convert(args.IMG_FLAT_NOISE)
    if args.IMG_PSF:
        IMG_PSF=get_type_and_convert(args.IMG_PSF)
    if args.IMG_RMS:
        IMG_RMS=get_type_and_convert(args.IMG_RMS)
    if args.IMG_SRCS1:
        IMG_SRCS1=get_type_and_convert(args.IMG_SRCS1)
    if args.IMG_SRCS2:
        IMG_SRCS2=get_type_and_convert(args.IMG_SRCS2)
    if args.IMG_SRCS3:
        IMG_SRCS3=get_type_and_convert(args.IMG_SRCS3)
    if args.IMG_SRCS_ALL:
        IMG_SRCS_ALL=get_type_and_convert(args.IMG_SRCS_ALL)
    if args.IMG_SRCS_4SIM:
        IMG_SRCS_4SIM=get_type_and_convert(args.IMG_SRCS_4SIM)
    if args.IMG_ELL:
        IMG_ELL=get_type_and_convert(args.IMG_ELL)
    if args.IMG_RAD:
        IMG_RAD=get_type_and_convert(args.IMG_RAD)
    if args.IMG_SIM_BCK1:
        IMG_SIM_BCK1=get_type_and_convert(args.IMG_SIM_BCK1)
    if args.IMG_SIM_BCK2:
        IMG_SIM_BCK2=get_type_and_convert(args.IMG_SIM_BCK2)
    if args.IMG_SIM_RAD:
        IMG_SIM_RAD=get_type_and_convert(args.IMG_SIM_RAD)
    if args.IMG_SIM_ELL:
        IMG_SIM_ELL=get_type_and_convert(args.IMG_SIM_ELL)


    #----------------------------------------------------------------
    # Make sure all the input specified path have the "/" at the end
    WORKDIR = os.path.join(WORKDIR, '')
    # Create the working directory (and the missing parent directories) if it does not exist
    if not os.path.isdir(WORKDIR):
        try:
            os.makedirs(WORKDIR)
        except OSError as e:
            print("ERROR: the working directory " + WORKDIR + " cannot be created: " + str(e))
            sys.exit(1)
        print("Working directory created: " + WORKDIR)
    #----------------------------------------------------------------

    ##########################################################
    # PARAMETERS FROM COMMAND LINE - END
    ##########################################################

    ##########################################################
    # SET DEFAULTS
    ##########################################################

    # Note, if negative values are used for PIX_X_MAX and PIX_Y_MAX,
    #       default values for these parameters are set AFTER the image is read.

    PIX_X_MIN=int(PIX_X_MIN)
    PIX_X_MAX=int(PIX_X_MAX)
    PIX_Y_MIN=int(PIX_Y_MIN)
    PIX_Y_MAX=int(PIX_Y_MAX)
    if PIX_X_MIN<0:
        PIX_X_MIN=0
    if ((PIX_X_MAX<=PIX_X_MIN) & (PIX_X_MAX>=0)):
        print("ERROR: ")
        print("PIX_X_MAX must be larger than PIX_X_MIN")
        stop()
    if PIX_Y_MIN<0:
        PIX_Y_MIN=0
    if ((PIX_Y_MAX<=PIX_Y_MIN) & (PIX_Y_MAX>=0)):
        print("ERROR: ")
        print("PIX_Y_MAX must be larger than PIX_Y_MIN")
        stop()

    if ALL_IMG_PREFIX==None:
        ALL_IMG_PREFIX=""
    if (np.char.upper(NOISE_CONV)== "A" or np.char.upper(NOISE_CONV)== "PSF"):
        NOISE_CONV="PSF"
    if (np.char.upper(NOISE_CONV)== "B" or np.char.upper(NOISE_CONV)== "LOCAL_ACF"):
        NOISE_CONV="LOCAL_ACF"
    if (np.char.upper(NOISE_CONV)== "D" or np.char.upper(NOISE_CONV)== "PSF_&_LOCAL_ACF"):
        NOISE_CONV="PSF_&_LOCAL_ACF"
    if NOISE_CONV not in ("PSF", "LOCAL_ACF", "PSF_&_LOCAL_ACF"):
        print("ERROR: NOISE_CONV " + str(NOISE_CONV) + " not valid: use LOCAL_ACF (or B), PSF (or A), PSF_&_LOCAL_ACF (or D)")
        if str(NOISE_CONV).upper() in ("C", "ACF"):
            print("       (NOISE_CONV ACF, global auto-correlation function, is no longer available: the global ACF is")
            print("        reproduced by the power-spectrum matching of the simulated noise; use LOCAL_ACF)")
        sys.exit(1)

    if BCK1_TYPE!="Simulate":
        IMG_SIM_BCK1=False
    if BCK2_TYPE!="Simulate":
        IMG_SIM_BCK2=False

    IMG_PARAMS=np.char.upper(IMG_PARAMS)
    BCK1_TYPE=np.char.upper(BCK1_TYPE)
    BCK2_TYPE=np.char.upper(BCK2_TYPE)
    REP_TYPE=str(REP_TYPE).upper()
    if REP_TYPE not in ('ORIGINAL','SIMULATE'):
        print('WARNING: unknown REP_TYPE '+REP_TYPE+' -> Simulate (default) used')
        REP_TYPE='SIMULATE'
    HFN_TYPE=str(HFN_TYPE).upper()
    if HFN_TYPE not in ('ORIGINAL','SIMULATE'):
        print('WARNING: unknown HFN_TYPE '+HFN_TYPE+' -> Simulate (default) used')
        HFN_TYPE='SIMULATE'
    SIM_SRCS_BORDER_CUT=(str(SIM_SRCS_BORDER_CUT).strip().upper() in ('TRUE','1','YES','T'))
    SRCS_POSITION=str(SRCS_POSITION).upper()
    if SRCS_POSITION not in ('RANDOM','ORIGINAL','ORIGINAL_REP'):
        print('WARNING: unknown SRCS_POSITION '+SRCS_POSITION+' -> Random used')
        SRCS_POSITION='RANDOM'
    # SRCS_TYPE: Original -> the sources removed from the input image ('sources only') are
    # copied into the simulation. The AUTO machinery is used with all the sources at their original
    # positions (one-to-one population), so that their radial/elliptical patterns, noise halos and
    # bowls are attached to them as to simulated counterparts; the Gaussian models are then replaced
    # by the original pixels (see 'ADD simulated PSF-shaped sources')
    # four types: SIMPLEGAUSS -> all the sources simulated with the Gaussian models
    # of the catalog; FITTED -> the sources that the Gaussian models of the catalog do not describe are reproduced
    # with fitted multi-Gaussian models (src_multigauss_population()); REALISTIC -> as
    # FITTED, then every source with >= 2 components randomly deformed and flipped by 180 deg at random
    # (src_realistic_deform()); ORIGINAL -> all the sources copied, at the positions chosen with SRCS_POSITION.
    # Old names: SIMULATE (= SIMPLEGAUSS) and MIXED (= FITTED)
    SRCS_TYPE=str(SRCS_TYPE).strip().upper()
    if SRCS_TYPE in ('SIMULATE','MIXED'):
        print('WARNING: SRCS_TYPE=%s is an old name -> %s used (types: SimpleGauss, Fitted, Realistic, Original; in earlier versions '
              'Simulate meant what is now Fitted)' % (SRCS_TYPE, 'SimpleGauss' if SRCS_TYPE=='SIMULATE' else 'Fitted'))
        SRCS_TYPE='SIMPLEGAUSS' if SRCS_TYPE=='SIMULATE' else 'FITTED'
    if SRCS_TYPE not in ('ORIGINAL','SIMPLEGAUSS','FITTED','REALISTIC'):
        print('WARNING: unknown SRCS_TYPE '+SRCS_TYPE+' -> Realistic (default) used')
        SRCS_TYPE='REALISTIC'
    if SRCS_TYPE in ('FITTED','REALISTIC') and str(SRCS_SIM_METHOD).strip().upper()!='AUTO':
        print('WARNING: SRCS_TYPE=%s acts only in AUTO mode (the sources of the input image): with SRCS_SIM_METHOD=%s the sources are Gaussian models (SimpleGauss)'
              % (SRCS_TYPE, str(SRCS_SIM_METHOD)))
    if SRCS_TYPE=='ORIGINAL':
        if not ADD_SIM_SOURCES:
            print('WARNING: SRCS_TYPE=Original has no effect with ADD_SIM_SOURCES False (no sources in the simulation)')
        if str(SRCS_SIM_METHOD).strip().upper()!='AUTO':
            print('WARNING: SRCS_TYPE=Original: SRCS_SIM_METHOD=%s ignored (AUTO used: the original sources are injected one by one)'
                  % str(SRCS_SIM_METHOD))
        SRCS_SIM_METHOD='AUTO'
    # SIM_SRCS_PSF: PSF of the simulated sources (all SRCS_TYPE except Original)
    SIM_SRCS_PSF=str(SIM_SRCS_PSF).strip().upper()
    if SIM_SRCS_PSF not in ('BEAM','IMAGE','AUTO'):
        print('WARNING: unknown SIM_SRCS_PSF '+SIM_SRCS_PSF+' (Beam, Image or Auto) -> Auto used')
        SIM_SRCS_PSF='AUTO'
    if SRCS_TYPE=='ORIGINAL' and ADD_SIM_SOURCES and SIM_SRCS_PSF!='BEAM':
        print('WARNING: SRCS_TYPE=Original: SIM_SRCS_PSF=%s ignored (the sources are the original pixels; the beam is used where a PSF is needed)' % SIM_SRCS_PSF)


    ###################################################
    # Read reference image 
    ###################################################
    #...............................................
    # Check input image existence and read it
    #...............................................
    print("-----------------------------")
    print("Input image: " + INPUT_IMAGE )
    if not(os.path.isfile(INPUT_IMAGE)):
        print("NOT FOUND")
        print("-----------------------------")
        sys.exit(1)
    else:
        # get input image name and directory
        directory_ii, original_image_name = os.path.split(INPUT_IMAGE)
    #...............................................
    # Read original input (reference) image (data and header)
    #...............................................
    data_O, header_O = read_fits_image(INPUT_IMAGE)

    #...............................................
    # Compute flat reference image (CUBE --> 2D image)
    #...............................................
    NAXIS_KEEP=2
    NAXIS_REMOVE=0
    while np.shape(np.shape(data_O))[0]>NAXIS_KEEP:
        # Keep flattening while the cube becomes a 2D image instead of a cube
        data_O = np.sum(data_O, axis=0)
        NAXIS_REMOVE=NAXIS_REMOVE+1


    #...............................................
    # Cut out sub-image if required (when original image too big)
    #...............................................

    if PIX_X_MAX <0:
        PIX_X_MAX=np.shape(data_O)[0]

    if PIX_Y_MAX <0:
        PIX_Y_MAX=np.shape(data_O)[0]

    if CUTOUT:
        data, header = extract_subimage(data_O, header_O, PIX_X_MIN, PIX_X_MAX, PIX_Y_MIN, PIX_Y_MAX)
    else:
        data = data_O.copy()
        header = header_O.copy()
        # Free memory from original variables
        del data_O, header_O


    #...............................................
    # Update number of axes in the header
    #...............................................
    header["NAXIS"]=2
    # Remove additional axes from header (to prevent errors when writing 2d images)
    while NAXIS_REMOVE>0:
        keyw_rem="NAXIS"+str(NAXIS_REMOVE+2)
        header.pop(keyw_rem, None)
        NAXIS_REMOVE=NAXIS_REMOVE-1

    # get image WCS (from astropy.wcs import WCS)
    wcs=WCS(header)
    # Write flattened data and modified header to a new FITS file
    # NECESSARY TO GET AN APPROPRIATE HEADER FROM SEXTRACTOR
    img_flc="FLAT_"+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_flc, data, header, overwrite=True)
    ###################################################

    ###################################################
    # Compute relevant quantities directly from input image /input image header
    ###################################################
    # To be implemented

    ###################################################
    # Compute/read relevant quantities from image's header
    ###################################################
    # (before the masking of the problematic pixels, which needs the beam size)

    if IMG_PARAMS not in ('HEADER', 'USER', 'IMAGE'):
        print('ERROR: IMG_PARAMS must be Header, User or Image (found: %s)' % str(IMG_PARAMS))
        sys.exit(1)
    # PIX_SCALE_OK=False: no pixel scale available (IMG_PARAMS=User with USER_CDELT1/2
    # = 0, or IMG_PARAMS=Image with no pixel scale in the header): the processing is in pixels
    # anyway; sizes/scales are labelled in pixels (no arcsec) and no RA/Dec is written
    PIX_SCALE_OK=True
    beam_img=None
    if IMG_PARAMS=='HEADER':
        # Get keyword values from the header: the keywords of the configuration file first, then
        # the WCS / common keyword names
        CDELT1, CDELT2, BMAJ, BMIN, BPA = header_image_params(header, CDELT1_KEY, CDELT2_KEY, BMAJ_KEY, BMIN_KEY, BPA_KEY)
        if not (CDELT1 and CDELT2 and BMAJ and BMIN):
            print('ERROR: IMG_PARAMS=Header: %s not found in the header (configured keywords, WCS and common keyword names tried). Use IMG_PARAMS Image (beam measured on the image) or User.'
                  % ' and '.join(k_ for k_, v_ in (('pixel scale', CDELT1 and CDELT2), ('beam', BMAJ and BMIN)) if not v_))
            sys.exit(1)
    if IMG_PARAMS=='USER':
        # Read user provided parameters
        CDELT1 =USER_CDELT1 # Pixel scale along x [deg/pixel]
        CDELT2 =USER_CDELT2 # Pixel scale along y [deg/pixel]
        BMAJ   =USER_BMAJ   # Beam FWHM along major axis [deg] (PIXELS if USER_CDELT1/2 = 0)
        BMIN   =USER_BMIN   # Beam FWHM along minor axis [deg] (PIXELS if USER_CDELT1/2 = 0)
        BPA    =USER_BPA    # Beam position angle [deg]
        if not (CDELT1 and CDELT2):
            PIX_SCALE_OK=False
    if IMG_PARAMS=='IMAGE':
        # beam measured from the image itself (pixels, see measure_beam_from_image());
        # pixel scale read from the header only if present (used only for the labels in arcsec)
        beam_img=measure_beam_from_image(data)
        if beam_img is None:
            print('ERROR: IMG_PARAMS=Image: the beam could not be measured from the image (no compact source, noise autocorrelation not usable). Use IMG_PARAMS Header or User.')
            sys.exit(1)
        BPA=beam_img['pa']
        # pixel scale (and header beam, only for comparison) read as with IMG_PARAMS=Header
        CDELT1, CDELT2, hb_maj_, hb_min_, hb_pa_ = header_image_params(header, CDELT1_KEY, CDELT2_KEY, BMAJ_KEY, BMIN_KEY, BPA_KEY)
        if not (CDELT1 and CDELT2):
            PIX_SCALE_OK=False
        if PIX_SCALE_OK and hb_maj_ and hb_min_:
            print(' [beam] header beam, for comparison: %.3g x %.3g pix, PA %.1f deg' % (hb_maj_/abs(CDELT1), hb_min_/abs(CDELT2), (hb_pa_ or 0.) % 180.))

    if IMG_PARAMS=='IMAGE':
        FWHM_PIX_x=beam_img['fwhm_a']     # Beam FWHM along the major axis [pixels]
        FWHM_PIX_y=beam_img['fwhm_b']     # Beam FWHM along the minor axis [pixels]
        FWHM_PIX=(FWHM_PIX_x+FWHM_PIX_y)/2.
        if PIX_SCALE_OK:
            pix_scale_x=abs(CDELT1*3600); pix_scale_y=abs(CDELT2*3600)
            pix_scale=(pix_scale_x+pix_scale_y)/2.
            FWHM_x=FWHM_PIX_x*pix_scale_x; FWHM_y=FWHM_PIX_y*pix_scale_y
    elif PIX_SCALE_OK:
        # convert keyword values to to appropriate units (header,"CDELT2")# Pixel scale along y [deg]
        pix_scale_x=abs(CDELT1*3600)  # Pixel scale along x [arcsec/pixel]
        pix_scale_y=abs(CDELT2*3600)  # Pixel scale along y [arcsec/pixel]
        pix_scale=(pix_scale_x+pix_scale_y)/2. # Average Pixel scale [arcsec/pixel]
        FWHM_x=BMAJ*3600              # Beam FWHM-x [arcsec]
        FWHM_y=BMIN*3600              # Beam FWHM-y [arcsec]
        FWHM_PIX_x=FWHM_x/pix_scale_x # Beam FWHM-x [pixels]
        FWHM_PIX_y=FWHM_y/pix_scale_y # Beam FWHM-y [pixels]
        FWHM_PIX=((FWHM_x+FWHM_y)/2.)/pix_scale       # Average Beam FWHM [pixels]
    else:
        # IMG_PARAMS=User with no pixel scale: USER_BMAJ/USER_BMIN are in PIXELS
        FWHM_PIX_x=float(BMAJ); FWHM_PIX_y=float(BMIN)
        FWHM_PIX=(FWHM_PIX_x+FWHM_PIX_y)/2.
    if not PIX_SCALE_OK:
        # no angular units: internal placeholder 1 'arcsec'/pixel (the processing is in pixels;
        # only SEP's seeing parameter uses it); all sizes below are in pixels
        pix_scale_x=pix_scale_y=pix_scale=1.
        FWHM_x=FWHM_PIX_x; FWHM_y=FWHM_PIX_y
    FWHM=(FWHM_x+FWHM_y)/2.       # Average FWHM [arcsec] (pixels if PIX_SCALE_OK is False)
    FWHM_MAX=max(FWHM_x,FWHM_y)   # Maximum FWHM [arcsec] (pixels if PIX_SCALE_OK is False)
    FWHM_PIX_max=max(FWHM_PIX_x,FWHM_PIX_y)   # Maximum Beam FWHM [pixels]
    P_ANGLE=BPA                   # Beam position angle [deg]

    ###################################################
    # Create non-problematic version of the original (flattened) image
    ###################################################
    # Some pixel values (NaN and/or repeated weird values) can be problematic in some cases
    # For example, when applying SExtractor to remove the background or computing the rms.

    #...............................................
    # Identify and mask non valid pixels:
    # - Nan
    # - repeated (>5 times) pixels
    # - pixels below threshold selected using MIN_VAL
    # - pixels above threshold selected using MAX_VAL
    #...............................................
    # find Repeated pixels here
    Non_valid_pix_val,Non_valid_pix_times=find_repeated_floats(data,Nmin=5)

    #...............................................
    # CREATE 2 IMAGES WITH BAD PIXEL MASKED IN DIFFERENT WAYS:
    #...............................................

    #...............................................
    # IMAGE 1 : problematic pixels set to -99
    #...............................................
    # Identify and replace non weird pixel values
    Mask_P_val=-99 # np.min(data[np.where(np.isnan(data)==False)]) # Value associated to problematic pixels
    Masked_P_data=apply_reference_values(data, data, Non_valid_pix_val, Mask_P_val+np.zeros(np.size(Non_valid_pix_val)), nan_replacement=Mask_P_val, min_val=MIN_VAL, max_val=MAX_VAL, min_val_replacement=Mask_P_val, max_val_replacement=Mask_P_val)
    # The cores of real sources above MAX_VAL are not masked
    # (only the artefacts are), see source_like_regions()
    if MAX_VAL is not None:
        with np.errstate(invalid='ignore'):
            data_hi = np.isfinite(data) & (data > MAX_VAL) & ~np.isin(data, Non_valid_pix_val)
            other_bad = (Masked_P_data==Mask_P_val) & ~data_hi   # NaN, repeated, < MIN_VAL
        other_bad |= mask_uniform_3x3_members(np.where(other_bad, 0., data))  # outside the science area
        src_core_keep, n_hi_reg, n_hi_keep = source_like_regions(data, data_hi, other_bad, min(FWHM_PIX_x, FWHM_PIX_y), FWHM_PIX_max)
        Masked_P_data[src_core_keep] = data[src_core_keep]
        print('[MAX_VAL] %d regions above MAX_VAL=%g (%d pixels): %d source-like regions (%d pixels) are kept, the others are masked as problematic' % (n_hi_reg, MAX_VAL, int(np.sum(data_hi & ~other_bad)), n_hi_keep, int(np.sum(src_core_keep))))

    #...............................................
    # IMAGE 2 : problematic pixels set to 0
    #...............................................
    NPdata=np.copy(data)
    NPdata[Masked_P_data==Mask_P_val]=0
    # Create non problematic image with problematic pixels set to 0.
    # Write Non-problematic original image to a new FITS file
    img_NP="NP_"+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_NP, NPdata, header, overwrite=True)
    #-------------------------------------------------------------

    #...............................................
    # Identify pixels that are outside the scientifica area
    # (3x3 squares of pixels  with same value).
    # A mask is created:
    outside_SCI_A=mask_uniform_3x3_members(NPdata) #
    #...............................................

    #...............................................
    # Create Boolean Weighting Map
    img_BW_map="BW_map_"+original_image_name
    BW_map=np.copy(NPdata)
    BW_map[:]=1
    BW_map[outside_SCI_A]=0
    BW_map[Masked_P_data==Mask_P_val]=0
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_BW_map, BW_map, header, overwrite=True)
    #...............................................

    #...............................................
    # Weight map for the background and RMS maps computed with SEP.
    # Without it, the meshes that straddle the border of the science area mix valid
    # pixels with the zeros outside it: background pulled towards 0 and RMS going to ~0
    # (or even negative, spline overshoot) along the border. The flat noise
    # (noise/RMS) then explodes on the border pixels (up to 5e5 on the full L24 image),
    # its power spectrum is dominated by these spikes and the power-spectrum matching
    # of the simulated noise imposes a wrong (white) spectrum.
    # With the weight map the pixels with BW_map=0 (outside the science area and masked
    # pixels) are ignored by SEP and the border meshes are interpolated from the valid ones.
    # Used for bck1 and for the RMS map (meshes of 3 beams); not for bck2 (meshes of 1 beam:
    # border effect limited to 1-2 pixels, and SEP becomes extremely slow, see below).
    RMS_FLOOR_FRAC=0.1 # minimum RMS = RMS_FLOOR_FRAC * median RMS
    bkg_weight_kw=dict(WEIGHT_IMAGE=WORKDIR+'/'+ALL_IMG_PREFIX+img_BW_map, WEIGHT_TYPE="MAP_WEIGHT")
    #...............................................

    ###################################################


    ###################################################
    # Read Real sky image (if present) 
    ###################################################
    if (REAL_SKY_IMAGE==None or REAL_SKY_IMAGE==' '):
        REAL_SKY_IMAGE=None
        print ('------------------------------------------------------------')
        print ('No real sky image indicated to be added to simulated noise')
        print ('------------------------------------------------------------')
    if REAL_SKY_IMAGE!=None:
        # Check real sky image existence and read it
        print ('------------------------------------------------------------')
        print("Real Sky image: " + REAL_SKY_IMAGE )
        if not(os.path.isfile(REAL_SKY_IMAGE)):
            print("NOT FOUND")
            print("If you don't want to add a real sky to the simulation, set REAL_SKY_IMAGE")
            print("in the configuration file to None or leave the keyword void")
            print ('------------------------------------------------------------')
            sys.exit(1)
        else:
            print ('------------------------------------------------------------')
            # get real sky image name and directory
            # Split the working image file path into the directory and file name
            directory_rsi, real_sky_image_name = os.path.split(REAL_SKY_IMAGE)
            # Read real sky image (data_rsi and header_rsi)
            data_rsi, header_rsi = read_fits_image(REAL_SKY_IMAGE)
            # get image WCS (from astropy.wcs import WCS)
            wcs_rsi=WCS(header_rsi)


            # Compute flat real sky image CUBE --> 2D image

            # Compute flat real sky image CUBE --> 2D image
            flat_data_rsi = np.copy(data_rsi)
            while np.shape(np.shape(flat_data_rsi))[0]>2:
                # Keep flattening while the real sky is a 2D image instead of a cube
                flat_data_rsi = np.sum(flat_data_rsi, axis=0)


    ###################################################


    ###################################################
    # Flux distribution + power spectrum report
    # (original vs simulated components). Comparisons are
    # added along the run with PS_rep.add(...) and the PDF
    # is written at the end of the run.
    ###################################################
    PS_taper_pix=min(max(3.0, 2.0*FWHM_PIX_max), 0.05*min(np.shape(Masked_P_data)))
    PS_rep=PSReport(enabled=(PS_REPORT==True), valid_mask=(Masked_P_data!=Mask_P_val),
                    exclude_val=Mask_P_val, pix_scale=(pix_scale if PIX_SCALE_OK else None), beam_fwhm_pix=FWHM_PIX_max,
                    taper_pix=PS_taper_pix, nbins=40)
    # Power-spectrum matching settings (see match_power_spectrum())
    PS_MATCH_ITER=15     # IAAFT iterations
    PS_MATCH_SMOOTH=3.0  # smoothing of the 2D power spectra [Fourier modes]
    PS_valid=(Masked_P_data!=Mask_P_val)

    # print image parameters
    print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
    print("IMAGE technical details")
    print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")
    print("Image parameters (IMG_PARAMS):",IMG_PARAMS,("(beam measured from the image: "+beam_img['method']+")") if beam_img is not None else "")
    if PIX_SCALE_OK:
        print("Pixel scale x [arcsec/pixel]:",pix_scale_x)
        print("Pixel scale y [arcsec/pixel]:",pix_scale_y)
        print("Average Pixel scale [arcsec/pixel]:",pix_scale)
        print("FWHM (x) [arcsec]:",FWHM_x)
        print("FWHM (y) [arcsec]:",FWHM_y)
    else:
        print("Pixel scale: not available (sizes and scales in pixels, no RA/Dec in the catalogs)")
    print("FWHM (x) [pixels]:",FWHM_PIX_x)
    print("FWHM (y) [pixels]:",FWHM_PIX_y)
    print("Position angle [deg]:",P_ANGLE)
    print("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

    # SIM_SRCS_PSF (configuration file): PSF of the simulated sources (size factors, deconvolution,
    # multi-Gaussian models, injection), see src_psf_choice(); SPSF_* = beam of IMG_PARAMS unless the PSF measured
    # on the image is used. Only with simulated sources (ADD_SIM_SOURCES True, SRCS_TYPE Simulate)
    SPSF_a, SPSF_b, SPSF_pa = FWHM_PIX_x, FWHM_PIX_y, P_ANGLE
    spsf_note = None
    if ADD_SIM_SOURCES==True and SRCS_TYPE!='ORIGINAL' and SIM_SRCS_PSF!='BEAM' and IMG_PARAMS=='IMAGE':
        print(' [sources] SIM_SRCS_PSF=%s: with IMG_PARAMS Image the beam is already the PSF measured on the image: used for the sources' % SIM_SRCS_PSF)
    if ADD_SIM_SOURCES==True and SRCS_TYPE!='ORIGINAL' and SIM_SRCS_PSF!='BEAM' and IMG_PARAMS!='IMAGE':
        t_spsf_ = time.time()
        spsf_meas_ = measure_beam_from_image(data, verbose=False)
        spsf_ = src_psf_choice(spsf_meas_, FWHM_PIX_x, FWHM_PIX_y, P_ANGLE, mode=SIM_SRCS_PSF, n_sig=SRC_PSF_NSIG)
        if spsf_meas_ is not None and spsf_meas_.get('method')=='sources':
            print(' [sources] SIM_SRCS_PSF=%s: PSF measured on the image %.3g x %.3g pixels, PA %.1f deg (Gaussian fits of %d isolated compact sources, S/N > %g); beam (%s) %.3g x %.3g pixels, PA %.1f deg; '
                  'smallest eigenvalue of (PSF - beam) covariance: %s -> %s: %s (%.1f s)'
                  % (SIM_SRCS_PSF, spsf_meas_['fwhm_a'], spsf_meas_['fwhm_b'], spsf_meas_['pa'], spsf_meas_['n_used'], spsf_meas_['snr_min'], IMG_PARAMS, FWHM_PIX_x, FWHM_PIX_y, P_ANGLE % 180.,
                     ('%+.3g +- %.2g pixels^2' % (spsf_['lmin'], spsf_['lmin_se'])) if spsf_['lmin'] is not None else 'not estimable',
                     spsf_['txt'], 'MEASURED PSF used for the sources' if spsf_['measured'] else 'beam used for the sources', time.time() - t_spsf_))
            if SIM_SRCS_PSF=='IMAGE' and spsf_meas_['n_used'] < 3:
                print(' [sources] WARNING: SIM_SRCS_PSF=Image: PSF measured on %d source(s) only: if resolved (extended), the PSF is too large' % spsf_meas_['n_used'])
        else:
            print(' [sources] %sSIM_SRCS_PSF=%s: %s: beam used for the sources' % ('WARNING: ' if SIM_SRCS_PSF=='IMAGE' else '', SIM_SRCS_PSF, spsf_['txt']))
        if spsf_['measured']:
            SPSF_a, SPSF_b, SPSF_pa = spsf_['fwhm_a'], spsf_['fwhm_b'], spsf_['pa']
            spsf_note = ('Sources: modelled and injected with the PSF measured on the image (%.3g x %.3g pixels, PA %.1f deg; Gaussian fits of %d isolated compact sources) '
                         'instead of the beam (%.3g x %.3g pixels, PA %.1f deg): %s (SIM_SRCS_PSF=%s).'
                         % (SPSF_a, SPSF_b, SPSF_pa, spsf_meas_['n_used'], FWHM_PIX_x, FWHM_PIX_y, P_ANGLE % 180., spsf_['txt'], SIM_SRCS_PSF.capitalize()))
            PS_rep.add_note(spsf_note)
    SPSF_max = max(SPSF_a, SPSF_b)


    ###################################################
    # Create void simulated image
    ###################################################
    # create a new image, identical in size, but with all the values replaced by zeroes
    sim_data = np.zeros_like(data)

    ###################################################
    # Compute and save image PSF
    ###################################################
    # Size of the image that will contain the synthetic PSF
    xsize_PSF=max((round(5*FWHM_PIX_max),8)) # =data.shape[2]
    ysize_PSF=max((round(5*FWHM_PIX_max),8)) # =data.shape[3]
    PSF_img=get_gaussian_PSF(xsize_PSF,ysize_PSF,FWHM_PIX_x,FWHM_PIX_y,P_ANGLE)
    PSF_img_LARGE=np.copy(PSF_img)
    if ADD_SIM_SOURCES==True:
        x_PSF_stamp_L=np.min([np.shape(NPdata)[1]-1,xsize_PSF*SIM_SRCS_SIZE_MAX])
        y_PSF_stamp_L=np.min([np.shape(NPdata)[0]-1,ysize_PSF*SIM_SRCS_SIZE_MAX])
        # Sources are injected with the true beam (no pixel correction factor)
        PSF_img_LARGE=get_gaussian_PSF(x_PSF_stamp_L,y_PSF_stamp_L,SPSF_a,SPSF_b,SPSF_pa,pixel_correction=False)   # PSF of the sources (SIM_SRCS_PSF)
    if SHOW_PLOT==True:
        plt.imshow(PSF_img, cmap='gray')
        plt.title('Synthesized PSF (Beam)')
        # invert the y-axis (to make it consistent with visualization in ds9)
        plt.gca().invert_yaxis()
        plt.show()
    # SAVE PSF IMAGE TO A FILE
    data_PSF=PSF_img
    data_PSF_LARGE=PSF_img_LARGE # Used to simulate sources
    hdu_PSF = fits.PrimaryHDU(data_PSF,header) 
    hdu_PSF.header["COMMENT"] = "This is a simulated PSF created using "+ Name+" "+Version+" "+Developer+" "+Years
    hdu_PSF.header["COMMENT"] = "The image from which this PSF is computed is"
    hdu_PSF.header["COMMENT"] = original_image_name
    img_PSF='PSF_sim_'+original_image_name
    hdu_PSF.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_PSF, overwrite=True)


    ##################################################
    # Compute large scale background img (SExtractor)
    ##################################################
    mean_FWHM=np.mean([FWHM_PIX_x,FWHM_PIX_y])
    filter_name=get_filter_name(mean_FWHM) 
    img_bck1='bck1_'+original_image_name
    #-------------------------------------------------
    # SET BACKGROUND SCALE HERE:
    BACK_SIZE_LS=3*FWHM_PIX # 4*FWHM_PIX # increase to increase the scale over which the bck is computed
    BACK_FILTERSIZE=2 #3 (higher values to smooth the background more)
    #-------------------------------------------------
    # large-scale background (bck1): compute_bck1_ls()
    data_bck1, header_bck1, data_source_res1, data_bck1_99 = compute_bck1_ls(WORKDIR+'/'+ALL_IMG_PREFIX+img_NP, WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1,
                                                                             filter_name, pix_scale, FWHM_PIX_x, FWHM_PIX_y, BACK_SIZE_LS, BACK_FILTERSIZE, bkg_weight_kw,
                                                                             data, Masked_P_data, Mask_P_val, outside_SCI_A, PSF_img, LS_BCK_TH_P, SHOW_PLOT=SHOW_PLOT)
    #-------------------------------------------------------------

    ##################################################
    # Compute LS background - subtracted img
    ##################################################
    #-------------------------------------------------
    data_bck1_sub=NPdata-data_bck1
    header_bck1_sub=header#_bck1
    #-------------------------------------------------
    if SHOW_PLOT==True:
        plt.imshow(np.log(data_bck1_sub-1.01*np.min(data_bck1_sub)), cmap='gray')
        plt.title("log(Image WITHOUT Large scale BCK)")
        # invert the y-axis (to make it consistent with visualization in ds9)
        plt.gca().invert_yaxis()
        plt.show()

    # Save bck-sub img to a file
    img_bck1_sub='bck1_sub_'+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_sub, data_bck1_sub, header_bck1, overwrite=True)
    ##################################################


    ###################################################
    # Replace sources with patches in [image-bck] 
    ###################################################
    # opt B will compute Fourier Transform of image-sources
    # Run sextractor to compute the image without sources
    img_nosrcs1='nosrcs_'+original_image_name

    # RUN SEXTRACTOR ON BACKGROUND SUBTRACTED IMAGE

    #--------------------------------------------------------------------------------
    # BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG
    #--------------------------------------------------------------------------------
    # BUG: Source Extractor (version 2.25.0 doesn't seem to take into
    #      account the DETECT_MINAREA parameter when computing the
    #      CHECKIMAGE "-OBJECTS" (image with no sources). This is not the case
    #      when computing, instead, the CHECKIMAGE "OBJECTS".
    #--------------------------------------------------------------------------------
    # BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG BUG
    #--------------------------------------------------------------------------------


    for rep_extraction_pass in (0, 1):
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # POINT LIKE SOURCES
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # higher threshold in sigma, smaller minimum area [pixels] for detection
        img_srcs_only1='srcs_only1_'+original_image_name
        out_cat_compact_srcs_name=WORKDIR+'/'+ALL_IMG_PREFIX+'cat_compact_srcs_'+original_image_name
        # Soglie testate:
        # 4 - Default originale fino alla v1.0.3: non estrae abbastanza sorgenti nelle immagini ottiche/IR
        # 3 - Meglio di 4, ma non estrae abbastanza sorgenti, ancora
        # 2 - Ok nelle immagini ottiche(IR, ma estrae alcuni blob di rumore nelle immagini dei calibratori (cioè particolarmente noisy)
        # 2.5 - Seems ok for most applications, so far

        run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_sub,WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only1, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=2.5, ANALYSIS_THRESH=2.5,DETECT_MINAREA_BEAM=0.5,keep_cat=False, cat_name=out_cat_compact_srcs_name, **bkg_weight_kw)
        data_srcs_only1, header_srcs_only1 = read_fits_image(WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only1)
        no0idx1=np.where(data_srcs_only1 != 0)
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#


        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # EXTENDED SOURCES
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # lower threshold in sigma, larger minimum area [pixels] for detection
        img_srcs_only2='srcs_only2_'+original_image_name
        out_cat_extended_srcs_name=WORKDIR+'/'+ALL_IMG_PREFIX+'cat_extended_srcs_'+original_image_name
        run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_sub,WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only2, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=1.25, ANALYSIS_THRESH=1.25,DETECT_MINAREA_BEAM=5.0,keep_cat=False, cat_name=out_cat_extended_srcs_name, **bkg_weight_kw)
        data_srcs_only2, header_srcs_only2 = read_fits_image(WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only2)
        no0idx2=np.where(data_srcs_only2 != 0)
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#

        # Remove very extended sources
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # VERY EXTENDED SOURCES (RESIDUALS)
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        # Areas identified as background residuals in the bck map
        # are considered sources not originally extracted in the map.
        no0idx3=np.where(data_source_res1>0)
        data_srcs_only3=np.copy(data_srcs_only2)
        data_srcs_only3[:]=0.
        data_srcs_only3[no0idx3]=data_bck1_sub[no0idx3]
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#
        #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#

        ves_only3_=np.zeros(np.shape(data_srcs_only3), dtype=bool)
        n3_=int(np.sum(data_srcs_only3!=0))
        data_srcs_only3, ves_only3_ = ves_positive(data_srcs_only3, (data_srcs_only1!=0) | (data_srcs_only2!=0), data_bck1_sub, np.sqrt(FWHM_PIX_x*FWHM_PIX_y))
        print(' [sources] Very extended residuals: %d pixels, %d not detected by the source extraction, %d of them not positive: left in the background'
              % (n3_, int(np.sum(ves_only3_)), n3_-int(np.sum(data_srcs_only3!=0))))
        # Save very extended sources identified to a file
        img_srcs_only3='srcs_only3_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only3, data_srcs_only3, header, overwrite=True)
            #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#

        #-------------------------------------------------------------
        # Create image with all the sources
        data_srcs_only=np.copy(data_srcs_only1)
        where_srcs_2=np.where(data_srcs_only2!=0)
        where_srcs_3=np.where(data_srcs_only3!=0)
        data_srcs_only[where_srcs_2]=data_srcs_only2[where_srcs_2]
        data_srcs_only[where_srcs_3]=data_srcs_only3[where_srcs_3]
        img_srcs_only='srcs_only_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only, data_srcs_only, header, overwrite=True)
        #-------------------------------------------------------------

        if rep_extraction_pass==1:
            break
        #-------------------------------------------------------------
        # RADIAL AND ELLIPTICAL PATTERNS (REP)
        # Isolated here, on the image after the subtraction of bck1 only, with the sources
        # masked (excluded from the strip averages; the patterns are also evaluated on their
        # pixels), BEFORE the hole filling, bck2 and HFN, which otherwise absorb most of them.
        # The patterns are subtracted from data_bck1_sub, so that all the
        # following components (source-free image, bck2, HFN, noise) are pattern-free; they
        # are added to the final simulated image (REP_TYPE: original or simulated).
        # The source maps are not modified (the sources are isolated in the same way from
        # the final simulation, which contains the patterns, for the PS report).
        rep_rad_orig=np.zeros_like(data_bck1_sub)
        rep_ell_orig=np.zeros_like(data_bck1_sub)
        rep_second_pass=False
        rep_kernels={}
        rep_kernels_meas={}
        rep_kernel_zone={}   # core radius and extent of the average kernel of each kind
        rep_thr_abs=np.inf
        rep_thr_kind={'RAD': np.inf, 'ELL': np.inf}
        rep_done=[]
        #-------------------------------------------------------------
        #.............................................................
        # Patterns centred on the bright sources, which
        # are their cause (residual sidelobes / calibration artefacts, linear in the flux of
        # the source). For each 'cause' source (peak > REP_SRC_SNR x noise, at most REP_SRC_CAP,
        # brightest first, until the patterns are no longer detected) the patterns are isolated
        # in a box of REP_RMAX_FWHM beams around it (rep_isolate_on_sources()), with a light
        # source mask (cores of the cause sources and compact sources brighter than
        # REP_MASK_SNR x noise: the full source map of the first extraction also contains the
        # positive peaks of the rings near the bright sources, detected as extended sources).
        # A pattern kernel per unit flux is built for radial and elliptical patterns
        # (rep_build_kernel(): patterns / flux of the source, flux^2-weighted average over the
        # sources), extended with a model where it was not measured (rep_extend_kernel()), and
        # applied to the simulated sources by convolution (pattern of a simulated source =
        # its flux x kernel, at its position). The patterns are subtracted here and the source
        # extraction is repeated on the pattern-subtracted image (second pass), so that the
        # peaks of the rings are no longer taken as sources.
        if RAD_PATT_ISOLATE == True or ELL_PATT_ISOLATE == True or IMG_RAD == True or (IMG_ELL == True):
            print('\n Isolating radial/elliptical patterns around the bright sources... \n')
            from scipy.ndimage import maximum as ndi_maximum
            rep_out_mask=(Masked_P_data!=Mask_P_val) & (BW_map>0)
            rep_half_len=0.5*REP_STRIP_LENGTH*int(FWHM_PIX_max)
            rep_rmax=REP_RMAX_FWHM*FWHM_PIX_max
            rep_cand, rep_noise_sig = rep_select_sources(data_srcs_only, data_bck1_sub, rep_out_mask & (data_srcs_only==0),
                                                         snr_min=REP_SRC_SNR, n_max=(REP_SRC_CAP), fwhm=FWHM_PIX_max,
                                                         beam_area=np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y)
            if len(rep_cand)>0:
                rep_thr_abs=REP_SRC_SNR*rep_noise_sig
                rep_thr_kind={'RAD': rep_thr_abs, 'ELL': rep_thr_abs}
            print(' [REP] noise sigma %.3g; candidate cause sources (peak > %.3g%s): %s' % (rep_noise_sig, REP_SRC_SNR*rep_noise_sig if not np.isfinite(rep_thr_abs) else rep_thr_abs,
                  ', examined in order of peak until the patterns are no longer detected',
                  ', '.join('(x=%d, y=%d, peak %.3g = %.0f sigma)' % (c_['x'], c_['y'], c_['peak'], c_['peak']/rep_noise_sig) for c_ in rep_cand) if rep_cand else 'none'))
            # compact sources masked only if brighter than REP_MASK_SNR x the LOCAL
            # rms (which includes the patterns): close to a bright source many peaks of the
            # rings exceed REP_MASK_SNR x noise and were masked (inner rings not isolated);
            # the segments of the cause sources are not masked (only their cores)
            lab_r, n_r = ndi_label(data_srcs_only1!=0)
            if n_r>0:
                from scipy.ndimage import maximum_position as ndi_maxpos_r
                idx_r=np.arange(1, n_r+1)
                pk_r=np.atleast_1d(ndi_maximum(data_srcs_only1, lab_r, idx_r))
                pp_r=ndi_maxpos_r(data_srcs_only1, lab_r, idx_r)
                v_r=(rep_out_mask & (data_srcs_only==0)).astype(float)
                sm_r=3.*rep_half_len
                loc_rms=np.sqrt(_smooth_large(np.where(v_r>0, data_bck1_sub, 0.)**2, sm_r)/np.maximum(_smooth_large(v_r, sm_r), 1e-6))
                loc_rms=np.maximum(loc_rms, rep_noise_sig)
                cause_lab=set(int(lab_r[c_['y'], c_['x']]) for c_ in rep_cand)
                keep_r=[i_+1 for i_ in range(n_r) if (pk_r[i_]>REP_MASK_SNR*loc_rms[int(pp_r[i_][0]), int(pp_r[i_][1])]) and (i_+1) not in cause_lab]
                rep_bright=np.isin(lab_r, keep_r)
            else:
                rep_bright=np.zeros(data_bck1_sub.shape, dtype=bool)
            # core of each cause source: disc where its beam profile exceeds 3 x
            # noise (point sources) UNION its emission = connected region around the peak
            # above max(3 x noise, REP_CORE_FRAC x peak) in the source map, dilated by 1 FWHM
            # (extended cause sources: their emission must not enter the strip averages; the
            # peaks of the rings around a point source are well below 1% of its peak and are
            # not masked). r_core (zero patterns inside) enlarged accordingly.
            # computed in a box of half size rep_rmax around each source (up to
            # REP_SRC_CAP candidates)
            rep_core=np.zeros(data_bck1_sub.shape, dtype=bool)
            ny_r, nx_r = data_bck1_sub.shape
            hb_r=int(np.ceil(rep_rmax))
            for c_ in rep_cand:
                ya_, yb_ = max(0, c_['y']-hb_r), min(ny_r, c_['y']+hb_r+1)
                xa_, xb_ = max(0, c_['x']-hb_r), min(nx_r, c_['x']+hb_r+1)
                yy_r, xx_r = np.indices((yb_-ya_, xb_-xa_))
                cy_, cx_ = c_['y']-ya_, c_['x']-xa_
                disc_=(np.hypot(xx_r-cx_, yy_r-cy_)<c_['r_core'])
                lev_=max(3.*rep_noise_sig, REP_CORE_FRAC*c_['peak'])
                lab_c, n_c = ndi_label(data_srcs_only[ya_:yb_, xa_:xb_]>lev_)
                emis_=np.zeros_like(disc_)
                if n_c>0 and lab_c[cy_, cx_]>0:
                    emis_=binary_dilation(lab_c==lab_c[cy_, cx_], iterations=max(1, int(round(FWHM_PIX_max))))
                    r_em=np.max(np.hypot(xx_r[emis_]-cx_, yy_r[emis_]-cy_))
                    c_['r_core']=max(c_['r_core'], float(r_em)+0.5*FWHM_PIX_max)
                rep_core[ya_:yb_, xa_:xb_]|=(disc_ | emis_)
            rep_valid_early=rep_out_mask & ~rep_bright & ~rep_core
            rep_done=[]
            if len(rep_cand)>0:
                # random positions of the significance
                # reference: valid pixels farther than 3 FWHM from the masked sources/cores and
                # from the borders of the valid area
                rep_rc_allowed=distance_transform_edt(np.pad(rep_valid_early, 1))[1:-1, 1:-1] > 3.*FWHM_PIX_max
                # Random generator of the pattern analysis (isolation
                # weighting copies, random positions of the significance reference)
                import zlib
                rep_seed=zlib.crc32(np.ascontiguousarray(np.nan_to_num(np.asarray(data_bck1_sub, dtype=np.float32))).tobytes())
                rep_rng=np.random.default_rng(rep_seed)
                print(' [REP] analysis random generator seeded from the image (seed %d): same image -> same patterns and decisions' % rep_seed)
                # The bowls are measured BEFORE the patterns, which are isolated
                # on the image without them: the mean profile of the rings around a source belongs to its bowl (measured
                # again after the second extraction, on the image minus the patterns), the patterns have the rest
                rep_img_=data_bck1_sub
                if (ADD_SIM_SOURCES == True and str(SRCS_SIM_METHOD).upper() == 'AUTO' and (SRCS_TYPE != 'ORIGINAL' or SRCS_POSITION != 'ORIGINAL')):
                    import zlib
                    bowl0_=src_bowl_population(np.where(rep_out_mask, data_bck1, 0.), np.where(rep_out_mask, data_bck1_sub, 0.), np.where(ves_only3_, 0., data_srcs_only), rep_out_mask,
                                          (FWHM_PIX_x, FWHM_PIX_y, P_ANGLE),
                                          rng=np.random.default_rng(zlib.crc32(np.ascontiguousarray(np.nan_to_num(np.asarray(data_bck1_sub, dtype=np.float32))).tobytes()) ^ 0x5AC))
                    if bowl0_ is not None and bowl0_['items']:
                        rep_img_=np.where(rep_out_mask, data_bck1_sub-bowl0_['D2'], data_bck1_sub)
                        print(' [REP] patterns isolated on the image without the bowls (%s)' % bowl0_['lines'][0])
                rep_rad_orig, rep_ell_orig, rep_done, rep_examined = rep_isolate_on_sources(rep_img_, rep_valid_early, rep_out_mask, rep_cand,
                                                                              (RAD_PATT_ISOLATE==True or IMG_RAD==True), (ELL_PATT_ISOLATE==True or IMG_ELL==True),
                                                                              rep_half_len, FWHM_PIX_x, FWHM_PIX_y, P_ANGLE, PSF_img, rep_rmax,
                                                                              n_stop=REP_SRC_STOP, amp_tol=REP_SRC_AMP,
                                                                              factor=(REP_NULL_FACTOR),
                                                                              n_rc=REP_NULL_NRC, n_rc_min=REP_NULL_NRC_MIN,
                                                                              rc_spacing=REP_NULL_SPACING, rc_excl=REP_NULL_EXCL, rc_allowed=rep_rc_allowed,
                                                                              n_null_fb=REP_NULL_N_FB, rc_annuli=REP_NULL_ANNULI,
                                                                              iso_navg=REP_ISO_NAVG, rng=rep_rng, rc_sectors=REP_NULL_SECTORS, null_debias_nrc=REP_NULL_DEBIAS_NRC, null_debias_navg=REP_NULL_DEBIAS_NAVG)
                # threshold of each kind of pattern: between the faintest source with
                # detected patterns of that kind and the next (fainter) examined source,
                # where they were not detected (geometric mean); REP_SRC_SNR x noise if no
                # fainter source was examined. Sources above it: patterns measured, or
                # predicted with the kernel; simulated sources above it: kernel patterns
                # (not exactly at the peak of the faintest detection: the simulated
                # counterpart of that source can be slightly fainter)
                for kind_ in ('RAD', 'ELL'):
                    pk_d=[e_['peak'] for e_ in rep_examined if e_[kind_][1]]
                    if not pk_d:
                        rep_thr_kind[kind_]=np.inf
                        continue
                    pk_n=[e_['peak'] for e_ in rep_examined if e_[kind_][0] and not e_[kind_][1] and e_['peak']<min(pk_d)]
                    rep_thr_kind[kind_]=np.sqrt(min(pk_d)*max(pk_n)) if pk_n else min(min(pk_d), REP_SRC_SNR*rep_noise_sig)
                rep_thr_abs=min(rep_thr_kind.values())
                print(' [REP] patterns detected around %d of the %d examined sources; threshold (between the faintest source with detected patterns and the next examined one): radial %s, elliptical %s'
                      % (len(rep_done), len(rep_examined), ('%.3g (%.0f sigma)' % (rep_thr_kind['RAD'], rep_thr_kind['RAD']/rep_noise_sig)) if np.isfinite(rep_thr_kind['RAD']) else 'none',
                         ('%.3g (%.0f sigma)' % (rep_thr_kind['ELL'], rep_thr_kind['ELL']/rep_noise_sig)) if np.isfinite(rep_thr_kind['ELL']) else 'none'))
            if IMG_RAD==True:
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'Radial_Patterns_'+original_image_name, rep_rad_orig, header, overwrite=True)
            if IMG_ELL==True:
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'Elliptical_Patterns_'+original_image_name, rep_ell_orig, header, overwrite=True)
            if RAD_PATT_ISOLATE!=True:
                rep_rad_orig[:]=0.
            if ELL_PATT_ISOLATE!=True:
                rep_ell_orig[:]=0.
            # pattern kernels per unit flux (measured, extended with the model; simulated version
            # with REP_TYPE=Simulate), band-limited
            for kind_, flag_ in (('RAD', RAD_PATT_ISOLATE==True), ('ELL', ELL_PATT_ISOLATE==True)):
                if not flag_:
                    continue
                k_, cov_, rc_ = rep_build_kernel(rep_done, kind_, rep_rmax)
                # extent of the patterns: the largest among the sources
                rl_all_=[d_.get('rlim', {}).get(kind_) for d_ in rep_done if d_['sig_r' if kind_=='RAD' else 'sig_e']]
                rl_k_=None if (not rl_all_ or any(r_ is None for r_ in rl_all_)) else max(rl_all_)
                if not np.any(k_):
                    continue
                # measured kernel extended with the model (used also to predict, in the original
                # image, the patterns of the other sources above the threshold, see below)
                km_=rep_extend_kernel(k_, cov_, kind_, FWHM_PIX_x/FWHM_PIX_y, P_ANGLE, FWHM_PIX_max, rc_, simulate=False, sim_clip=REP_SIM_CLIP, ell_arc=REP_SIM_ELL_ARC, r_lim=rl_k_)
                rep_kernels_meas[kind_]=km_
                ke_=rep_extend_kernel(k_, cov_, kind_, FWHM_PIX_x/FWHM_PIX_y, P_ANGLE, FWHM_PIX_max, rc_, simulate=True, sim_clip=REP_SIM_CLIP, ell_arc=REP_SIM_ELL_ARC, r_lim=rl_k_) if REP_TYPE=='SIMULATE' else km_
                if REP_TYPE=='SIMULATE':
                    # rms of the simulated kernel restored to that of the measured kernel in
                    # the measured region
                    if np.std(ke_[cov_])>0:
                        ke_=ke_*np.std(k_[cov_])/np.std(ke_[cov_])
                rep_kernels[kind_]=ke_
                rep_kernel_zone[kind_]=(rc_, rl_k_)
                print(' [REP] %s pattern kernel: measured over %.0f%% of its area (radius %d pix), rms per unit flux %.3g (measured) -> %.3g (%s)'
                      % ('radial' if kind_=='RAD' else 'elliptical', 100.*np.mean(cov_[np.hypot(*np.meshgrid(np.arange(k_.shape[1])-k_.shape[1]//2, np.arange(k_.shape[0])-k_.shape[0]//2))<=rep_rmax]),
                         int(rep_rmax), np.std(k_[cov_]), np.std(ke_), 'simulated' if REP_TYPE=='SIMULATE' else 'extended with the model'))
                if DEBUG==True:
                    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'REP_kernel_'+kind_+'_'+original_image_name, ke_, overwrite=True)
            # Pattern kernel of EACH source with detected patterns
            # (its patterns per unit flux, extended with the model where not measured;
            # simulated version with REP_TYPE=Simulate, same rms where measured). Attached to
            # its own simulated counterpart without flux scaling; used, for the source nearest
            # in flux, for the other sources above the threshold (original and simulation)
            if len(rep_kernels_meas) > 0:
                for d_ in rep_done:
                    d_['kern_meas']={}; d_['kern_sim']={}
                    amp_=[]
                    for kind_, key_ in (('RAD','sig_r'), ('ELL','sig_e')):
                        if kind_ not in rep_kernels_meas or not d_[key_]:
                            continue
                        k_, cov_, rc_ = rep_build_kernel([d_], kind_, rep_rmax)
                        if not np.any(k_):
                            continue
                        km_=rep_extend_kernel(k_, cov_, kind_, FWHM_PIX_x/FWHM_PIX_y, P_ANGLE, FWHM_PIX_max, rc_, simulate=False, sim_clip=REP_SIM_CLIP, ell_arc=REP_SIM_ELL_ARC, r_lim=d_.get('rlim', {}).get(kind_))
                        ks_=km_
                        if REP_TYPE=='SIMULATE':
                            ks_=rep_extend_kernel(k_, cov_, kind_, FWHM_PIX_x/FWHM_PIX_y, P_ANGLE, FWHM_PIX_max, rc_, simulate=True, sim_clip=REP_SIM_CLIP, ell_arc=REP_SIM_ELL_ARC, ell_arc_restore=REP_SIM_ELL_ARC_RESTORE, r_lim=d_.get('rlim', {}).get(kind_))
                            if np.std(ks_[cov_])>0:
                                ks_=ks_*np.std(k_[cov_])/np.std(ks_[cov_])
                        d_['kern_meas'][kind_]=km_
                        d_['kern_sim'][kind_]=ks_
                        pat_=d_['rad'] if kind_=='RAD' else d_['ell']
                        amp_.append('%s %.3g' % ('radial' if kind_=='RAD' else 'elliptical', np.std(pat_[d_['om']])/d_['flux_norm']))
                    if amp_:
                        print(' [REP] own pattern kernel of the source at (x=%d, y=%d), peak %.3g (%.0f sigma); amplitude per unit flux (rms of its patterns / (peak x beam area)): %s'
                              % (d_['x'], d_['y'], d_['peak'], d_['peak']/rep_noise_sig, ', '.join(amp_)))
            # Patterns of the OTHER sources above the same threshold (not used to measure the
            # kernel, or without significant patterns of that kind): predicted with the
            # measured kernel (weight peak x beam area at the peak position) and subtracted
            # as well, so that the decomposition of the original image is consistent with
            # the simulation, where the kernel is applied to all the simulated sources above
            # the threshold (otherwise their patterns are counted twice: in the noise and as
            # added patterns; MKAT: x1.8 at > 4 beams)
            if len(rep_kernels_meas)>0 and np.isfinite(rep_thr_abs):    # (per-kind threshold rep_thr_kind)
                lab_a, n_a = ndi_label(data_srcs_only!=0)
                if n_a>0:
                    from scipy.ndimage import maximum_position as ndi_maxpos
                    idx_a=np.arange(1, n_a+1)
                    pk_a=np.atleast_1d(ndi_maximum(data_srcs_only, lab_a, idx_a))
                    ps_a=ndi_maxpos(data_srcs_only, lab_a, idx_a)
                    beam_area_=np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
                    for kind_ in rep_kernels_meas:
                        # delta maps per kernel: -1 = average kernel,
                        # j = own kernel of the j-th source of rep_done nearest in flux ('OWN')
                        dmaps={}
                        for i_ in np.where(pk_a>=rep_thr_kind[kind_])[0]:
                            yp, xp = int(ps_a[i_][0]), int(ps_a[i_][1])
                            measured=any(d_['x']==xp and d_['y']==yp and (d_['sig_r'] if kind_=='RAD' else d_['sig_e']) for d_ in rep_done)
                            if not measured:
                                j_=rep_nearest_source(rep_done, kind_, pk_a[i_]*beam_area_)
                                j_=-1 if j_ is None else j_
                                dmaps.setdefault(j_, np.zeros(data_bck1_sub.shape))[yp, xp]+=pk_a[i_]*beam_area_
                        dmap=sum(dmaps.values()) if dmaps else np.zeros(data_bck1_sub.shape)
                        if np.any(dmap):
                            pred=np.zeros(data_bck1_sub.shape)
                            for j_, dm_ in dmaps.items():
                                pred+=scipy.signal.fftconvolve(dm_, rep_kernels_meas[kind_] if j_<0 else rep_done[j_]['kern_meas'][kind_], mode='same')
                            pred=np.where(rep_out_mask, pred, 0.)
                            if kind_=='RAD' and RAD_PATT_ISOLATE==True:
                                rep_rad_orig=rep_rad_orig+pred
                            if kind_=='ELL' and ELL_PATT_ISOLATE==True:
                                rep_ell_orig=rep_ell_orig+pred
                            print(' [REP] %s patterns of %d other sources above the threshold predicted with the %s and subtracted (rms %.3g)'
                                  % ('radial' if kind_=='RAD' else 'elliptical', int(np.sum(dmap>0)),
                                     'patterns of the source nearest in flux (scaled by the flux ratio)', np.std(pred[rep_out_mask])))
            if np.any(rep_rad_orig) or np.any(rep_ell_orig):
                data_bck1_sub=data_bck1_sub-np.where(rep_out_mask, rep_rad_orig+rep_ell_orig, 0.)
                rep_second_pass=True
                if DEBUG==True:
                    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'bck1_REP_sub_'+original_image_name, data_bck1_sub, header, overwrite=True)
        #.............................................................
        if not rep_second_pass:
            break
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_sub, data_bck1_sub, header_bck1, overwrite=True)
        print(' [REP] second source extraction, on the pattern-subtracted image')


    #-------------------------------------------------------------
    # Local background of the brightest sources (bowls, over-subtraction around
    # them) treated as part of the source: measured around each source (src_bowl_population()),
    # removed here from the large-scale background (bck1) and from image - bck1 (outside the source pixels), so
    # that it is neither simulated at the original position (bck1 simulated keeping its local features near their
    # place: dark 'hole' where the source was) nor erased by the patches, and added around the simulated
    # counterpart of the source (moved with it, see 'bowls' after the injection of the sources).
    # Only with simulated sources whose counterparts are the original ones (AUTO, one-to-one population)
    src_att_bg=None
    if (ADD_SIM_SOURCES == True and str(SRCS_SIM_METHOD).upper() == 'AUTO' and (SRCS_TYPE != 'ORIGINAL' or SRCS_POSITION != 'ORIGINAL')):
        t_ab_=time.time()
        import zlib
        valid_ab_=(Masked_P_data!=Mask_P_val) & (BW_map>0)
        # random generator of the reference positions seeded from the image: same image -> same decisions
        seed_ab_=zlib.crc32(np.ascontiguousarray(np.nan_to_num(np.asarray(data_bck1_sub, dtype=np.float32))).tobytes()) ^ 0x5AB
        # Bowls measured in beam-shaped rings
        smap_ab_=np.where(ves_only3_, 0., data_srcs_only)
        unif_=None
        if 'rep_examined' in locals() and rep_examined:
            unif_=rep_uniform_part(np.where(valid_ab_, data_bck1, 0.), np.where(valid_ab_, data_bck1_sub, 0.), smap_ab_, valid_ab_, (FWHM_PIX_x, FWHM_PIX_y, P_ANGLE),
                                   [(e_['x'], e_['y'], e_['peak']) for e_ in rep_examined], rng=np.random.default_rng(seed_ab_ ^ 0x5AD), n_stop=REP_SRC_STOP, bck1_scale=float(BACK_SIZE_LS)/float(FWHM_PIX))
        src_att_bg=src_bowl_population(np.where(valid_ab_, data_bck1, 0.)-(unif_['D1'] if unif_ is not None else 0.), np.where(valid_ab_, data_bck1_sub, 0.)-(unif_['D2'] if unif_ is not None else 0.),
                                       smap_ab_, valid_ab_, (FWHM_PIX_x, FWHM_PIX_y, P_ANGLE), rng=np.random.default_rng(seed_ab_),
                                       skip=[(i_['x'], i_['y']) for i_ in unif_['items']] if unif_ is not None else ())
        unif_meas_=np.zeros(np.shape(data_bck1))
        if src_att_bg is not None and unif_ is not None:
            src_att_bg['D1']=src_att_bg['D1']+unif_['D1']; src_att_bg['D2']=src_att_bg['D2']+unif_['D2']
            src_att_bg['items']=list(src_att_bg['items'])+unif_['items']
            unif_meas_=np.where(valid_ab_, unif_['D1']+unif_['D2'], 0.)
            print(' [REP] Uniform part (over the 360 degrees) of the patterns around %d source(s), replicated as it is around their simulated counterparts' % len(unif_['items']))
            for l_ in unif_['lines']:
                print('    '+l_)
        if src_att_bg is not None and src_att_bg['items'] and np.any(ves_only3_):
            unif_meas_=np.where(data_srcs_only!=0, 0., unif_meas_)
            # nothing under the sources: the total D1 + D2 is zero there, the bck1 share stays
            src_att_bg['D2']=np.where(data_srcs_only!=0, -src_att_bg['D1'], src_att_bg['D2'])
        if src_att_bg is not None and src_att_bg['items']:
            att_meas_=np.where(valid_ab_, src_att_bg['D1']+src_att_bg['D2'], 0.)   # bowls as measured (before the final control)
            data_bck1=np.where(valid_ab_, data_bck1-src_att_bg['D1'], data_bck1)
            data_bck1[Masked_P_data==Mask_P_val]=0
            data_bck1_99=np.copy(data_bck1)
            data_bck1_99[Masked_P_data==Mask_P_val]=Mask_P_val
            data_bck1_sub=np.where(valid_ab_, data_bck1_sub-src_att_bg['D2'], data_bck1_sub)
            # the source map keeps the values of image - bck1 on its pixels; the original one is kept for the
            # 'Sources only' comparison of the PS report (sources isolated with the same procedure from the final
            # simulation, which contains the attached background)
            data_srcs_only_iso=np.copy(data_srcs_only)
            data_srcs_only=np.where(data_srcs_only!=0, data_srcs_only-np.where(valid_ab_, src_att_bg['D2'], 0.), 0.)
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1, data_bck1, header_bck1, overwrite=True)
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_sub, data_bck1_sub, header_bck1, overwrite=True)
            # the bowls are a component of the image: written as an image of their own (as the
            # radial/elliptical patterns) and compared with the simulated ones in the PS report
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'Bowls_'+original_image_name,
                         np.where(valid_ab_, src_att_bg['D1']+src_att_bg['D2']-unif_meas_, Mask_P_val).astype(np.float32), header, overwrite=True)
            if np.any(unif_meas_):
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'Uniform_Patterns_'+original_image_name, np.where(valid_ab_, unif_meas_, Mask_P_val).astype(np.float32), header, overwrite=True)
        n_ab_=len(src_att_bg['items']) if src_att_bg is not None else 0
        print(' [sources] bowls measured in rings with the shape of the beam around the sources; removed from '
              'bck1 and from image - bck1 (image Bowls_*), added around the simulated counterparts (%.1f s)' % (time.time()-t_ab_))
        if src_att_bg is not None:
            for l_ in src_att_bg['lines']:
                print('    '+l_)
        else:
            print('    no source above 5 x noise, or too few pixels without sources: no bowl')
        if src_att_bg is not None and not src_att_bg['items']:
            src_att_bg=None
    #-------------------------------------------------------------

    # Bi-dimensional image
    data_nosrcs_A= np.copy(data_bck1_sub)
    data_nosrcs_A[no0idx1]= 0 # Point like sources
    data_nosrcs_A[no0idx2]= 0 # extended sources
    data_nosrcs_A[no0idx3]= 0 # very extended sources (residuals)


    # data cube
    data_nosrcs_B=np.copy(data_bck1_sub)
    data_nosrcs_B=data_nosrcs_A

    if DEBUG==True:
        header_nosrcs_B = header_srcs_only1
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs1, data_nosrcs_B, header_nosrcs_B, overwrite=True)


        #######################

    #---------------------------------------------------------------
    # Set problematic pixels (which position is found in the original map) of the image with no sources to -99.
    filled_image=np.copy(data_nosrcs_B) # img without sources
    filled_image[Masked_P_data==Mask_P_val]=Mask_P_val # Mask problematic pixels that should not be modified in the process
    #---------------------------------------------------------------

    n_max_iter=15
    # New methods: raised-cosine blending and apodization of the hole edges over one beam
    patch_blend='COSINE'
    patch_rng=np.random.default_rng()
    # Coherent HF patterns continued into the holes,
    # subtracted before the random patching and added back after it
    hf_coh=None
    valid_p=(Masked_P_data!=Mask_P_val)
    known_p=valid_p&(filled_image!=0)
    if np.any(valid_p&~known_p):
        hf_coh=hf_coherent_component(np.where(valid_p, filled_image, 0.), known_p, 1./(HFN_SCALE*FWHM_PIX), thr=SRC_PATCH_HF_THR, label='source patches')
        if hf_coh is not None:
            filled_image=np.where(known_p, filled_image-hf_coh, filled_image)
    for tt in range(n_max_iter):
        mask = np.zeros_like(filled_image) # Create a binary mask indicating regions to fill
        mask[filled_image == 0] = 1 #  zero values in the image (i.e., only the sources) will be filled
        # Fill zero regions with synthetic noise
        filled_image=fill_image_holes(filled_image, mask, patch_scale=2.5,n_pix_contour=3, ob_val=Mask_P_val , method=2, patch_spectrum='GLOBAL_PSD', blend_profile=patch_blend, taper_pix=FWHM_PIX_max, rng=patch_rng,
                                      blend_max=(SRC_PATCH_BLEND_FWHM*FWHM_PIX_max if (SRC_PATCH_BLEND_FWHM is not None and SRC_PATCH_BLEND_FWHM>0) else None))

        if np.size(mask[mask==1])==0 :
            print("MMMMMMMMMMMMMMM")
            print(tt, "breaked")
            print("MMMMMMMMMMMMMMM")
            break #tt=n_max_iter

    if hf_coh is not None:
        filled_image=np.where(Masked_P_data!=Mask_P_val, filled_image+hf_coh, filled_image)
    # Reset originally problematic pixels to 0.
    filled_image[Masked_P_data==Mask_P_val]=0.

    # Spectral ceiling: the source-free image can not have more power than the
    # original image (bck1-subtracted) at any scale. Excess power (e.g. at the
    # smallest scales, due to the edges of the holes) is removed.
    filled_image=limit_power_spectrum(filled_image, data_bck1_sub, (Masked_P_data!=Mask_P_val), smooth_modes=3.0, taper_pix=PS_taper_pix, label='source-free (patched) image')
    filled_image[Masked_P_data==Mask_P_val]=0.

    data_to_filter=np.copy(filled_image)

    # Save image with sources replaced by patches to a file
    img_nosrcs_patch='nosrcs_patch_'+original_image_name

    img_nosrcs_patch_save=np.copy(data_to_filter)
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_patch, img_nosrcs_patch_save, header, overwrite=True)


    # Save image with no sources and patches + bck to a file only for debugging purposes
    if DEBUG==True:
        img_nosrcs_patch_bck='nosrcs_patch_bck_'+original_image_name
        img_nosrcs_patch_bck_save=np.copy(data_to_filter)
        img_nosrcs_patch_bck_save=img_nosrcs_patch_bck_save+data_bck1
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_patch_bck, img_nosrcs_patch_bck_save, header, overwrite=True)

    ##################################################
    # Compute Small scale background (bck2)
    ##################################################
    # THIS OPERATION CAN NOT BE PERFORMED BEFORE, AS 
    # THE SMALL SCALE USED WOULD INTERFERE WITHE THE 
    # IDENTIFICATION OF THE SOURCES !

    # NOTE: no source residuals are assumed in this small scale background image.
    #       Large sources and sources residuals are already found in the large scale background
    #       and in the image itself (when sources are subtracted, a hole larger than the source itself is considered).
    #       Therefore, background excessed are not identified and fill_image_holes() is not used here.

    img_bck2='bck2_'+original_image_name # SMALL SCALE BCK
    BACK_SIZE_SS=1*FWHM_PIX # SMALL SCALE BACK SIZE
    #-------------------------------------------------
    # Run SExtractor here


    run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_patch, WORKDIR+'/'+ALL_IMG_PREFIX+img_bck2, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE=BACK_SIZE_SS,BACK_FILTERSIZE=2,img_type="BACKGROUND") # NOTE: no weight map here: with meshes of ~1 beam SEP interpolates the hundreds of thousands of empty meshes outside the science area very slowly (L24 full image: 1s -> 330s), and the border effect is limited to ~1 mesh (1-2 pixels)

    # read bck image for successive computations:
    data_bck2, header_bck2 = read_fits_image(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck2)
    # get image WCS (from astropy.wcs import WCS)
    wcs_bck2=WCS(header_bck2)
    #------------------------------------------------------------------
    # Non valid values (out of border) set to 0
    data_bck2[Masked_P_data==Mask_P_val]=0 #Mask_P_val

    data_to_filter = filled_image - data_bck2

    #-------------------------------------------------------------
    # Compute a different version of bck2 with non valid numbers and pixels out of borders set to -99
    # This version WILL NOT BE SAVED
    data_bck2_99=np.copy(data_bck2)
    data_bck2_99[Masked_P_data==Mask_P_val]=Mask_P_val


    ###################################################
    # COMPUTE High Frequency patterns (HFN = High Frequency Noise)
    ###################################################
    img_FFT_spect=WORKDIR+'/'+ALL_IMG_PREFIX+'mag_spectr_'+original_image_name
    img_filtered=get_hf_patterns(data_to_filter,HFN_SCALE*FWHM_PIX, show_imgs=SHOW_PLOT, save_spec_to_file=DEBUG, filename=img_FFT_spect)

    # Set originally problematic pixels (or out of bordder pixels) to 0.
    img_filtered[Masked_P_data==Mask_P_val]=0.

    # Save high frequency patterns to a file 
    img_HFN='HFN_'+original_image_name
    img_filtered_save=np.copy(img_filtered)
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_HFN, img_filtered_save, header, overwrite=True)

    # The source-free image + bck1 is nosrcs_patch_bck_* (it already contains the HF patterns, which are
    # extracted from it).


    ##################################################
    # Compute [ background_L & HF pattern ] subtracted img
    ##################################################
    # IMPORTANT: in this output image, some HFN residuals will be visible
    #            in correspondence of the identified sources.
    #            This is due to the fact that HFN patterns are extracted 
    #            everywhere, except on the sources themselves-
    #-------------------------------------------------
    data_bck1_HF_sub=data_bck1_sub-img_filtered
    header_bck1_HF_sub=header
    #-------------------------------------------------
    # Save [bck+HF pattern]-subtracted img to a file 
    img_bck1_HF_sub='bck1_HF_sub_'+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_bck1_HF_sub, data_bck1_HF_sub, header_bck1_HF_sub, overwrite=True)
    ##################################################


    ##################################################
    # Compute [ background, sources & HF pattern ] subtracted img
    # SOURCES REPLACED BY PATCHES!
    ##################################################
    #-------------------------------------------------
    data_nosrcs_bck1_HF_sub=img_nosrcs_patch_save-img_filtered_save
    header_nosrcs_bck1_HF_sub=header
    #-------------------------------------------------
    # Save [bck + sources + HF pattern] subtracted img to a file 
    img_nosrcs_bck1_HF_sub='nosrcs_bck1_HF_sub_'+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_bck1_HF_sub, data_nosrcs_bck1_HF_sub, header_nosrcs_bck1_HF_sub, overwrite=True)


    ##################################################
    # Compute [HF & sources ] subtracted img
    # SOURCES REPLACED BY PATCHES!
    ##################################################
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        # --------------------------------------------------
        data_nosrcs_HF_sub=data_nosrcs_bck1_HF_sub+data_bck1
        header_nosrcs_HF_sub=header
        # Save [sources + HF] subtracted img to a file 
        img_nosrcs_HF_sub='nosrcs_HF_sub_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_HF_sub,data_nosrcs_HF_sub ,header_nosrcs_HF_sub , overwrite=True)
    ##################################################


    ##################################################
    # Combined background (bck3 = bck1 + bck2)
    ##################################################
    # ------------------------------------------------
    # bck3: Background large sacale + small scale 
    data_bck3=data_bck1+data_bck2
    #-------------------------------------------------
    # Create a version of the same backgroun image with bad pixels (out of borders and non valid num) set to -99
    # This version WILL NOT BE SAVED!
    data_bck3_99=np.copy(data_bck3)
    data_bck3_99[Masked_P_data==Mask_P_val] = Mask_P_val    
    # ------------------------------------------------
    # SUBTRACT refined/small scale BCKground from img_nosrcs_bck1_HF_sub
    data_nosrcs_bck3_HF_sub=data_nosrcs_bck1_HF_sub-data_bck2 # data_bck2 NOT data_bck3! It is already bck1 subtracted!
    header_nosrcs_bck3_HF_sub=header
    #-------------------------------------------------
    # Create a version of the same image with bad pixels (out of borders and non valid num) set to -99
    # This version WILL NOT BE SAVED!
    data_nosrcs_bck3_HF_sub99=np.copy(data_nosrcs_bck3_HF_sub)
    data_nosrcs_bck3_HF_sub99[Masked_P_data==Mask_P_val] = Mask_P_val
    #-------------------------------------------------
    # Save [bck3 + sources + HF pattern] subtracted img to a file 
    img_nosrcs_bck3_HF_sub='nosrcs_bck3_HF_sub_'+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_bck3_HF_sub, data_nosrcs_bck3_HF_sub, header_nosrcs_bck3_HF_sub, overwrite=True)
    ##################################################


    ##################################################
    # Compute [ L+S scale background, sources ] subtracted img
    # HF patterns are kept
    # SOURCES REPLACED BY PATCHES!
    ##################################################
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        # --------------------------------------------------
        data_nosrcs_bck3_sub=img_nosrcs_patch_save-data_bck2
        header_nosrcs_bck3_sub=header
        # Save [bck3 + sources] subtracted img to a file 
        img_nosrcs_bck3_sub='nosrcs_bck3_sub_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_bck3_sub,data_nosrcs_bck3_sub ,header_nosrcs_bck3_sub , overwrite=True)
    ##################################################


    data_nosrcs_bck1_HF_sub=None # Not to be used anymore


    ########################################
    # DETECT RADIAL AND ELLIPTICAL PATTERNS
    ########################################
    # Detect radial and PSF-shaped (elliptical) patterns
    # from the image by averaging pixel values along strips
    # oriented radially or along ellipses concentrical with
    # the image itself. The size and width of the strips is 
    # set using the parameters here below. 
    # Narrower and/or shorter strips will be more sensitive 
    # to patterns but will also increase the possibility of
    # "allucination" artifacts.
    # Wider or longer strips will be less sensitive to
    # patterns but will be more stable over the possible 
    # introduction of "allucination" artifacts.
    # Increase the pattern detection threshold to reduce
    # artifacts.

    #-------------------------------------------------------------------
    # If radial or elliptical patterns are not computed, 
    # this image wil be used for the next steps of the process:
    img_nosrcs_bck3_HF_REP_sub='nosrcs_bck3_HF_sub_'+original_image_name
    data_nosrcs_bck3_HF_REP_sub=np.copy(data_nosrcs_bck3_HF_sub)
    #-------------------------------------------------------------------

    #------------------------------------------------------
    # PARAMETERS
    #------------------------------------------------------
    # Strips half length
    Strip_Half_length=0.5*REP_STRIP_LENGTH*int(FWHM_PIX_max) # default: 3 times the max FWHM in pixels
    # Strips half widths
    Strip_Half_width= 0.5 
    # Sigma threshold (consider patterns only when above this thresold)
    sigma_thresh=REP_THRESH # 1.25
    # Pixels used in the strip averages: valid pixels inside the science area
    REP_valid=(BW_map>0)
    #------------------------------------------------------

    #------------------------------------------------------
    # NAMES OF THE IMAGES WITH THE PATTERNS
    #------------------------------------------------------
    img_rad_pat_name='Radial_Patterns_'+original_image_name
    img_ell_pat_name='Elliptical_Patterns_'+original_image_name


    # Second estimate of the radial patterns, on the image after the subtraction of
    # the elliptical ones (the first radial estimate also contains part of the elliptical
    # patterns, and vice versa). Fast method only.


    ###################################################
    # finalize and save data_nosrcs_bck3_HF_REP_sub image
    ###################################################
    # ------------------------------------------------------------------------
    # Create new version (NOT SAVED!): same image with non valid numbers set
    # to -99. This version is called data_nosrcs_bck3_HF_REP_sub99 instead of
    # data_nosrcs_bck3_HF_REP_sub and it is used for successive normalization
    # steps
    # ------------------------------------------------------------------------
    data_nosrcs_bck3_HF_REP_sub99=np.copy(data_nosrcs_bck3_HF_REP_sub)
    data_nosrcs_bck3_HF_REP_sub99[Masked_P_data==Mask_P_val]=Mask_P_val
    # ------------------------------------------------------------------------
    # Save [bck3 + sources + HF pattern + radial res] subtracted img to a file 
    # ------------------------------------------------------------------------
    # Note: if no radial and/or elliptical patterns are subtracted, the image is
    #       identical to img_nosrcs_bck3_HF_sub
    img_nosrcs_bck3_HF_REP_sub='nosrcs_bck3_HF_REP_sub_'+original_image_name
    header_nosrcs_bck3_HF_REP_sub=header_nosrcs_bck3_HF_sub
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_bck3_HF_REP_sub, data_nosrcs_bck3_HF_REP_sub, header_nosrcs_bck3_HF_sub, overwrite=True)
    ###################################################


    ###################################################
    # Compute underlying local RMS (using sextractor)
    ###################################################
    img_rms0='rms0_'+original_image_name
    # In order to obtain a more local estimate of the rms on a local scale,
    # the rms can be computed on  smaller scales (ex. divide BACK_SIZE_LS and BACK_FILTERSIZE by 2)
    BACK_SIZE_RMS=BACK_SIZE_LS
    BACK_FILTERSIZE_RMS=BACK_FILTERSIZE#/2
    run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+img_nosrcs_bck3_HF_REP_sub,WORKDIR+'/'+ALL_IMG_PREFIX+img_rms0, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_RMS,BACK_FILTERSIZE_RMS,img_type="BACKGROUND_RMS", **bkg_weight_kw)

    # read rms image for successive computations:
    data_rms0, header_rms0 = read_fits_image(WORKDIR+'/'+ALL_IMG_PREFIX+img_rms0)

    # Set minimum rms different from 0 to avoid problems when dividing for rms0

    ####################
    # Sometimes RMS goes below 0 due to border effects. THIS IS WRONG!
    # Normalize with respect to the median (not the max)
    data_rms1=np.copy(data_rms0)
    min_RMS0=np.min(data_rms0[Masked_P_data!=Mask_P_val])#np.min(data_rms0[data_rms0!=0])
    med_RMS0=np.median(data_rms0[Masked_P_data!=Mask_P_val])#np.median(data_rms0[data_rms0!=0])
    # Floor (instead of the shift below, which changes the RMS map everywhere):
    # no RMS value can be smaller than RMS_FLOOR_FRAC times the median RMS
    n_floor=np.sum((data_rms0<RMS_FLOOR_FRAC*med_RMS0)&(Masked_P_data!=Mask_P_val))
    data_rms1=np.maximum(data_rms0, RMS_FLOOR_FRAC*med_RMS0)
    print(' [RMS map] min/median RMS = %.3g/%.3g; %d valid pixels raised to the floor (%.2f x median)' % (min_RMS0, med_RMS0, n_floor, RMS_FLOOR_FRAC))

    # Set out of border pixels to -99
    data_rms1[Masked_P_data==Mask_P_val]=Mask_P_val

    # get image WCS (from astropy.wcs import WCS)
    wcs_rms1=WCS(header_rms0)
    ####################

    # Save image to a file if needed
    img_rms1='rms1_'+original_image_name
    header_rms1=header_rms0
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_rms1, data_rms1, header_rms1, overwrite=True)

    # Cancel rms0 file from hard disk xxxxxxxxxxxx
    # --> Removed at the end of the process.

    # don't use rms0 anymore!
    data_rms0=None
    header_rms0=None


    ###################################################
    # Obtain spatially "flat" noise (normalize noise 
    # by the local RMS (obtained from SExtractor)
    ###################################################
    Flat_noise=np.copy(data_nosrcs_bck3_HF_sub)
    Flat_noise[Masked_P_data!=Mask_P_val]=(data_nosrcs_bck3_HF_REP_sub[Masked_P_data!=Mask_P_val]/data_rms1[Masked_P_data!=Mask_P_val])*np.median(data_rms1[Masked_P_data!=Mask_P_val])
    # Set non valid pixels originally identified to Mask_P_val
    Flat_noise[Masked_P_data==Mask_P_val]=Mask_P_val
    header_Flat_noise=header
    #-------------------------------------------------
    # Save spatially "flat" noise img to a file 
    img_flat_noise='Flat_noise_'+original_image_name
    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_flat_noise, Flat_noise, header_Flat_noise, overwrite=True)


    ####################################################
    ####################################################
    #              SIMULATE NEW IMAGE 
    ####################################################
    ####################################################


    perc_min=2.5
    perc_max=97.5


    ##################################################
    # Pixel-scale noise of the simulation (NOISE_CONV):
    #   PSF             -> random noise with the beam (PSF) as auto-correlation function (ACF), the same everywhere
    #   LOCAL_ACF       -> random noise with the local ACF of the flat noise image, measured in blocks of N_FWHM_ACF
    #                      beam FWHM (replicate_image_ACF())
    #   PSF_&_LOCAL_ACF -> sum of the two
    # The noise is generated in the Fourier domain: white noise filtered with the square root of the power spectrum,
    # i.e. of the Fourier transform of the ACF (random_stamp_from_acf()). Then (below) its flux distribution and its
    # 2D power spectrum are matched to those of the flat noise image; the latter also reproduces the global ACF.
    ##################################################

    #------------------------------------------------
    # Noise with the PSF as ACF
    #------------------------------------------------
    sim_tmp_Flat_PSFscale_noise='sim_tmp_Flat_PSFscale_noise_'+original_image_name
    sim_bck_tmp='sim_bck_tmp_'+original_image_name # SMALL SCALE BCK on sim img , TEMPORARY FILE (tmp)
    if (NOISE_CONV=="PSF" or NOISE_CONV=="PSF_&_LOCAL_ACF") :

      test_image_A = random_stamp_from_acf(PSF_img, out_shape=Flat_noise.shape)
      HFP_test_image_A=get_hf_patterns(test_image_A,HFN_SCALE*FWHM_PIX, show_imgs=False)
      test_image_A=test_image_A-HFP_test_image_A


      if SHOW_PLOT==True:
        plt.imshow(test_image_A, cmap='gray')
        plt.title('pixel-scale noise convolved with PSF')
        # invert the y-axis (to make it consistent with visualization in ds9)
        plt.gca().invert_yaxis()
        plt.show()

      # Save NOT-NORMALIZED flat PSF-scale noise img to a TEMPORARY FILE (tmp)
      #(needed by SExtractor below) 

      header_sim_tmp_Flat_PSF_noise=header
      fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+sim_tmp_Flat_PSFscale_noise,test_image_A,header_sim_tmp_Flat_PSF_noise, overwrite=True)


      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      # Remove Small scale background from PSF-convolved
      # pixel noise SIM image
      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      #-------------------------------------------------
      # Run SExtractor here (to compute small scale background image)
      run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+sim_tmp_Flat_PSFscale_noise, WORKDIR+'/'+ALL_IMG_PREFIX+sim_bck_tmp, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE=BACK_SIZE_SS,BACK_FILTERSIZE=2,img_type="BACKGROUND")
      # read bck image for successive computations:
      data_bck_sim_tmp, header_bck_sim_tmp = read_fits_image(WORKDIR+'/'+ALL_IMG_PREFIX+sim_bck_tmp)
      # ------------------------------------------------
      # get image WCS (from astropy.wcs import WCS)
      wcs_bck_sim_tmp=WCS(header_bck_sim_tmp)
      # ------------------------------------------------
      # SUBTRACT small scale BCKground from simulated, not normalized, image
      test_image_A =test_image_A-data_bck_sim_tmp
      #-------------------------------------------------


      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      # FLUX DISTRIBUTION NORMALIZATION:
      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      # Re-normalize Flux distribution in the simulated image
      # (no sources, no bck, no HF patterns) to make it similar
      # to the distribution in the original pure noise image
      # (original image with no background, no sources 
      # and no High Frequency Noise (HFN)
      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

      test_image_A=normalize_distribution2(test_image_A,Flat_noise, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
      #-------------------------------------------------
      ## Mask pixels out of border and non valid pixels as in the original image
      test_image_A[Masked_P_data==Mask_P_val]=Mask_P_val
      #-------------------------------------------------
      if DEBUG==True:
        # Save bck-subtracted, normalized sim img to a file 
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        sim_bck_sub_tmp2='sim_bck_sub_tmp2_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+sim_bck_sub_tmp2, test_image_A, header, overwrite=True)
      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

      if SHOW_PLOT==True:
        plot_compare_distrib(Flat_noise,test_image_A,exclude_val=Mask_P_val,label1='Img No sources, no bck and no HFN. Flat rms', label2='Sim img No sources, no bck and no HFN. Flat rms)',xlabel='Flux [original image units]', ylabel='Peak normalized distribution', title='Flux distribution [original vs simulated] (no srcs, no bck, and no HFN) flat rms')

      #-------------------------------------------------------------

      if NOISE_CONV=="PSF" :
        sim_data = test_image_A
      #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@


    #------------------------------------------------
    # Noise with the local ACF
    #------------------------------------------------
    if (NOISE_CONV == "LOCAL_ACF" or NOISE_CONV=="PSF_&_LOCAL_ACF") :

      if NOISE_CONV == "LOCAL_ACF":
        base_image=np.copy(Flat_noise)
        base_image[:]=0.
      if NOISE_CONV == "PSF_&_LOCAL_ACF":
        base_image=np.copy(test_image_A)

      LACF_conv_img=replicate_image_ACF(Flat_noise,box_size=round(N_FWHM_ACF*max([FWHM_PIX_x,FWHM_PIX_y])),norm_blocks='Global',shrink_factor=shrink_factor, exclude_val=Mask_P_val)
      # Remove High frequency patterns (simulated separately)
      HFP_LACF_conv_img=get_hf_patterns(LACF_conv_img,HFN_SCALE*FWHM_PIX, show_imgs=False)
      LACF_conv_img=LACF_conv_img-HFP_LACF_conv_img

      test_image_B=base_image+LACF_conv_img
      test_image_B[Masked_P_data==Mask_P_val]=Mask_P_val
      sim_data=test_image_B


    #######################################################
    # FLUX DISTRIBUTION NORMALIZATION:
    #######################################################
    # Re-normalize Flux distribution in the simulated image
    # (no sources, no bck, no HF patterns) to make it similar
    # to the distribution in the original pure noise image
    # (original image with no background, no sources 
    # and no High Frequency Noise (HFN)
    ###################################################
    sim_data=normalize_distribution2(sim_data,Flat_noise, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
    #------------------------------------------------------
    # Cut image borders and masked areas
    sim_data[Masked_P_data==Mask_P_val]=Mask_P_val
    #------------------------------------------------------
    # Power-spectrum matching (simulated flat noise <-> original flat noise)
    sim_data=match_power_spectrum(sim_data, Flat_noise, PS_valid, n_iter=PS_MATCH_ITER, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, label='noise (flat RMS)')
    sim_data[Masked_P_data==Mask_P_val]=Mask_P_val
    PS_rep.add('Noise - flat RMS', Flat_noise, sim_data, priority=20,
               description='Pure noise (no srcs, no bck, no HFN, no REP) normalized by the local RMS map vs simulated PSF/ACF-scale noise (flat RMS).')
    if SHOW_PLOT==True:
        plot_compare_distrib(Flat_noise,sim_data,exclude_val=Mask_P_val,label1='Img No sources, no bck and no HFN. Flat rms', label2='Sim img No sources, no bck and no HFN. Flat rms)',xlabel='Flux [original image units]', ylabel='Peak normalized distribution', title='Flux distribution [original vs simulated] (no srcs, no bck, and no HFN) flat rms')
    #-------------------------------------------------------------

    # Save simulated FLAT Noise on a PSF scale
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        header_sim_Flat_PSF_noise=header
        # Save flat pixel-scale noise img to a file 
        img_sim_Flat_PSFscale_noise='sim_Flat_PSFscale_noise_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_Flat_PSFscale_noise,sim_data,header_sim_Flat_PSF_noise, overwrite=True)

    if SHOW_PLOT==True:
        plt.imshow(sim_data, cmap='Greys')
        plt.title('pixel-scale noise convolved with PSF, ACF or both')
        # invert the y-axis (to make it consistent with visualization in ds9)
        plt.gca().invert_yaxis()
        plt.show()

    ###################################################


    ###################################################
    # Remodulate noise on the underlying RMS 
    # (Previously computed using sextractor)
    ###################################################
    sim_data[Masked_P_data!=Mask_P_val] = (sim_data[Masked_P_data!=Mask_P_val]/np.median(data_rms1[Masked_P_data!=Mask_P_val]))*data_rms1[Masked_P_data!=Mask_P_val]

    if SHOW_PLOT==True:
      plot_compare_distrib(data_nosrcs_bck3_HF_REP_sub99,sim_data,exclude_val=Mask_P_val, label1="1) Img No sources, no bck, no HFN, no REP. Real rms distrib.", label2="Sim img no sources, no bck and no HFN. Remodulated rms", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (no srcs, no bck, and no HFN) realistic rms distrib.")

    # RENORMALIZATION
    sim_data=normalize_distribution2(sim_data,data_nosrcs_bck3_HF_REP_sub99, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
    sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
    PS_rep.add('Noise - real RMS', data_nosrcs_bck3_HF_REP_sub99, sim_data, priority=21,
               description='Noise with the original RMS modulation (no srcs, no bck, no HFN, no REP) vs simulated noise remodulated on the RMS map.')
    # Excess of noise around the sources with radial/elliptical
    # patterns, measured here on the RMS map; removed from the source-free simulation (no sources,
    # no artefacts) only AFTER all the renormalizations / power spectrum matchings against the
    # original image (sim_0 stage), which therefore keep comparing images with the halo at the same
    # (original) positions; added back around the simulated sources ('ADD simulated PSF-shaped
    # sources'). (Removed before them, the renormalizations would inflate the whole simulation to
    # compensate: MKAT region, final image sigma x1.04 also with the original positions)
    noise_halos={}
    noise_halo_base=None
    sim_noise_base=None
    sim_noise_comp=None
    fac_h=None
    rep_done_h=rep_done if ('rep_done' in locals()) else []
    if len(rep_done_h) > 0:
        valid_h=(Masked_P_data!=Mask_P_val)
        noise_halos, halo_lines=rep_noise_halos(data_rms1, valid_h, rep_done_h, FWHM_PIX_max, rep_rmax, rms_min=NOISE_HALO_MIN)
        for l_ in halo_lines:
            print(' [noise halo] '+l_)
        if noise_halos:
            items_o=[(rep_done_h[j_]['x'], rep_done_h[j_]['y'], 1., h_) for j_, h_ in noise_halos.items()]
            # the other original sources above the threshold of the patterns (their patterns are
            # predicted with the kernels and subtracted as well): halo of the source nearest in
            # flux, scaled by the flux^2
            n_pred_h=0
            if np.isfinite(rep_thr_abs):
                from scipy.ndimage import label as _lab_h, maximum as _max_h, maximum_position as _maxpos_h
                lab_h, n_h = _lab_h(data_srcs_only!=0)
                if n_h>0:
                    idx_h=np.arange(1, n_h+1)
                    pk_h=np.atleast_1d(_max_h(data_srcs_only, lab_h, idx_h))
                    ps_h=_maxpos_h(data_srcs_only, lab_h, idx_h)
                    beam_area_h=np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
                    for i_ in np.where(pk_h>=rep_thr_abs)[0]:
                        yp_, xp_ = int(ps_h[i_][0]), int(ps_h[i_][1])
                        if any(d_['x']==xp_ and d_['y']==yp_ for d_ in rep_done_h):
                            continue
                        j_=noise_halo_nearest(noise_halos, rep_done_h, pk_h[i_]*beam_area_h)
                        if j_ is not None:
                            items_o.append((xp_, yp_, (pk_h[i_]*beam_area_h/rep_done_h[j_]['flux_norm'])**2, noise_halos[j_]))
                            n_pred_h+=1
            var_h=np.where(valid_h, data_rms1.astype(float)**2, 1.)
            H_o=noise_halo_map(data_rms1.shape, items_o, FWHM_PIX_max)
            noise_halo_base=np.maximum(var_h-H_o, 0.1*var_h)
            fac_h=np.where(valid_h, np.sqrt(noise_halo_base/var_h), 1.)
            sim_noise_comp=np.where(valid_h, sim_data, 0.)
            n_halo_o=(len(noise_halos), n_pred_h)

    if SHOW_PLOT==True:
        plot_compare_distrib(data_nosrcs_bck3_HF_REP_sub99,sim_data,exclude_val=Mask_P_val, label1="2) Img No sources, no bck and no HFN. Real rms distrib.", label2="Sim img no sources, no bck and no HFN. Remodulated rms", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (no srcs, no bck, and no HFN) realistic rms distrib.")

    # Save simulated Noise on a PSF scale
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        header_sim_PSF_noise=header
        # Save flat pixel-scale noise img to a file 
        img_sim_PSFscale_noise='sim_PSFscale_noise_'+original_image_name
        img_sim_PSFscale_noise='sim_nosrcs_bck3_HF_REP_sub_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_PSFscale_noise,sim_data,header_sim_PSF_noise, overwrite=True)

    #-------------------------------------------------------------


    ###################################################
    # Add back RADIAL AND ELLIPTICAL PATTERNS
    ###################################################

    rad_and_ell_patterns=np.zeros_like(sim_data) #


    ##################################################
    # TEST  TEST  TEST  TEST  TEST  TEST  TEST  TEST 
    # Extract patterns from large scale background
    # TEST  TEST  TEST  TEST  TEST  TEST  TEST  TEST 
    ##################################################


    ##################################################
    # TEST  TEST  TEST  TEST  TEST  TEST  TEST  TEST 
    # Extract patterns from large scale background
    # TEST  TEST  TEST  TEST  TEST  TEST  TEST  TEST 
    ##################################################

    ##################################################
    # Add back background to simulated image
    ##################################################
    #-------------------------------------------------
    # Partners for the correlation of the simulated backgrounds:
    # sum of the components already in the simulation (simulated noise [+REP] [+bck copied
    # from the original]) and the corresponding original components.
    corr_partner_sim=np.where(Masked_P_data!=Mask_P_val, sim_data, 0.)
    corr_partner_ref=np.where(Masked_P_data!=Mask_P_val, data_nosrcs_bck3_HF_sub, 0.)
    #-------------------------------------------------
    if BCK1_TYPE=='ORIGINAL':
        #-------------------------------------------------
        # Add real small scale bck to the simulated image
        #-------------------------------------------------
        sim_data = sim_data + data_bck1
        sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
        corr_partner_sim=corr_partner_sim+np.where(Masked_P_data!=Mask_P_val, data_bck1, 0.)
        corr_partner_ref=corr_partner_ref+np.where(Masked_P_data!=Mask_P_val, data_bck1, 0.)

    if BCK2_TYPE=='ORIGINAL':
        #-------------------------------------------------
        # Add real small scale bck to the simulated image
        #-------------------------------------------------
        sim_data = sim_data + data_bck2
        sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
        corr_partner_sim=corr_partner_sim+np.where(Masked_P_data!=Mask_P_val, data_bck2, 0.)
        corr_partner_ref=corr_partner_ref+np.where(Masked_P_data!=Mask_P_val, data_bck2, 0.)

    if BCK1_TYPE=='SIMULATE':
        #-------------------------------------------------
        # Simulate Large scale background
        #-------------------------------------------------
        # simulate pixel distribution into an image
        data_1pix_bck_Ls,sigma_Gnoise_bck_Ls=sim_pix_distrib(data_bck1_99,perc_min,perc_max,SHOW_PLOT=SHOW_PLOT,plot_title='Pixel-flux distribution (large-scale bck)',exclude_val=Mask_P_val)


        # visualize pixel-to pixel flux simulating Large scale background
        if SHOW_PLOT==True:
            plt.imshow(data_1pix_bck_Ls, cmap='Greys')
            plt.title('Large scale back simulated at pixel scale level')
            # invert the y-axis (to make it consistent with visualization in ds9)
            plt.gca().invert_yaxis()
            plt.show()


        sim_bck_Ls=replicate_patterns(data_1pix_bck_Ls, data_bck1_99,  SCALE_LOW=BACK_SIZE_LS, SCALE_UP=np.min(np.shape(data_bck1)), Sampling=32., LOCALITY='Local', NVN=-99.) 


            # --------------------------------------------------
            # --------------------------------------------------


        # Temporary set Non Valid values (ex. out of the border, to the reference masking value (-99)
        # This is necessary for normalization and comparison procedures.
        sim_bck_Ls[Masked_P_data==Mask_P_val] = Mask_P_val

        # RENORMALIZATION

        sim_bck_Ls=normalize_distribution2(sim_bck_Ls,data_bck1_99, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
        # Power-spectrum matching (simulated <-> original large-scale background)
        sim_bck_Ls=match_power_spectrum(sim_bck_Ls, data_bck1_99, PS_valid, n_iter=PS_MATCH_ITER, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, end_with_filter=True, label='large-scale background (bck1)')
        sim_bck_Ls[Masked_P_data==Mask_P_val] = Mask_P_val
        # Correlation with the components already in the simulation (see
        # correlate_with_partner()). The original noise is measured after the subtraction of
        # the backgrounds: it is anti-correlated with them on large scales and positively
        # correlated with bck2 at intermediate scales (L24: -0.3 at k<0.03, +0.3 at k=0.03-0.1).
        sim_bck_Ls=correlate_with_partner(sim_bck_Ls, corr_partner_sim, data_bck1_99, corr_partner_ref, PS_valid, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, label='sim bck1 vs sim noise'+(' + original bck2' if BCK2_TYPE=='ORIGINAL' else ''))
        sim_bck_Ls[Masked_P_data==Mask_P_val] = Mask_P_val
        # Relic: correlation only with the original bck2 (if copied)
        PS_rep.add('Background - large scale (bck1)', data_bck1_99, sim_bck_Ls, priority=30,
                   description='Large-scale background isolated from the original image vs simulated large-scale background.')

        if SHOW_PLOT==True:
            plot_compare_distrib(data_bck1_99,sim_bck_Ls,exclude_val=Mask_P_val, label1="Original bck on large scale", label2="Sim bck on large scale", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Large scale background - flux distrib. [orig vs sim]")

        # -------------------------------------------------------------------
        # Right before saving,
        # Reset (to 0) non valid values, as for the original background image
        sim_bck_Ls[Masked_P_data==Mask_P_val] = 0
        # -------------------------------------------------------------------
        # Save simulated large scale background to a file (DEBUG)
        if IMG_SIM_BCK1==True:
            # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
            #        FOR TEST / DEBUGGING PURPOSES
            header_sim_bck1=header#_bck1
            # Save background small scale to a file 
            img_sim_bck1='sim_bck1_'+original_image_name
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_bck1,sim_bck_Ls,header_sim_bck1, overwrite=True)

        # Add simulated bck small scale to simulated image
        sim_data = sim_data + sim_bck_Ls
        # Update the correlation partners (sim_bck_Ls is 0 on the masked pixels)
        corr_partner_sim=corr_partner_sim+sim_bck_Ls
        corr_partner_ref=corr_partner_ref+np.where(Masked_P_data!=Mask_P_val, data_bck1, 0.)


    # Temporary file name
    sim_bck_ss_tmp='sim_bck_ss_tms_'+original_image_name
    # Temporary file name
    sim_bck_ss_bckrem_tmp='sim_bck_ss_bckrem_tmp_'+original_image_name # TEMPORARY FILE (tmp)
    if BCK2_TYPE=='SIMULATE':
        #-------------------------------------------------
        # Simulate small scale background
        #-------------------------------------------------

        # simulate pixel-to pixel noise with same distrib as small scale bck 
        data_1pix_bck_ss,sigma_Gnoise_bck_ss=sim_pix_distrib(data_bck2_99,perc_min,perc_max,SHOW_PLOT=SHOW_PLOT,plot_title='Pixel-flux distribution (small-scale bck)',exclude_val=Mask_P_val)


        # visualize pixel-to pixel flux simulating small scale background
        if SHOW_PLOT==True:
            plt.imshow(data_1pix_bck_ss, cmap='Greys')
            plt.title('Small scale back simulated at pixel scale level')
            # invert the y-axis (to make it consistent with visualization in ds9)
            plt.gca().invert_yaxis()
            plt.show()

        #----------------------------------------------------------------
        # Simulate small scale background (ss bck) and normalize locally
        # to the same average level and stdv of the real ss bck 
        # NOTE: 
        # - Box size set to same size used for the local ACF computed on the underlying noise
        # - shrink_factor set to 1.0 and no check on the granularity on the final image is performed

        sim_bck_ss=replicate_patterns(data_1pix_bck_ss, data_bck2_99,  SCALE_LOW=BACK_SIZE_SS, SCALE_UP=8.*BACK_SIZE_LS, Sampling=16., LOCALITY='Local', NVN=-99.)


            #----------------------------------------------------------------


          #-------------------------------------------------
          #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

        # Set masked values to reference NVN value
        sim_bck_ss[Masked_P_data==Mask_P_val] = Mask_P_val

        # RENORMALIZATION
        sim_bck_ss=normalize_distribution2(sim_bck_ss,data_bck2_99, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
        # Power-spectrum matching (simulated <-> original small-scale background)
        sim_bck_ss=match_power_spectrum(sim_bck_ss, data_bck2_99, PS_valid, n_iter=PS_MATCH_ITER, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, end_with_filter=True, label='small-scale background (bck2)')
        sim_bck_ss[Masked_P_data==Mask_P_val] = Mask_P_val
        # Correlation with the large-scale background (simulated or copied from the original).
        # bck2 is measured on the image after the subtraction of bck1: the original bck1 and bck2
        # are anti-correlated on large scales (structures of bck1 not present in the image appear
        # in bck2 with opposite sign and cancel out in bck1+bck2). If simulated independently,
        # their powers add up instead (sim_0 power x4-x7 on scales > ~10 beams in the L24 test).
        # The partner is the sum of all the components already in
        # the simulation (noise [+REP] + bck1), so that also the correlation with the noise is
        # reproduced.
        sim_bck_ss=correlate_with_partner(sim_bck_ss, corr_partner_sim, data_bck2_99, corr_partner_ref, PS_valid, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, label='sim bck2 vs sim noise + '+('sim' if BCK1_TYPE=='SIMULATE' else 'original')+' bck1')
        sim_bck_ss[Masked_P_data==Mask_P_val] = Mask_P_val
        # Relic: correlation only with bck1
        PS_rep.add('Background - small scale (bck2)', data_bck2_99, sim_bck_ss, priority=31,
                   description='Small-scale background isolated from the original image vs simulated small-scale background.')
        if SHOW_PLOT==True:
            plot_compare_distrib(data_bck2_99,sim_bck_ss,exclude_val=Mask_P_val, label1="Original bck on small scale", label2="Sim bck on small scale", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="small scale background - flux distrib. [orig vs sim]")

        #--------------------------------------------------------
        # Set (again) masked values to 0 before saving and adding to sim.
        sim_bck_ss[Masked_P_data==Mask_P_val] = 0
        #--------------------------------------------------------
        # Save simulated small scale background to a file (DEBUG)
        if IMG_SIM_BCK2==True:
            # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
            #        FOR TEST / DEBUGGING PURPOSES
            header_sim_bck2=header#_bck2
            # Save background small scale to a file 
            img_sim_bck2='sim_bck2_'+original_image_name
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_bck2,sim_bck_ss,header_sim_bck2, overwrite=True)


        # Add simulated bck small scale to simulated image
        sim_data = sim_data + sim_bck_ss
        # Reset possible changes to non valid pixels (ex. pixels out of borders)
        sim_data[Masked_P_data==Mask_P_val] = Mask_P_val

    #--------------------------------------------------
    #--------------------------------------------------

    # Compare pixel flux distrib. simulated image + simulated background before renormalization
    img_norm_compare1=np.copy(data_nosrcs_bck3_HF_sub+data_bck3)
    img_norm_compare1[Masked_P_data==Mask_P_val] = Mask_P_val
    if SHOW_PLOT==True:
        plot_compare_distrib(img_norm_compare1,sim_data, data_bck3_99,exclude_val=Mask_P_val, label1="1) Original Image with bck (no srcs and no HF patterns", label2="Simulated image with bck (no srcs, and no HFN)", label3="Background", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (yes bck, no srcs, no HFN) realistic rms distrib.")

    #-------------------------------------------------
    # RENORMALIZATION
    #-------------------------------------------------
    sim_data=normalize_distribution2(sim_data,img_norm_compare1, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
    # Power spectrum of the SUM noise (+REP) + bck1 + bck2 matched to that of the
    # original sum (the components are matched one by one above, but their cross-correlations
    # are reproduced only approximately: e.g. J0438, bck1 and bck2 cancel each other by 99% on
    # the largest scales). 2D matching (anisotropy) + isotropic 1D correction (lowest k).
    sim_data=match_power_spectrum(sim_data, img_norm_compare1, PS_valid, n_iter=PS_MATCH_ITER, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, end_with_filter=True, label='noise + background (sum)')
    sim_data=match_power_spectrum_1d(sim_data, img_norm_compare1, PS_valid, taper_pix=PS_taper_pix, n_iter=3, label='noise + background (sum)')
    sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
    PS_rep.add('Noise + background', img_norm_compare1, sim_data, priority=40,
               description='Noise' + ('') + ' + total background (bck1+bck2), no sources, no HF patterns' + (' (radial/elliptical patterns already subtracted)') + '.')

    # Visualize simulated image + background after renormalization
    if SHOW_PLOT==True:
        plot_compare_distrib(img_norm_compare1,sim_data, data_bck3_99, exclude_val=Mask_P_val, label1="2) Original Image with bck (no srcs and no HF patterns", label2="Simulated image with bck (no srcs, and no HFN)", label3="Background", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (yes bck, no srcs, no HFN) realistic rms distrib.")
    #-------------------------------------------------------------

    #-------------------------------------------------
    # Save simulated Noise + background (Debug)
    #-------------------------------------------------
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        header_noise_and_bck=header
        # Save  to a file 
        img_sim_noise_and_bck='sim_noise_and_bck_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_noise_and_bck,sim_data,header_noise_and_bck, overwrite=True)


    ###################################################
    # Add back HF patterns originally removed
    ###################################################
    # HFN_TYPE: the HF patterns of the original image (Original) or a simulated
    # version of them (Simulate, see simulate_hf_patterns())
    if HFN_TYPE=='SIMULATE':
        valid_hf=(Masked_P_data!=Mask_P_val)
        sim_hfn=simulate_hf_patterns(img_filtered, valid_hf, 1./(HFN_SCALE*FWHM_PIX), FWHM_PIX_max, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix)
        print(' [HF patterns] simulated (HFN_TYPE=Simulate): rms %.3g (original %.3g)' % (np.std(sim_hfn[valid_hf]), np.std(img_filtered[valid_hf])))
        PS_rep.add('High-frequency (HF) patterns', np.where(valid_hf, img_filtered, Mask_P_val), np.where(valid_hf, sim_hfn, Mask_P_val), priority=33,
                   description='High-frequency patterns (scales < HFN_SCALE x FWHM) isolated from the original image vs simulated HF patterns (HFN_TYPE=Simulate).')
        if DEBUG==True:
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_HFN_'+original_image_name, sim_hfn, header, overwrite=True)
    else:
        sim_hfn=img_filtered
    sim_data = sim_data + sim_hfn
    #--------------------------------------------------
    # Reset possible changes to non valid pixels (ex. pixels out of borders)
    sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
    #--------------------------------------------------

    # Compare simulated image + HF patterns before renormalization
    img_norm_compare2=np.copy(data_nosrcs_bck3_HF_sub+data_bck3+img_filtered)
    img_norm_compare2[Masked_P_data==Mask_P_val] = Mask_P_val

    if SHOW_PLOT==True:
        plot_compare_distrib(img_norm_compare2,sim_data,exclude_val=Mask_P_val, label1="1) Original Image with bck and HF patterns (no srcs)", label2="Simulated image with bck and HF patterns (no srcs)", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (yes bck, yes HFN, no srcs) realistic rms distrib.")

    # RENORMALIZATION
    sim_data=normalize_distribution2(sim_data,img_norm_compare2, perc1=16, perc2=84, precision=200, exclude_val=Mask_P_val, stepness=0.5)
    # Power spectrum of the sum, second step: the HF patterns (copied from the original) are anti-correlated
    # with the original noise+background at sub-beam scales (decomposition), while in the
    # simulation they are added to an independent noise; moreover the non-linear
    # renormalization above creates power at the smallest scales (MKAT: sim_0 x2-x5 at k>0.25).
    # The power spectrum of sim_0 is matched to that of the original source-free image.
    sim_data=match_power_spectrum(sim_data, img_norm_compare2, PS_valid, n_iter=PS_MATCH_ITER, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, end_with_filter=True, label='source-free image (sim_0)')
    sim_data=match_power_spectrum_1d(sim_data, img_norm_compare2, PS_valid, taper_pix=PS_taper_pix, n_iter=3, label='source-free image (sim_0)')
    sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
    PS_rep.add('Source-free image (sim_0)', img_norm_compare2, sim_data, priority=2,
               description='Original image without sources (noise + background + HF patterns' + (', radial/elliptical patterns already subtracted') + ') vs simulated noise-only image (sim_0)'
                           + (', before removing the excess of noise around the bright sources' if (noise_halos) else '') + '.')
    # Excess of noise around the sources with patterns removed from the
    # source-free simulation, after all the renormalizations (see the noise stage)
    if noise_halos and sim_noise_comp is not None:
        valid_h=(Masked_P_data!=Mask_P_val)
        std_b_=np.std(sim_data[valid_h])
        sim_data[valid_h]=sim_data[valid_h]+sim_noise_comp[valid_h]*(fac_h[valid_h]-1.)
        sim_noise_base=np.where(valid_h, sim_noise_comp*fac_h, 0.)
        print(' [noise halo] removed from the source-free simulation around %d sources with patterns and %d other sources above the threshold (rms of sim_0: %.3g -> %.3g)'
              % (n_halo_o[0], n_halo_o[1], std_b_, np.std(sim_data[valid_h])))

    if SHOW_PLOT==True:
        plot_compare_distrib(img_norm_compare2,sim_data,exclude_val=Mask_P_val, label1="2) Original Image with bck and HF patterns (no srcs)", label2="Simulated image with bck and HF patterns (no srcs)", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim] (yes bck, yes HFN, no srcs) realistic rms distrib.")
    #-------------------------------------------------------------

    # Save simulated Noise + background + HF patterns
    if DEBUG==True:
        # NOTE : THIS SECTION IS NOT NECESSARY, AND IT IS USED ONLY
        #        FOR TEST / DEBUGGING PURPOSES
        header_sim_noise_bck_HFN=header
        # Save to a file 
        img_sim_noise_bck_HFN='sim_noise_bck_HFN_'+original_image_name
        fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_sim_noise_bck_HFN,sim_data,header_sim_noise_bck_HFN, overwrite=True)

    ###################################################
    # Check original and simulated Flux Distribution
    ###################################################
    if SHOW_PLOT==True:
        plot_compare_distrib(Masked_P_data,sim_data,exclude_val=Mask_P_val, label1="Original Image", label2="Simulated image", xlabel="Flux [original image units]", ylabel="Peak normalized distribution", title="Flux distrib. [orig vs sim]")

    # DO NOT RENORMALIZE HERE (The original image contains sources...)
    #-------------------------------------------------------------


    ###################################################
    # Update header and save simulated image (NOISE ONLY!)
    ###################################################
    # ----------------------------------------
    # Update header 
    # ----------------------------------------

    # ----------------------------------------
    # Creazione di un nuovo header a partire da quello originale
    # ----------------------------------------
    header_sim = header.copy()  # Copia il header originale

    # Aggiungi commenti
    header_sim.add_comment(f"This is a simulated image created using {Name} {Version} {Developer} {Years}")
    header_sim.add_comment("The values in the original reference image were replaced by simulated noise and background.")

    # Aggiorna il WCS nel nuovo header
    header_sim.update(wcs.to_header())

    # ----------------------------------------
    # Creazione di un nuovo HDU con il nuovo header
    # ----------------------------------------
    hdu_sim = fits.PrimaryHDU(data=sim_data, header=header_sim)

    #--------------------------------------------------
    # Reset possible changes to non valid pixels (ex. pixels out of borders)
    sim_data[Masked_P_data==Mask_P_val] = Mask_P_val
    #--------------------------------------------------

    # ----------------------------------------
    # Radial/elliptical patterns of the final image
    # The patterns isolated from the original image (REP_TYPE=Original) or a simulated
    # version of them (REP_TYPE=Simulate, see rep_extend_kernel()) are added, untouched,
    # to the FINAL simulated image: sim_2 (with simulated sources), otherwise sim_1 (with
    # the real sky), otherwise sim_0. All the other simulated components are pattern-free,
    # as the corresponding original components.
    # ----------------------------------------
    rep_final=None
    REP_FINAL_STAGE='sim_2' if ADD_SIM_SOURCES else ('sim_1' if (IMG_SIM==True and REAL_SKY_IMAGE!=None) else 'sim_0')

    # ----------------------------------------
    # Write simulated image (noise only, no sources)
    # ----------------------------------------
    if IMG_SIM==True:
        fits.writeto(WORKDIR + '/' + ALL_IMG_PREFIX + 'sim_0_' + original_image_name, sim_data, header_sim, overwrite=True)
    if PS_rep.enabled:
        sim_data_noise_only=np.copy(sim_data) # used only by the PS report
    sim_data_sim0=np.copy(sim_data) # source-free simulation (for the correlation with the injected sources)
    #@@@@@@@@@@@@@@@@@


    ###################################################
    # ADD real sky to simulation
    ###################################################
    rep_rsky_total=None   # patterns of the bright structures of the real sky
    rep_rsky_parts={}     # the same, per kind ('RAD', 'ELL'), for IMG_SIM_RAD/IMG_SIM_ELL
    if (IMG_SIM==True and REAL_SKY_IMAGE!=None):

        # Compute approximated STDdev in simulated image (square boxes used)
        #BOX_STDEV=stdv_of_array_blocks_means(sim_data, FWHM):

        # Convolve Real sky with PSF
        flat_data_rsi_conv = scipy.signal.convolve2d(flat_data_rsi,PSF_img,mode='same',boundary='wrap') 
        rsi_conv_raw = np.copy(flat_data_rsi_conv)   # for the patterns of the real sky
        rsi_sig = np.std(sim_data)                   # noise level used for the normalization below

        # Normalize maximum to 1
        flat_data_rsi_conv = (flat_data_rsi_conv-np.min(flat_data_rsi_conv))/np.max(flat_data_rsi_conv)

        # Normalize so that brightest simulated source is at "NSIGMA_RSKY" sigma above noise
        flat_data_rsi_conv = NSIGMA_RSKY*flat_data_rsi_conv*np.std(sim_data)/np.max(flat_data_rsi_conv)

        # Add simulated noise
        sim_data=sim_data+flat_data_rsi_conv

        # Radial/elliptical patterns of the bright structures of the real sky
        #: connected regions of the convolved real sky above 3 x noise with
        # peak above the threshold of the patterns (the same used for the original image and the
        # simulated sources) receive the patterns of the original source nearest in flux
        # scaled by the flux. The real sky model
        # BEFORE the convolution with the beam is convolved with the pattern kernel per unit flux
        # (the kernel already contains the beam): an extended structure receives the sum of the
        # patterns of all its parts. Nothing happens unless NSIGMA_RSKY is large (the real sky
        # peaks at NSIGMA_RSKY x noise, the patterns appear only around sources of hundreds or
        # thousands of sigma).
        rep_rsky_total = np.zeros(np.shape(sim_data))
        if len(rep_kernels) > 0:
            rep_out_mask_rs = (Masked_P_data!=Mask_P_val) & (BW_map>0)
            beam_area_rs = np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
            rng_raw = np.max(rsi_conv_raw)-np.min(rsi_conv_raw)
            scale_rs = (np.max(flat_data_rsi_conv)-np.min(flat_data_rsi_conv))/rng_raw if rng_raw>0 else 0.
            # model in 'peak x beam area' units per pixel (a point source of value f in the model has
            # a convolved peak f x scale_rs, PSF_img peaks at 1)
            w_rs = flat_data_rsi*scale_rs*beam_area_rs
            lab_rs, n_rs = ndi_label(flat_data_rsi_conv > 3.*rsi_sig)
            key_rs = 'kern_sim' if REP_TYPE=='SIMULATE' else 'kern_meas'
            n_reg_rs = {'RAD': 0, 'ELL': 0}
            for kind_ in ('RAD', 'ELL'):
                if kind_ not in rep_kernels or n_rs==0:
                    continue
                wmaps_rs = {}
                for ir_ in range(1, n_rs+1):
                    m_rs = (lab_rs==ir_)
                    pk_rs = np.max(flat_data_rsi_conv[m_rs])
                    if pk_rs < rep_thr_kind[kind_]:
                        continue
                    j_ = rep_nearest_source(rep_done, kind_, pk_rs*beam_area_rs)
                    j_ = -1 if j_ is None else j_
                    wmaps_rs.setdefault(j_, np.zeros(np.shape(sim_data)))[m_rs] += w_rs[m_rs]
                    n_reg_rs[kind_] += 1
                for j_, wm_ in wmaps_rs.items():
                    kk_ = rep_kernels[kind_] if j_<0 else rep_done[j_][key_rs][kind_]
                    contrib_rs = np.where(rep_out_mask_rs, scipy.signal.fftconvolve(wm_, kk_, mode='same'), 0.)
                    rep_rsky_total += contrib_rs
                    rep_rsky_parts[kind_] = rep_rsky_parts.get(kind_, 0.) + contrib_rs
            if np.any(rep_rsky_total):
                sim_data = sim_data + rep_rsky_total
                print(' [REP] real sky: patterns added around %d (radial) / %d (elliptical) bright structures (rms %.3g)'
                      % (n_reg_rs['RAD'], n_reg_rs['ELL'], np.std(rep_rsky_total[rep_out_mask_rs])))
            else:
                print(' [REP] real sky: no structure above the threshold of the patterns (peak of the real sky %.3g, thresholds: radial %.3g, elliptical %.3g)'
                      % (np.max(flat_data_rsi_conv), rep_thr_kind['RAD'], rep_thr_kind['ELL']))

        # Reset possible changes to non valid pixels (ex. pixels out of borders)
        sim_data[Masked_P_data==Mask_P_val] = Mask_P_val

        # radial/elliptical patterns, if sim_1 is the final image

        if SHOW_PLOT==True:
            plt.imshow(sim_data, cmap='gray')
            plt.title("Simulated image + convolved REAL SKY")
            # invert the y-axis (to make it consistent with visualization in ds9)
            plt.gca().invert_yaxis()
            plt.show()

        if IMG_SIM1==True:
            # ----------------------------------------
            # Write simulated image noise + real sky
            # ----------------------------------------
            FINAL_SIM_IMG=np.copy(sim_data)
            # Write simulated image to file
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_1_'+original_image_name,FINAL_SIM_IMG,header_sim, overwrite=True)
            # ----------------------------------------


    def isolate_sources_like_original(img, valid_img, tag):
        """
        Applies to 'img' (e.g. the final simulated image) the same procedure used to isolate
        the sources of the original image (see the computation of data_bck1 and data_srcs_only):
        large-scale background (SEP, BACK_SIZE_LS) with positive/negative residuals removed and
        filled, convolved with the PSF and renormalized; subtraction; compact sources (2.5 sigma,
        0.5 beams), extended sources (1.25 sigma, 5 beams) and very extended residuals of the
        background. Pixels outside 'valid_img' are treated as the masked pixels of the original.
        Used only for the comparisons of the report. Returns the map of the isolated sources.
        """
        tmp_np = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'NP_'+original_image_name
        tmp_bw = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'BW_'+original_image_name
        tmp_bck = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'bck1_'+original_image_name
        tmp_sub = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'bck1_sub_'+original_image_name
        tmp_s1 = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'srcs_only1_'+original_image_name
        tmp_s2 = WORKDIR+'/'+ALL_IMG_PREFIX+tag+'srcs_only2_'+original_image_name
        tmp_files = [tmp_np, tmp_bw, tmp_bck, tmp_sub, tmp_s1, tmp_s2]
        try:
            np_img = np.where(valid_img, img, 0.)
            fits.writeto(tmp_np, np_img, header, overwrite=True)
            bw_img = np.where(valid_img & (BW_map>0), 1., 0.)
            fits.writeto(tmp_bw, bw_img, header, overwrite=True)
            kw = dict(WEIGHT_IMAGE=tmp_bw, WEIGHT_TYPE="MAP_WEIGHT")
            run_sex1(tmp_np, tmp_bck, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="BACKGROUND", **kw)
            bck, _ = read_fits_image(tmp_bck)
            bck = np.array(bck, dtype=float)
            bck[~valid_img] = 0
            res = np.zeros_like(bck)
            nz = bck[bck!=0]
            th_hi = LS_BCK_TH_P*(np.percentile(nz,[84])-np.median(nz)) + np.median(nz)
            res[bck>th_hi] = bck[bck>th_hi]
            bck[bck>th_hi] = 0.
            nz = bck[bck!=0]
            th_lo = np.median(nz) - LS_BCK_TH_P*(np.median(nz)-np.percentile(nz,[0.16]))
            bck[bck<th_lo] = 0.
            bck[~valid_img] = Mask_P_val
            for tt in range(10):
                hmask = np.zeros_like(bck)
                hmask[bck == 0] = 1
                bck = fill_image_holes(bck, hmask, patch_scale=2.0, n_pix_contour=round(BACK_SIZE_LS/2.), ob_val=Mask_P_val, method=2, smooth_patch=True, smooth_scale=round(BACK_SIZE_LS/4.))
                if np.size(hmask[hmask==1])==0: break
            bck[outside_SCI_A] = 0
            bck = replace_with_neighbor_average(bck, Mask_P_val)
            med_b = np.median(bck[valid_img]); sig_b = np.std(bck[valid_img])
            bck = scipy.signal.convolve2d(bck, PSF_img, mode='same', boundary='wrap')
            bck[~valid_img] = 0
            bck = (((bck-np.median(bck[valid_img]))/np.std(bck[valid_img]))*sig_b) + med_b
            bck[~valid_img] = 0
            bck_sub = np_img - bck
            fits.writeto(tmp_sub, bck_sub, header, overwrite=True)
            run_sex1(tmp_sub, tmp_s1, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=2.5, ANALYSIS_THRESH=2.5,DETECT_MINAREA_BEAM=0.5,keep_cat=False, cat_name=WORKDIR+'/'+ALL_IMG_PREFIX+tag+'cat_tmp.fits', **kw)
            run_sex1(tmp_sub, tmp_s2, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=1.25, ANALYSIS_THRESH=1.25,DETECT_MINAREA_BEAM=5.0,keep_cat=False, cat_name=WORKDIR+'/'+ALL_IMG_PREFIX+tag+'cat_tmp.fits', **kw)
            s1, _ = read_fits_image(tmp_s1)
            s2, _ = read_fits_image(tmp_s2)
            srcs = np.array(s1, dtype=float)
            srcs[s2!=0] = s2[s2!=0]
            map3_ = np.where(res>0, bck_sub, 0.)
            map3_, _ = ves_positive(map3_, (s1!=0) | (s2!=0), bck_sub, np.sqrt(FWHM_PIX_x*FWHM_PIX_y))
            srcs[map3_!=0] = map3_[map3_!=0]
            srcs[~valid_img] = 0.
            if DEBUG==True:
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+tag+'srcs_only_'+original_image_name, srcs, header, overwrite=True)
            return srcs
        finally:
            for f in tmp_files + [WORKDIR+'/'+ALL_IMG_PREFIX+tag+'cat_tmp.fits']:
                if os.path.exists(f):
                    os.remove(f)

    ###################################################
    # ADD simulated PSF-shaped sources
    ###################################################
    img_srcs_only_deep='srcs_only_deep_'+original_image_name
    out_cat_deep_srcs_name=WORKDIR+'/'+ALL_IMG_PREFIX+'cat_deep_srcs_'+original_image_name
    if ADD_SIM_SOURCES:


        # ================= USER INPUT ARGUMENTS =================
        output_sim2_image_path = WORKDIR + '/' + ALL_IMG_PREFIX + 'sim_2_' + original_image_name
        output_catalog_path = WORKDIR + '/' + ALL_IMG_PREFIX + 'sim_2_input_cat_' + original_image_name[: -4]+'txt' 
        # ========================================================

        wcs_sim = WCS(header_sim)

        # --- Compute background sigma using PSF-size apertures ---
        # Flux measured inside an aperture as large as a beam size: 1.414 x sigma_PSF

        inv_BW_map=1-BW_map
        std_x = measure_sigma_random_apertures(sim_data, FWHM_PIX_max/2.355, n_apertures=2000, mask=inv_BW_map, aperture_factor=1.414)

         # --- Normalize PSF ---
        psf_norm_LARGE = data_PSF_LARGE / np.sum(data_PSF_LARGE)

        # =============================================================
        # AUTO MODE (learn flux & size distributions from real catalog)
        # =============================================================

        SRCS_PIXELS=np.where(data_srcs_only!=0) # Are thene any sources??

        # Empty population (used if no source has to be injected)
        fluxes=np.array([]); size_factors=np.array([]); axis_ratios=np.array([]); significances=np.array([])
        theta_sel=None   # catalog orientation of the injected components (degrees)
        # orientation of the components of the multi-Gaussian models (NaN: the other
        # components), which components belong to them, one dict per modelled island
        pa_fix=None; mg_model=None; mg_info=[]
        # Groups of catalog components belonging to the same removed source (one-to-one populations):
        # the components of a group are injected together, keeping their relative positions
        src_group=None; src_dx=None; src_dy=None
        # group of each source with measured patterns, original
        # positions of the catalog components (one-to-one populations)
        rep_grp_of_done=None; src_x_orig=None; src_y_orig=None


        if (SRCS_SIM_METHOD == 'AUTO' and np.size(SRCS_PIXELS)>0):
            print("Using AUTO method: fitting distributions from input catalog")

            # The deep catalog (fluxes, sizes, peaks of the injected sources; spurious
            # detections) is measured on the original image MINUS the isolated radial/elliptical patterns, the same image
            # the source maps are extracted from: the patterns are simulated separately and added to the final
            # image, so the flux they put on the sources must not be injected with the sources too
            img_deep_=img_NP; data_deep_=NPdata
            if 'rep_rad_orig' in locals() and 'rep_out_mask' in locals():
                rep_sub_=np.where(rep_out_mask, rep_rad_orig+rep_ell_orig, 0.)
                if np.any(rep_sub_):
                    data_deep_=np.asarray(NPdata, dtype=float)-rep_sub_
                    img_deep_='NPnoREP_'+original_image_name
                    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+img_deep_, data_deep_.astype(np.float32), header, overwrite=True)
                    print(' [sources] Deep catalog measured on the original image minus the isolated radial/elliptical patterns (rms of the patterns %.3g)'
                          % np.std(rep_sub_[rep_out_mask]))


            # SExtractor extraction performed with deep extraction to keep into account very faint sources.
            # Parameters are set similar to srcs_only1 (compact sources) but with a deeper extraction (DETECT_THRESH=1.5, ANALYSIS_THRESH=1.5,DETECT_MINAREA_BEAM=0.25 instead of DETECT_THRESH=2.5, ANALYSIS_THRESH=2.5,DETECT_MINAREA_BEAM=0.5)

            DEPTH_SIM=1.0*(SIM_REF_DEPTH/3.0)
            OK_extr = False
            tolerance = 0.10  # 10%
            step = 0.2        # step size for adjusting DEPTH_SIM (tune as needed)

            SIGN=0
            SIGN_M1=0

            MAX_ITER=20
            PPP=0
            #while (OK_extr==False and PPP<20):
            while not OK_extr and PPP < MAX_ITER:

                print('ITERATION ', PPP)
                PPP=PPP+1

                # With this config. I get negative /non valid AUTO fluxes outsice the scientific area

                # Use Boolean weighting map
                DEPTH_SIM_LAST=DEPTH_SIM   # threshold of the catalog actually used (also for the same extraction on the inverted image)
                run_sex1(WORKDIR+'/'+ALL_IMG_PREFIX+img_deep_,WORKDIR+'/'+ALL_IMG_PREFIX+img_srcs_only_deep,filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=DEPTH_SIM, ANALYSIS_THRESH=DEPTH_SIM,DETECT_MINAREA_BEAM=0.2,keep_cat=True, cat_name=out_cat_deep_srcs_name, WEIGHT_IMAGE=WORKDIR+'/'+ALL_IMG_PREFIX+img_BW_map,WEIGHT_TYPE="MAP_WEIGHT")

                # --- Read and filter source catalog ---
                with fits.open(out_cat_deep_srcs_name, memmap=False) as hdul:
                    d = hdul[1].data.copy()

                valid = np.isfinite(d['FLUX_AUTO']) & (d['FLUX_AUTO'] > 0)

                cat_data_cycle = d[valid]
                ORIG_FLUX = cat_data_cycle['FLUX_AUTO']
                NSRCS = len(ORIG_FLUX)


                if NSRCS>10:
                    # compute lower values of significance (2.5% lowes values)
                    min_sig=np.percentile(ORIG_FLUX,[2.5])/std_x
                    min_sig=min_sig[0]
                else:
                    min_sig=np.min(ORIG_FLUX)/std_x


                # compute relative difference
                diff_ratio = abs(min_sig - SIM_REF_DEPTH) / SIM_REF_DEPTH

                print(f"DEPTH_SIM={DEPTH_SIM:.3f}, min_sig={min_sig:.3f}, diff_ratio={diff_ratio:.3f}")

                # check if within 10% tolerance
                if diff_ratio <= tolerance:
                    OK_extr = True
                    print(f"Converged: Required depth ={SIM_REF_DEPTH:.3f} reached depth = {min_sig:.3f} (within 10% tolerance)")
                else:
                    # adjust DEPTH_SIM based on direction of difference
                    if min_sig < SIM_REF_DEPTH:
                        DEPTH_SIM += step  # need deeper detection
                        SIGN=+1
                    else:
                        DEPTH_SIM -= step  # too deep, decrease threshold
                        SIGN=-1

                    # prevent negative or nonsensical values
                    DEPTH_SIM = max(0.01, DEPTH_SIM)

                if (SIGN!=SIGN_M1 and SIGN_M1!=0):
                    step=step/2.

                SIGN_M1=SIGN


            if not OK_extr:
                print("*****************************************************************")
                print("WARNING: a precise depth for the simulated sources was not found")
                print("         as the algorithm did not converge.")
                print("Estimated depth reached for the simulated sources:", min_sig)
                print("*****************************************************************")

            # --- Read LAST source catalog written ---
            hdul = fits.open(out_cat_deep_srcs_name)

            # Remove negative and non valid data
            hdul[1].data = d[np.isfinite(d['FLUX_AUTO']) & (d['FLUX_AUTO'] > 0)]

            cat_data = hdul[1].data
            ORIG_A_IMAGE= cat_data['A_IMAGE']
            ORIG_B_IMAGE= cat_data['B_IMAGE']

            # The same deep extraction on the sign-inverted image -> expected fraction of
            # spurious detections as a function of the height in units of the local fluctuation level (see the option)
            if ((SRCS_TYPE != 'ORIGINAL' or SRCS_POSITION != 'ORIGINAL') and len(cat_data) > 0 and ('DEPTH_SIM_LAST' in locals())):
                t_sp_ = time.time()
                try:
                    valid_sp_ = (Masked_P_data!=Mask_P_val) & (BW_map>0) & np.isfinite(data_deep_)
                    neg_img_ = WORKDIR+'/'+ALL_IMG_PREFIX+'NEG_'+img_NP
                    neg_map_ = WORKDIR+'/'+ALL_IMG_PREFIX+'NEG_'+img_srcs_only_deep
                    neg_cat_ = WORKDIR+'/'+ALL_IMG_PREFIX+'cat_deep_NEG_'+original_image_name
                    fits.writeto(neg_img_, np.where(valid_sp_, -data_deep_, data_deep_).astype(np.float32), header, overwrite=True)
                    run_sex1(neg_img_, neg_map_, filter_name,pix_scale,FWHM_PIX_x,FWHM_PIX_y,BACK_SIZE_LS,BACK_FILTERSIZE,img_type="OBJECTS", DETECT_THRESH=DEPTH_SIM_LAST, ANALYSIS_THRESH=DEPTH_SIM_LAST,DETECT_MINAREA_BEAM=0.2,keep_cat=True, cat_name=neg_cat_, WEIGHT_IMAGE=WORKDIR+'/'+ALL_IMG_PREFIX+img_BW_map,WEIGHT_TYPE="MAP_WEIGHT")
                    with fits.open(neg_cat_, memmap=False) as hn_:
                        dneg_ = hn_[1].data.copy()
                    dneg_ = dneg_[np.isfinite(dneg_['FLUX_AUTO']) & (dneg_['FLUX_AUTO'] > 0)]
                    if DEBUG!=True:
                        for f_ in (neg_img_, neg_map_, neg_cat_):
                            if os.path.exists(f_):
                                os.remove(f_)
                    Hp_sp_, Hn_sp_, lev_sp_, lev_ref_sp_, eps_sp_ = spur_height_maps(np.asarray(data_deep_, dtype=float), valid_sp_, 0.5*(FWHM_PIX_x+FWHM_PIX_y), SRC_SPUR_CELL)
                    def _hat_(C_, H_):
                        xi_ = np.clip(np.round(np.asarray(C_['X_IMAGE'])-1).astype(int), 0, H_.shape[1]-1)
                        yi_ = np.clip(np.round(np.asarray(C_['Y_IMAGE'])-1).astype(int), 0, H_.shape[0]-1)
                        return H_[yi_, xi_]
                    hpos_ = _hat_(cat_data, Hp_sp_); hneg_ = _hat_(dneg_, Hn_sp_) if len(dneg_) else np.array([])
                    edg_, frc_ = spur_fractions(hpos_, hneg_, int(SRC_SPUR_K))
                    spur_ = dict(Hp=Hp_sp_, lev=lev_sp_, lev_ref=lev_ref_sp_, eps=eps_sp_, edges=edg_, frac=frc_, valid=valid_sp_,
                                 n_pos=len(hpos_), n_neg=len(hneg_), n_exp=float(np.sum(spur_frac_of(hpos_, edg_, frc_))),
                                 hmax_neg=float(np.max(hneg_)) if len(hneg_) else np.nan)
                    print(' [spurious] same deep extraction (threshold %.3f) on the sign-inverted image: %d negative detections vs %d positive; heights in units of the local '
                          'fluctuation level (cells of %g FWHM, level within %.0f%%): expected spurious detections %.0f of %d; no negative above height %.2f (%.1f s)'
                          % (DEPTH_SIM_LAST, spur_['n_neg'], spur_['n_pos'], SRC_SPUR_CELL, 100.*eps_sp_, spur_['n_exp'], spur_['n_pos'], spur_['hmax_neg'], time.time()-t_sp_))
                    print('    height classes (%d negatives each): ' % int(SRC_SPUR_K) + ', '.join('%s-%s %.2f' % ('%.2f' % edg_[j_] if np.isfinite(edg_[j_]) else '0', '%.2f' % edg_[j_+1], frc_[j_]) for j_ in range(len(frc_))))
                except Exception as err:
                    spur_ = None
                    print(' [spurious] WARNING: estimate of the spurious detections failed (' + repr(err) + '): no change to the sources')
            if img_deep_!=img_NP and DEBUG!=True and os.path.exists(WORKDIR+'/'+ALL_IMG_PREFIX+img_deep_):
                os.remove(WORKDIR+'/'+ALL_IMG_PREFIX+img_deep_)   # Temporary image of the deep extraction
            ORIG_FLUX = cat_data['FLUX_AUTO']


            #------------------------------------------------------------
            # One-to-one population: each selected source of the deep catalog
            # is injected exactly once
            #------------------------------------------------------------
            sel = np.ones(len(ORIG_FLUX), dtype=bool)
            xc = np.clip(np.round(cat_data['X_IMAGE']-1).astype(int), 0, np.shape(data_srcs_only)[1]-1)
            yc = np.clip(np.round(cat_data['Y_IMAGE']-1).astype(int), 0, np.shape(data_srcs_only)[0]-1)
            removed_mask = binary_dilation(data_srcs_only!=0, iterations=max(1, int(round(FWHM_PIX_max/2.))))
            is_removed = removed_mask[yc, xc]
            sel &= is_removed
            sel &= (ORIG_FLUX/std_x >= SIM_REF_DEPTH)
            fluxes = np.asarray(ORIG_FLUX[sel], dtype=float)
            significances = fluxes / std_x
            # Size factor (observed size in units of the beam) from the ratio between
            # integrated and peak flux, as usual for radio sources: for a Gaussian source
            # convolved with the beam, F/F_peak = 2*pi*sigma_x*sigma_y*size_factor^2 (pixel units).
            # The second moments (A_IMAGE, B_IMAGE) are not used for the size: at the low
            # detection thresholds of the deep catalog they include the wings/sidelobes of
            # bright sources (calibrators: 1.3-1.4 x beam for point sources, which were then
            # injected as extended sources with ~40% lower peak).
            sigma_psf_cat = 0.5*(SPSF_a+SPSF_b)/2.355   # PSF of the sources (SIM_SRCS_PSF)
            A_sel = np.asarray(ORIG_A_IMAGE[sel], dtype=float)
            B_sel = np.asarray(ORIG_B_IMAGE[sel], dtype=float)
            peak_sel = np.asarray(cat_data['FLUX_MAX'][sel], dtype=float)
            beam_area_pix = 2.*np.pi*(SPSF_a/2.355)*(SPSF_b/2.355)   # area of the PSF of the sources (SIM_SRCS_PSF)
            with np.errstate(divide='ignore', invalid='ignore'):
                size_factors = np.sqrt(fluxes/(beam_area_pix*peak_sel))
            size_factors = np.where(np.isfinite(size_factors) & (peak_sel > 0), size_factors, 1.0)
            size_factors = np.clip(size_factors, 0.5, 20.)
            # intrinsic axis ratio (beam deconvolved axes); 1 for unresolved sources
            sa = np.sqrt(np.clip(A_sel**2 - sigma_psf_cat**2, 0., None))
            sb = np.sqrt(np.clip(B_sel**2 - sigma_psf_cat**2, 0., None))
            axis_ratios = np.where(sa > 0, np.clip(sb/np.maximum(sa, 1e-12), 0.1, 1.0), 1.0)
            # Noise map of the analysis of the sources (point-like test of the shapes, residuals of the
            # multi-Gaussian models): measured on the image they use (image - bck1, patterns subtracted) with the
            # sources masked (src_noise_map(): no random parts), not taken from the RMS map of the noise
            # simulation (rms1), whose values under the sources come from the random patches that fill them
            data_rms_src = data_rms1
            valid_sn_ = (Masked_P_data!=Mask_P_val) & (BW_map>0)
            rms_sn_ = src_noise_map(data_bck1_sub, data_srcs_only!=0, valid_sn_, BACK_SIZE_RMS, BACK_FILTERSIZE_RMS, FWHM_PIX_max,
                                    floor_frac=RMS_FLOOR_FRAC, invalid_val=Mask_P_val)
            if rms_sn_ is None:
                print(' [sources] WARNING: noise map of the source analysis: too few pixels without sources; the RMS map of the noise simulation is used')
            else:
                data_rms_src = rms_sn_
                in_sn_ = valid_sn_ & (data_srcs_only!=0) & (data_rms1>0)
                out_sn_ = valid_sn_ & (data_srcs_only==0) & (data_rms1>0)
                print(' [sources] Noise map of the source analysis measured on the image - bck1 with the sources masked '
                      '(meshes of %d pixels); median ratio to the RMS map of the noise simulation (rms1): %.2f on the source pixels, %.2f elsewhere'
                      % (int(BACK_SIZE_RMS), np.median(data_rms_src[in_sn_]/data_rms1[in_sn_]) if np.any(in_sn_) else np.nan,
                         np.median(data_rms_src[out_sn_]/data_rms1[out_sn_]) if np.any(out_sn_) else np.nan))
                if DEBUG==True:
                    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'rms_src_'+original_image_name, data_rms_src.astype(np.float32), header_rms1, overwrite=True)
            # Intrinsic shape deconvolved with the real (elliptical) beam,
            # original orientation (pa_fix), point sources = the beam (size_factor 1)
            ferr_ = np.asarray(cat_data['FLUXERR_AUTO'][sel], dtype=float) if 'FLUXERR_AUTO' in cat_data.names else np.zeros(int(np.sum(sel)))
            ds_ = src_deconv_shapes(fluxes, ferr_, peak_sel, data_rms_src[yc[sel], xc[sel]], size_factors, A_sel, B_sel,
                                    np.asarray(cat_data['THETA_IMAGE'][sel], dtype=float), SPSF_a, SPSF_b, SPSF_pa,
                                    n_sig=SIM_SRC_POINT_NSIG)
            size_factors = ds_['size_factors']; axis_ratios = ds_['axis_ratios']; pa_fix = ds_['pa']
            print(' [sources] Source shapes deconvolved with the %s %.2f x %.2f pixels, PA %.1f deg; %d of %d sources point-like '
                  '(size compatible with it within %g x its error: injected as the PSF), %d extended (intrinsic shape with its original orientation)'
                  % ('MEASURED PSF' if spsf_note else 'beam', SPSF_a, SPSF_b, SPSF_pa, int(np.sum(ds_['point'])), len(fluxes), SIM_SRC_POINT_NSIG, int(np.sum(~ds_['point']))))
            # Groups: the deep catalog splits complex/extended sources into several components
            # (deblending). Components that fall within the same connected region of the removed
            # sources map form a group, injected at a random position but with the original
            # relative offsets (otherwise the components are scattered over the image and the
            # power of the source on large scales is lost: MKAT x0.5 at k<0.01 cyc/pix).
            grp_lab, n_grp_lab = ndi_label(removed_mask)
            lab_sel = grp_lab[yc[sel], xc[sel]]
            src_group = np.where(lab_sel > 0, lab_sel, n_grp_lab + 1 + np.arange(np.sum(sel)))
            xs_sel = np.asarray(cat_data['X_IMAGE'][sel], dtype=float) - 1.
            ys_sel = np.asarray(cat_data['Y_IMAGE'][sel], dtype=float) - 1.
            src_dx = np.zeros(np.sum(sel)); src_dy = np.zeros(np.sum(sel))
            for gid in np.unique(src_group):
                mg = src_group == gid
                wg = fluxes[mg] / np.sum(fluxes[mg])
                src_dx[mg] = xs_sel[mg] - np.sum(wg * xs_sel[mg])
                src_dy[mg] = ys_sel[mg] - np.sum(wg * ys_sel[mg])
            src_x_orig = xs_sel.copy(); src_y_orig = ys_sel.copy()
            theta_sel = np.asarray(cat_data['THETA_IMAGE'][sel], dtype=float) if 'THETA_IMAGE' in cat_data.names else np.zeros(int(np.sum(sel)))
            rep_grp_of_done = [int(grp_lab[d_['y'], d_['x']]) for d_ in rep_done]
            # The components of the islands of the source map not described by
            # their catalog Gaussians replaced by fitted multi-Gaussian models (src_multigauss_population()),
            # with the orientation of the image; their 'original' positions are those of the model
            # components, so that every shift of the group (random position, original position, patterns of
            # the counterpart) moves the model rigidly
            if SRCS_TYPE in ('FITTED', 'REALISTIC') and len(fluxes) > 0:
                t_mg_ = time.time()
                seed_mg_ = (int(rep_seed) + 0x36A55) if ('rep_seed' in locals() and rep_seed is not None) else None
                th_int_ = np.where(np.isfinite(pa_fix), pa_fix, theta_sel) if (pa_fix is not None and len(pa_fix)==len(fluxes)) else theta_sel
                mg_ = src_multigauss_population(data_srcs_only, data_bck1_sub, data_rms_src, (Masked_P_data!=Mask_P_val) & (BW_map>0),
                                                SPSF_a, SPSF_b, SPSF_pa, SPSF_max, fluxes, size_factors, axis_ratios,
                                                th_int_, src_x_orig, src_y_orig, src_group, z_thr=SRC_MULTIGAUSS_Z,
                                                k_add_max=int(SRC_MULTIGAUSS_KADD), rng=np.random.default_rng(seed_mg_))
                mg_info = mg_['info']
                if mg_info:
                    fluxes = mg_['fluxes']; size_factors = mg_['size_factors']; axis_ratios = mg_['axis_ratios']
                    theta_sel = mg_['theta']; src_x_orig = mg_['xs']; src_y_orig = mg_['ys']; src_group = mg_['group']
                    # orientation: fitted for the model components, the previous one for the others
                    pa_keep_ = pa_fix[mg_['keep']] if (pa_fix is not None and len(pa_fix)==len(mg_['keep'])) else np.full(int(np.sum(mg_['keep'])), np.nan)
                    pa_fix = np.concatenate([pa_keep_, mg_['pa_fix'][int(np.sum(mg_['keep'])):]]); mg_model = mg_['model']
                    significances = fluxes / std_x
                    src_dx = np.zeros(len(fluxes)); src_dy = np.zeros(len(fluxes))
                    for gid in np.unique(src_group):
                        mg = src_group == gid
                        wg = fluxes[mg] / np.sum(fluxes[mg])
                        src_dx[mg] = src_x_orig[mg] - np.sum(wg * src_x_orig[mg])
                        src_dy[mg] = src_y_orig[mg] - np.sum(wg * src_y_orig[mg])
                beam_area_mg_ = np.pi/(4.*np.log(2.))*SPSF_a*SPSF_b
                print(' [sources] Multi-Gaussian models: correlation area of the noise %.1f pixels (PSF area %.1f); %d islands of the source map tested (with components, not touching the border), '
                      '%d not described by their catalog Gaussians (z > %g), %d of them replaced by the fitted model (%d with added components, %d with the refitted catalog components only, '
                      'significantly better than the catalog Gaussians): their %d components replaced by %d fitted components (%.1f s)'
                      % (mg_['omega_c'], beam_area_mg_, mg_['n_test'], mg_['n_bad'], SRC_MULTIGAUSS_Z, len(mg_info), len(mg_info) - mg_.get('n_refit', 0), mg_.get('n_refit', 0),
                         mg_['n_replaced'], int(np.sum(mg_['model'])), time.time() - t_mg_))
                for f_ in sorted(mg_info, key=lambda d: -d['flux_pix'])[:10]:
                    print('    island at (x=%.0f, y=%.0f), %d pixels: %d catalog components -> %d (%d added, %d failed attempts); z: catalog %.3g, refitted %.3g, final %.3g; '
                          'flux: pixels %.4g, catalog %.4g, model %.4g; rotation %.0f deg; parameter scale of the kept fit %s'
                          % (f_['x'], f_['y'], f_['n_pix'], f_['n_cat'], f_['n_mod'], f_['n_add'], f_.get('n_fail', 0), f_['z_cat'], f_['z_fit'], f_['z_fin'],
                             f_['flux_pix'], f_['flux_cat'], f_['flux_mod'], f_['phi'], f_.get('x_scale', '-'))
                          + ((' ; negative components %d (flux %.4g), failed negative candidates %d; z after each accepted attempt %s' % (f_.get('n_neg', 0), f_.get('flux_neg', 0.), f_.get('n_fail_neg', 0),
                              ' '.join('%.3g%s' % (z_, '' if k_ == 0 else {1: '+', -1: '-', 0: 'm'}[f_['add_sign'][k_-1]]) for k_, z_ in enumerate(f_.get('z_hist', [])))))))
                if mg_.get('n_negtot', 0) > 0:
                    print('    %d models with total flux <= 0 rejected (catalog Gaussians kept)' % mg_['n_negtot'])
                if len(mg_info) > 10:
                    print('    ... and %d fainter islands' % (len(mg_info) - 10))
            # SRCS_TYPE='REALISTIC' (user's request): every source with >= 2 components (catalog
            # Gaussians or fitted multi-Gaussian model) randomly deformed (smooth displacement of the components and
            # variation of their fluxes, total flux kept, amount set by SRC_REALISTIC_DIFF) and flipped by 180 deg at
            # random around the peak of its island, which stays the centre of its patterns and
            # bowl; see src_realistic_deform(). The deformed positions become the 'original' positions of the
            # components: every later shift of the group moves the deformed source rigidly
            real_flip = {}; real_info = []
            if (SRCS_TYPE=='REALISTIC' and len(fluxes)>0 and src_group is not None and len(src_group)==len(fluxes)
                    and src_x_orig is not None and len(src_x_orig)==len(fluxes)):
                t_rd_ = time.time()
                from scipy.ndimage import maximum_position as _maxpos_rd
                g_rd_, c_rd_ = np.unique(src_group, return_counts=True)
                g_rd_ = [int(g_) for g_, c_ in zip(g_rd_, c_rd_) if c_ >= 2 and 0 < g_ <= n_grp_lab]
                anc_rd_ = {}
                if g_rd_:
                    for g_, (py_, px_) in zip(g_rd_, _maxpos_rd(np.where(grp_lab > 0, data_srcs_only, -np.inf), grp_lab, index=g_rd_)):
                        anc_rd_[g_] = (float(px_), float(py_))
                pa_rd_ = (np.where(np.isfinite(pa_fix), pa_fix, theta_sel) if (pa_fix is not None and len(pa_fix)==len(fluxes))
                          else np.asarray(theta_sel, dtype=float))
                # sources touching the border of the valid area (incomplete): neither deformed nor flipped
                from scipy.ndimage import binary_erosion as _ero_rd
                val_rd_ = (Masked_P_data!=Mask_P_val)
                edge_rd_ = val_rd_ & ~_ero_rd(val_rd_, border_value=0)
                nof_rd_ = set(int(g_) for g_ in np.unique(grp_lab[edge_rd_]) if g_ > 0)
                rd_ = src_realistic_deform(fluxes, size_factors, axis_ratios, pa_rd_, src_x_orig, src_y_orig, src_group, anc_rd_,
                                           SPSF_a, SPSF_b, SPSF_pa, FWHM_PIX_max, np.random.default_rng(int(np.random.randint(0, 2**31 - 1))),
                                           diff=float(SRC_REALISTIC_DIFF),
                                           t_max=float(SRC_REALISTIC_TMAX), fixed=nof_rd_)
                src_x_orig = rd_['xs']; src_y_orig = rd_['ys']; fluxes = rd_['fluxes']; real_flip = rd_['flip']
                if 'std_x' in locals():
                    significances = fluxes / std_x
                src_dx = np.zeros(len(fluxes)); src_dy = np.zeros(len(fluxes))
                for gid in np.unique(src_group):
                    mg = src_group == gid
                    wg = fluxes[mg] / np.sum(fluxes[mg])
                    src_dx[mg] = src_x_orig[mg] - np.sum(wg * src_x_orig[mg])
                    src_dy[mg] = src_y_orig[mg] - np.sum(wg * src_y_orig[mg])
                inf_rd_ = rd_['info']; real_info = inf_rd_
                if inf_rd_:
                    D_rd_ = np.array([d_['D'] for d_ in inf_rd_])
                    print(' [sources] SRCS_TYPE=Realistic: %d sources with >= 2 components deformed (target difference from the original model, fraction of the flux that changes place, %.0f%%: '
                          'reached in %d, the others at the maximum deformation - displacements %.0f%% of the size of the source, fluxes +-%.0f%% - with difference %.0f-%.0f%%), '
                          '%d of them flipped by 180 deg (%.1f s)'
                          % (len(inf_rd_), 100.*SRC_REALISTIC_DIFF, int(np.sum(D_rd_ >= 0.99*SRC_REALISTIC_DIFF)), 100.*SRC_REALISTIC_TMAX, 100.*SRC_REALISTIC_TMAX,
                             100.*np.min(D_rd_), 100.*np.max(D_rd_), len(real_flip), time.time() - t_rd_))
                    for d_ in sorted(inf_rd_, key=lambda d: -abs(d['flux']))[:10]:
                        print('    source at (x=%.0f, y=%.0f): %d components, flux %.4g, correlation length of the deformation %.1f pixels, rms displacement of the '
                              'components %.1f pixels, difference from the original model %.0f%%%s'
                              % (d_['x'], d_['y'], d_['n'], d_['flux'], d_['L'], d_['shift_rms'], 100.*d_['D'], ', flipped' if d_['flip'] else ''))
                    print('    (positions of their simulated counterparts: see "SRCS_TYPE=Realistic: counterparts" below)')
                    n_fix_rd_ = len(set(int(g_) for g_ in anc_rd_) & nof_rd_)
                    if n_fix_rd_ > 0:
                        print('    %d source(s) with >= 2 components touching the border of the valid area: neither deformed nor flipped (their model describes only the visible part)' % n_fix_rd_)
                    PS_rep.add_note('Sources: SRCS_TYPE=Realistic: %d source(s) with >= 2 components randomly deformed (smooth displacement of the components, '
                                    'variation of their fluxes with the total kept; fraction of the flux that changes place: median %.0f%%) and %d flipped by 180 deg around their peak.'
                                    % (len(inf_rd_), 100.*np.median(D_rd_), len(real_flip)))
                else:
                    print(' [sources] SRCS_TYPE=Realistic: no source with >= 2 components away from the border of the valid area (nothing deformed)')
            # Groups chosen as spurious in the zones of high local level around the sources
            # with radial/elliptical patterns: they will follow the simulated counterpart of that source (spur_follow:
            # group -> (index in rep_done, rotation angle)); applied after the positions are drawn
            if spur_ is not None and len(fluxes) > 0 and src_group is not None and src_x_orig is not None:
                try:
                    rd_ = rep_done if 'rep_done' in locals() else []
                    own_ = [(j_, d_['x'], d_['y'], rep_grp_of_done[j_]) for j_, d_ in enumerate(rd_)
                            if rep_grp_of_done[j_] > 0 and (d_.get('sig_r') or d_.get('sig_e'))]
                    hi_ = spur_['valid'] & (spur_['lev'] > spur_['lev_ref']*(1. + 3.*spur_['eps']))
                    zone_, n_zone_ = ndi_label(hi_)
                    own_zone_ = [int(zone_[int(y_), int(x_)]) for (j_, x_, y_, g_) in own_]
                    g_own_ = set(g_ for (j_, x_, y_, g_) in own_)
                    Hp_ = spur_['Hp']; ny_s_, nx_s_ = Hp_.shape
                    cand_ = []   # (gid, owner index in own_, height, fraction)
                    n_exp_grp_ = 0.; n_grp_ = 0
                    for gid in np.unique(src_group):
                        mg = np.where(src_group == gid)[0]
                        xi_ = np.clip(np.round(src_x_orig[mg]).astype(int), 0, nx_s_-1); yi_ = np.clip(np.round(src_y_orig[mg]).astype(int), 0, ny_s_-1)
                        h_ = float(np.max(Hp_[yi_, xi_]))
                        f_ = float(spur_frac_of(h_, spur_['edges'], spur_['frac'])[0])
                        n_grp_ += 1; n_exp_grp_ += f_
                        if gid in g_own_:
                            continue
                        wg = fluxes[mg] / np.sum(fluxes[mg])
                        cx_, cy_ = np.sum(wg*src_x_orig[mg]), np.sum(wg*src_y_orig[mg])
                        z_ = int(zone_[int(np.clip(round(cy_), 0, ny_s_-1)), int(np.clip(round(cx_), 0, nx_s_-1))])
                        if z_ == 0:
                            continue
                        # owners in the same zone, within the largest distance of the patterns of a source (REP_RMAX_FWHM):
                        # beyond it the high level is not attributed to that source (MKATREP: zone of the brightest
                        # source out to 92 FWHM, noise peaks at 60-92 FWHM would be moved with it)
                        ko_ = [k_ for k_ in range(len(own_)) if own_zone_[k_] == z_
                               and np.hypot(own_[k_][1]-cx_, own_[k_][2]-cy_) <= REP_RMAX_FWHM*FWHM_PIX_max]
                        if not ko_:
                            continue
                        k_ = min(ko_, key=lambda k: np.hypot(own_[k][1]-cx_, own_[k][2]-cy_))
                        cand_.append((gid, k_, h_, f_, np.hypot(own_[k_][1]-cx_, own_[k_][2]-cy_)))
                    # within each height class: expected number = fraction x candidates (stochastic rounding), chosen at random
                    n_ch_ = {}
                    if cand_:
                        cls_ = np.searchsorted(spur_['edges'], np.array([c_[2] for c_ in cand_]), side='left') - 1
                        for c_id_ in np.unique(cls_):
                            ii_ = np.where(cls_ == c_id_)[0]
                            f_ = cand_[ii_[0]][3]
                            nx_ = f_ * len(ii_)
                            k_n_ = int(np.floor(nx_)) + int(np.random.random() < (nx_ - np.floor(nx_)))
                            for i_ in np.random.permutation(ii_)[:k_n_]:
                                gid, k_, h_, f_, r_ = cand_[i_]
                                dmax_ = min(SRC_SPUR_ARC*FWHM_PIX_max/max(r_, 1e-6), np.pi/6.)
                                spur_follow[gid] = (own_[k_][0], float(np.random.uniform(-dmax_, dmax_)))
                                n_ch_[own_[k_][0]] = n_ch_.get(own_[k_][0], 0) + 1
                    spur_['n_cand'] = len(cand_); spur_['n_grp'] = n_grp_; spur_['n_exp_grp'] = n_exp_grp_
                    spur_['n_follow'] = len(spur_follow); spur_['n_comp_follow'] = int(np.sum(np.isin(src_group, list(spur_follow.keys()))))
                    print(' [spurious] injected population: %d groups, of which %.0f expected spurious; %d zone(s) of high local level (> %.2f x the typical level) containing '
                          '%d source(s) with radial/elliptical patterns; %d groups (not part of those sources) in these zones, %d of them chosen as spurious (%d components): '
                          'moved with the simulated counterpart of their source (same distance, angle within +-%g FWHM of arc)'
                          % (n_grp_, n_exp_grp_, n_zone_, 1. + 3.*spur_['eps'], len(own_), len(cand_), len(spur_follow), spur_['n_comp_follow'], SRC_SPUR_ARC))
                    for j_, n_ in sorted(n_ch_.items()):
                        print('    source with patterns at (x=%d, y=%d): %d spurious groups follow its counterpart' % (rd_[j_]['x'], rd_[j_]['y'], n_))
                except Exception as err:
                    spur_follow = {}
                    print(' [spurious] WARNING: choice of the spurious groups failed (' + repr(err) + '): no change to the sources')
            print(f"   → Population REMOVED: {np.sum(sel)} sources injected out of {len(ORIG_FLUX)} in the deep catalog "
                  f"({np.sum(is_removed)} removed from the original image; {np.sum(ORIG_FLUX/std_x < SIM_REF_DEPTH)} below SIM_REF_DEPTH)")
            print(f"   → Total flux injected {np.sum(fluxes):.4g} (deep catalog {np.sum(ORIG_FLUX):.4g}; removed sources map {np.sum(data_srcs_only[Masked_P_data!=Mask_P_val]):.4g})")


        # --------------------------------------------------------
        # --- METHOD 2: USER — fixed analytic input parameters ---
        # --------------------------------------------------------
        if SRCS_SIM_METHOD == 'USER':
            flux_min = SIM_SRCS_SIGMA_MIN * std_x
            flux_max = SIM_SRCS_SIGMA_MAX * std_x

            def draw_fluxes(N, fmin, fmax, alpha):
                r = np.random.random(N)
                if alpha == 1.0:
                    return fmin * (fmax/fmin)**r
                else:
                    return ((fmax**(1-alpha) - fmin**(1-alpha)) * r + fmin**(1-alpha)) ** (1/(1-alpha))

            fluxes = draw_fluxes(N_SIM_SRCS, flux_min, flux_max, SIM_POWER_LAW_IDX)
            significances = fluxes / std_x

            # --- Coupled flux-size distribution ---
            size_factor_list = []
            for f in fluxes:
                f_norm = (f - flux_min) / (flux_max - flux_min)
                expected_size = SIM_SRCS_SIZE_MIN + (SIM_SRCS_SIZE_MAX - SIM_SRCS_SIZE_MIN) * (f_norm**SIM_SRCS_BETA)
                scatter = np.random.lognormal(mean=0.0, sigma=0.3)
                size = np.clip(expected_size * scatter, SIM_SRCS_SIZE_MIN, SIM_SRCS_SIZE_MAX)
                size_factor_list.append(size)
            size_factors = np.array(size_factor_list)

            q0 = 0.1
            cos_i = np.random.uniform(0, 1, N_SIM_SRCS)
            sin_i = np.sqrt(1 - cos_i**2)
            axis_ratios = np.sqrt(cos_i**2 + (q0**2) * sin_i**2)


        # =============================================================
        # COMMON PART (injection + catalog)
        # =============================================================
        ny, nx = sim_data.shape
        N_final = len(fluxes)
        sim_srcs_map = np.zeros(np.shape(sim_data), dtype=float) # injected sources only
        sim_srcs_rep_map = np.zeros(np.shape(sim_data), dtype=float) # injected sources brighter than the REP threshold
        sim_srcs_rep_peak = np.zeros(np.shape(sim_data), dtype=float) # their peaks (per-kind thresholds)
        # Positions drawn only within the valid area (science area, non-masked pixels).
        # Sources are not injected closer than 2 x FWHM to the border of the valid area (frame
        # edges included): their profile would be truncated, and the dominant source of a field
        # (e.g. calibrators) placed there would lose most of its contribution to the image.
        valid_area_inj = (Masked_P_data!=Mask_P_val) & (BW_map>0)
        dist_border_inj = distance_transform_edt(np.pad(valid_area_inj, 1))[1:-1, 1:-1]
        valid_inj = np.where(dist_border_inj > 2.*FWHM_PIX_max)
        # Minimum distance of each source from the border of
        # the valid area = distance at which its profile falls below 1% of the noise (extent along
        # the major axis, conservative, and peak), at least 2 FWHM. Before: 2 FWHM for all; bright
        # extended sources were cut by the border (J0215: final image x1.3-1.4 at sub-beam scales)
        d_req = np.full(N_final, 2.*FWHM_PIX_max)
        if N_final > 0 and np.any(valid_area_inj):
            beam_area_inj = 2.*np.pi*(SPSF_a/2.3548)*(SPSF_b/2.3548)   # PSF of the sources (SIM_SRCS_PSF)
            size_c = np.maximum(np.asarray(size_factors, dtype=float), 1.)
            q_c = np.where(np.asarray(size_factors, dtype=float) > 1., np.clip(np.asarray(axis_ratios, dtype=float), 0.1, 1.), 1.)
            fwhm_maj = SPSF_max*size_c/np.sqrt(q_c)
            sig_inj = 1.4826*np.median(np.abs(sim_data[valid_area_inj]-np.median(sim_data[valid_area_inj])))
            pk_c = np.asarray(fluxes, dtype=float)/(beam_area_inj*size_c**2)
            D_c = np.sqrt(np.log(np.maximum(100.*pk_c/max(sig_inj, 1e-30), np.e))/(4.*np.log(2.)))
            d_req = np.maximum(2.*FWHM_PIX_max, D_c*fwhm_maj)
            print(' [sources] distance from the border of the valid area: %d of %d sources need more than 2 FWHM (up to %.1f FWHM)'
                  % (int(np.sum(d_req > 2.*FWHM_PIX_max*1.0001)), N_final, np.max(d_req)/FWHM_PIX_max))
        n_border_fail = 0
        no_jit_ = np.zeros(N_final, dtype=bool)   # Components injected without the random jitter
        if mg_model is not None and len(mg_model)==N_final:
            no_jit_ |= mg_model   # The components of a model move rigidly
        # SRCS_TYPE='ORIGINAL' with SRCS_POSITION Random or Original_REP: ALL the groups of components (one
        # removed source each) receive the original pixels of their source (blended below, after the injection
        # loop), moved with the integer shift of the group (no random jitter; required distance from the border =
        # extent of the footprint, all the copy inside). A
        # group whose source touches the border of the valid area (incomplete copy) or cannot lie entirely inside it
        # stays at its original position (tmpl_fix). Catalog components without pixels in the source map are not
        # injected (as with SRCS_POSITION Original, where the source map is copied as it is)
        tmpl_grp = {}
        tmpl_comp = np.zeros(N_final, dtype=bool)
        tmpl_all_ = (SRCS_TYPE=='ORIGINAL' and SRCS_POSITION!='ORIGINAL')
        tmpl_fix = np.zeros(N_final, dtype=bool)
        if tmpl_all_ and not (SRCS_SIM_METHOD=='AUTO' and N_final>0 and src_group is not None and len(src_group)==N_final and src_x_orig is not None
                              and 'grp_lab' in locals()):
            print(' [sources] WARNING: SRCS_TYPE=Original with SRCS_POSITION=%s: groups of the sources not available; Gaussian models injected' % SRCS_POSITION)
        if tmpl_all_ and SRCS_SIM_METHOD=='AUTO' and N_final>0 and src_group is not None and len(src_group)==N_final and src_x_orig is not None and 'grp_lab' in locals():
            valid_t_ = (Masked_P_data!=Mask_P_val)
            def _add_stamp(A, st, x0, y0):
                # same indexing as the injection loop (stamp centred on the integer position)
                h_, w_ = st.shape
                a1, a2 = max(0, x0 - w_//2), min(A.shape[1], x0 + w_//2)
                b1, b2 = max(0, y0 - h_//2), min(A.shape[0], y0 + h_//2)
                if a1 >= a2 or b1 >= b2:
                    return
                s1, t1 = max(0, w_//2 - x0), max(0, h_//2 - y0)
                A[b1:b2, a1:a2] += st[t1:t1+(b2-b1), s1:s1+(a2-a1)]
            n_test_ = 0; n_nopix_ = 0
            for gid in np.unique(src_group):
                mg_ = np.where(src_group == gid)[0]
                if gid > n_grp_lab:
                    # no pixels in the source map: not injected
                    tmpl_comp[mg_] = True; no_jit_[mg_] = True; n_nopix_ += len(mg_)
                    tmpl_grp[int(gid)] = dict(fp=(np.zeros(0, dtype=int), np.zeros(0, dtype=int)), z=np.nan, flux=0., n=len(mg_), frac=np.nan, fixed=False)
                    continue
                fp_ = (grp_lab == gid) & (data_srcs_only != 0) & valid_t_
                if np.sum(fp_) < (1):
                    tmpl_comp[mg_] = True; no_jit_[mg_] = True; n_nopix_ += len(mg_)
                    tmpl_grp[int(gid)] = dict(fp=(np.zeros(0, dtype=int), np.zeros(0, dtype=int)), z=np.nan, flux=0., n=len(mg_), frac=np.nan, fixed=False)
                    continue
                ys_, xs_ = np.where(fp_)
                fixed_ = False
                if np.min(dist_border_inj[ys_, xs_]) < 1.5:
                    fixed_ = True
                z_ = np.nan; frac_ = np.nan
                if not fixed_:
                    # required distance from the border: the whole footprint inside the valid area. The footprint lies
                    # within R_fp of the flux-weighted centre of the group; for the component nearest to the centre,
                    # distance >= R_fp + its offset from the centre is sufficient (the others keep their own)
                    wc_ = fluxes[mg_] / np.sum(fluxes[mg_])
                    cx_, cy_ = np.sum(wc_ * src_x_orig[mg_]), np.sum(wc_ * src_y_orig[mg_])
                    R_fp_ = np.max(np.hypot(xs_ - cx_, ys_ - cy_)) + 1.
                    ic_ = mg_[np.argmin(np.hypot(src_x_orig[mg_] - cx_, src_y_orig[mg_] - cy_))]
                    d_new_ = max(d_req[ic_], R_fp_ + np.hypot(src_x_orig[ic_] - cx_, src_y_orig[ic_] - cy_))
                    if dist_border_inj[int(np.clip(round(src_y_orig[ic_]), 0, ny-1)), int(np.clip(round(src_x_orig[ic_]), 0, nx-1))] - d_new_ < 0:
                        fixed_ = True
                    else:
                        d_req[ic_] = d_new_
                tmpl_comp[mg_] = True
                no_jit_[mg_] = True
                if fixed_:
                    tmpl_fix[mg_] = True
                tmpl_grp[int(gid)] = dict(fp=(ys_, xs_), z=float(z_), flux=float(np.sum(data_srcs_only[ys_, xs_])), n=len(mg_), frac=float(frac_), fixed=fixed_)
            cov_t_ = np.zeros((ny, nx), dtype=bool)
            for tg in tmpl_grp.values():
                cov_t_[tg['fp']] = True
            rest_t_ = valid_t_ & (data_srcs_only != 0) & ~cov_t_
            f_tot_t_ = np.sum(data_srcs_only[valid_t_ & (data_srcs_only != 0)])
            n_cp_ = sum(1 for tg in tmpl_grp.values() if tg['flux'] != 0. or len(tg['fp'][0]) > 0)
            print(' [sources] SRCS_TYPE=Original, SRCS_POSITION=%s: %d sources copied with their original pixels, moved with their group (integer shift, no '
                  'interpolation); %d of them stay at their original position (source touching the border of the valid area or too large to lie '
                  'entirely inside it); %d catalog components without pixels in the source map not injected; %d pixels of the source map outside the '
                  'groups of the injected components (flux %.4g = %.3f of the source map) not injected'
                  % (SRCS_POSITION, n_cp_, sum(1 for tg in tmpl_grp.values() if tg['fixed']), n_nopix_, int(np.sum(rest_t_)),
                     np.sum(data_srcs_only[rest_t_]), np.sum(data_srcs_only[rest_t_]) / f_tot_t_ if f_tot_t_ != 0 else np.nan))
            for gid, tg in ([]):
                ys_, xs_ = tg['fp']
                print('    source at (x=%.0f, y=%.0f): flux %.4g, %d components, %d pixels, z = %.1f, rms of (source - Gaussian model) / rms of the source %.2f'
                      % (np.mean(xs_), np.mean(ys_), tg['flux'], tg['n'], len(xs_), tg['z'], tg['frac']))
        if np.size(valid_inj[0])==0:
            valid_inj = np.where(valid_area_inj)
        if np.size(valid_inj[0])>0 and N_final>0:
            if src_group is not None and len(src_group)==N_final:
                # one random position per group + original offsets of its components.
                # The position is redrawn (up to 200 times) until ALL the components
                # of the group fall in the injection area (> 2 FWHM from the border of the valid
                # area). Before, the components of extended groups falling outside the frame were
                # clipped onto the frame edge and injected there, truncated (MKAT: final image x25
                # at sub-beam scales). If no position fits, the components outside the valid area
                # are not injected.
                ugrp, inv_grp = np.unique(src_group, return_inverse=True)
                xg = np.zeros(len(ugrp)); yg = np.zeros(len(ugrp))
                # SIM_SRCS_BORDER_CUT (AUTO): the groups that in the original image are cut
                # by the border of the valid area (a component closer to it than its required
                # distance d_req) are cut in the simulation too: that component is placed at a random
                # position along the border, at a depth drawn from the distribution of the depths of
                # all the cut groups of the original (not its own); the other groups stay inside
                # (d_req rule). Same number, brightness and depth statistics of the cut sources as in
                # the original, not the same positions.
                cut_grp = np.zeros(len(ugrp), dtype=bool)
                cstar = np.full(len(ugrp), -1)
                if SIM_SRCS_BORDER_CUT==True and src_x_orig is not None and len(src_x_orig)==N_final:
                    xo_ = np.clip(np.round(src_x_orig).astype(int), 0, nx-1)
                    yo_ = np.clip(np.round(src_y_orig).astype(int), 0, ny-1)
                    m_orig = dist_border_inj[yo_, xo_] - d_req
                    for ig in range(len(ugrp)):
                        idx_ = np.where(inv_grp == ig)[0]
                        j_ = idx_[np.argmin(m_orig[idx_])]
                        if m_orig[j_] < 0:
                            cut_grp[ig] = True
                            cstar[ig] = j_
                n_cut_placed = 0
                # depths of the cut groups in the original, relative to their required distance
                # (u = distance of the centre from the border / d_req, in [0, 1)): the depth of each
                # cut group in the simulation is drawn from this POOLED distribution (same statistics
                # of the depths, not the depth of the same source)
                u_pool = np.array([max(m_orig[cstar[ig]] + d_req[cstar[ig]], 0.)/d_req[cstar[ig]] for ig in np.where(cut_grp)[0]]) if np.any(cut_grp) else np.array([])
                # Cut groups containing a source with measured radial/elliptical
                # patterns (indices in rep_done)
                rep_in_grp = {}
                n_rep_same = 0; n_rep_orig = 0
                if rep_grp_of_done is not None and np.any(cut_grp):
                    for jd_, (g_, d_) in enumerate(zip(rep_grp_of_done, rep_done)):
                        if g_ > 0 and len(d_.get('kern_meas', {})) > 0:
                            ig_ = np.where(ugrp == g_)[0]
                            if len(ig_) and cut_grp[ig_[0]]:
                                rep_in_grp.setdefault(int(ig_[0]), []).append(jd_)
                for ig in range(len(ugrp)):
                    sel_g = (inv_grp == ig)
                    if cut_grp[ig] and ig in rep_in_grp:
                        # Same border, same depth (distance from the border of the
                        # cut component), random position along the border; the zone of the patterns visible around
                        # the counterpart must cover >= 90% of the one visible around the original source (this
                        # selects the same border: on another border another part of the patterns would be visible);
                        # integer shift and no random jitter, so that the patterns stay centred on the source as in the
                        # original; if no position fits: the original position
                        j_ = cstar[ig]
                        d0_ = float(dist_border_inj[yo_[j_], xo_[j_]])
                        band_ = np.where((dist_border_inj >= max(1., d0_ - 0.5)) & (dist_border_inj < max(d0_ + 0.5, 1.5)))
                        ok_ = False
                        for _try in range(400):
                            if np.size(band_[0]) == 0:
                                break
                            pk = np.random.randint(0, np.size(band_[0]))
                            sx_, sy_ = int(band_[1][pk]) - int(xo_[j_]), int(band_[0][pk]) - int(yo_[j_])
                            xc = np.round(src_x_orig[sel_g] + sx_).astype(int)
                            yc = np.round(src_y_orig[sel_g] + sy_).astype(int)
                            inside = (xc >= 0) & (xc < nx) & (yc >= 0) & (yc < ny)
                            if not (np.all(inside) and np.all(dist_border_inj[yc, xc] >= 1.)):
                                continue
                            fr_ = 1.
                            for jd_ in rep_in_grp[ig]:
                                d_ = rep_done[jd_]
                                rl_ = [d_.get('rlim', {}).get(k_) for k_ in d_.get('kern_meas', {})]
                                rl_ = None if (not rl_ or any(r_ is None for r_ in rl_)) else max(rl_)
                                fr_ = min(fr_, rep_zone_overlap(valid_area_inj, d_['x'], d_['y'], d_['x'] + sx_, d_['y'] + sy_, d_['r_core'], rl_, FWHM_PIX_max, r_max=rep_rmax))
                            if fr_ >= 0.9:
                                ok_ = True
                                break
                        if not ok_:
                            sx_, sy_ = 0, 0
                            n_rep_orig += 1
                        else:
                            n_rep_same += 1
                        xg[ig] = src_x_orig[j_] + sx_ - src_dx[j_]
                        yg[ig] = src_y_orig[j_] + sy_ - src_dy[j_]
                        no_jit_[sel_g] = True
                        n_cut_placed += 1
                        continue
                    if cut_grp[ig]:
                        j_ = cstar[ig]
                        d_t = np.random.choice(u_pool)*d_req[j_]
                        band_ = np.where((dist_border_inj >= max(1., d_t - 1.)) & (dist_border_inj < max(d_t + 1., 2.)) & (dist_border_inj < d_req[j_]))
                        if np.size(band_[0]) == 0:
                            band_ = np.where((dist_border_inj >= 1.) & (dist_border_inj < d_req[j_]))
                        ok_ = False
                        for _try in range(200):
                            if np.size(band_[0]) == 0:
                                break
                            pk = np.random.randint(0, np.size(band_[0]))
                            xg[ig] = band_[1][pk] + np.random.uniform(-0.5, 0.5) - src_dx[j_]
                            yg[ig] = band_[0][pk] + np.random.uniform(-0.5, 0.5) - src_dy[j_]
                            xc = np.round(xg[ig] + src_dx[sel_g]).astype(int)
                            yc = np.round(yg[ig] + src_dy[sel_g]).astype(int)
                            inside = (xc >= 0) & (xc < nx) & (yc >= 0) & (yc < ny)
                            if np.all(inside) and np.all(dist_border_inj[yc, xc] >= 1.):
                                ok_ = True
                                break
                        if ok_:
                            n_cut_placed += 1
                            continue
                    best_ = (-np.inf, 0., 0.)
                    for _try in range(200):
                        pk = np.random.randint(0, np.size(valid_inj[0]))
                        xg[ig] = valid_inj[1][pk] + np.random.uniform(-0.5, 0.5)
                        yg[ig] = valid_inj[0][pk] + np.random.uniform(-0.5, 0.5)
                        xc = np.round(xg[ig] + src_dx[sel_g]).astype(int)
                        yc = np.round(yg[ig] + src_dy[sel_g]).astype(int)
                        inside = (xc >= 0) & (xc < nx) & (yc >= 0) & (yc < ny)
                        if not np.all(inside):
                            continue
                        # margin: distance from the border minus the distance required by each
                        # component (d_req)
                        marg_ = np.min(dist_border_inj[yc, xc] - d_req[sel_g])
                        if marg_ > best_[0]:
                            best_ = (marg_, xg[ig], yg[ig])
                        if marg_ > 0:
                            break
                    if best_[0] > -np.inf and best_[0] <= 0:
                        # no position fits: the best one found (largest margin)
                        n_border_fail += int(np.sum(sel_g))
                        xg[ig], yg[ig] = best_[1], best_[2]
                x_positions = xg[inv_grp] + src_dx
                y_positions = yg[inv_grp] + src_dy
                if np.any(cut_grp):
                    print(' [sources] %d of %d groups are cut by the border of the valid area in the original image: %d placed across the border in the simulation (random position and depth)'
                          % (int(np.sum(cut_grp)), len(ugrp), n_cut_placed))
                if rep_in_grp:
                    print(' [sources] SIM_SRCS_BORDER_CUT: %d of them contain a source with radial/elliptical patterns: %d placed across the SAME border at the SAME depth (random position along it), %d at their original position (no position along that border keeps >= 90%% of the zone of the patterns)'
                          % (len(rep_in_grp), n_rep_same, n_rep_orig))
            else:
                pick = np.random.randint(0, np.size(valid_inj[0]), N_final)
                x_positions = np.clip(valid_inj[1][pick] + np.random.uniform(-0.5, 0.5, N_final), 0, nx - 1)
                y_positions = np.clip(valid_inj[0][pick] + np.random.uniform(-0.5, 0.5, N_final), 0, ny - 1)
                # sources needing more than 2 FWHM from the border:
                # position redrawn (up to 200 times), else the one with the largest margin
                for i_ in np.where(d_req > 2.*FWHM_PIX_max*1.0001)[0]:
                    best_ = (dist_border_inj[int(round(y_positions[i_])), int(round(x_positions[i_]))] - d_req[i_], x_positions[i_], y_positions[i_])
                    for _try in range(200):
                        if best_[0] > 0:
                            break
                        pk = np.random.randint(0, np.size(valid_inj[0]))
                        xt_ = valid_inj[1][pk] + np.random.uniform(-0.5, 0.5); yt_ = valid_inj[0][pk] + np.random.uniform(-0.5, 0.5)
                        m_ = dist_border_inj[int(np.clip(round(yt_), 0, ny-1)), int(np.clip(round(xt_), 0, nx-1))] - d_req[i_]
                        if m_ > best_[0]:
                            best_ = (m_, xt_, yt_)
                    if best_[0] <= 0:
                        n_border_fail += 1
                    x_positions[i_], y_positions[i_] = best_[1], best_[2]
        else:
            x_positions = np.random.uniform(0, nx - 1, N_final)
            y_positions = np.random.uniform(0, ny - 1, N_final)
        if n_border_fail > 0:
            print(' [sources] %d sources could not be placed at their required distance from the border (image too small): position with the largest margin used' % n_border_fail)
        # SRCS_POSITION (AUTO mode): sources injected at their original positions,
        # all of them (ORIGINAL) or only the groups of components containing a source with measured
        # radial/elliptical patterns (ORIGINAL_REP; the other sources keep the random positions
        # drawn above). In pointed observations the dominant source is at the centre of the field:
        # placed at random near the border, it lost part of its own patterns outside the image
        # (J1229: elliptical patterns of the simulated 3C273 at 9 pixels from the edge, rms x0.05).
        # These sources are not jittered (random shift below), so that the patterns of their own
        # source are exactly centred on them, as in the original image.
        keep_orig = np.zeros(N_final, dtype=bool)
        if SRCS_POSITION!='RANDOM':
            if src_x_orig is not None and len(src_x_orig)==N_final:
                if SRCS_POSITION=='ORIGINAL':
                    keep_orig[:] = True
                elif rep_grp_of_done is not None:
                    g_rep_ = [g_ for g_, d_ in zip(rep_grp_of_done, rep_done) if g_ > 0 and len(d_.get('kern_meas', {})) > 0]
                    keep_orig = np.isin(src_group, g_rep_)
                x_positions = np.where(keep_orig, src_x_orig, x_positions)
                y_positions = np.where(keep_orig, src_y_orig, y_positions)
                print(f"   → SRCS_POSITION={SRCS_POSITION}: {np.sum(keep_orig)} of {N_final} sources injected at their original position"
                      + ("" if SRCS_POSITION=='ORIGINAL' else " (sources with radial/elliptical patterns and their components)"))
            else:
                print(f"   → SRCS_POSITION={SRCS_POSITION} ignored (no original positions: SRCS_SIM_METHOD={SRCS_SIM_METHOD}): random positions")
        # SRCS_TYPE Original, SRCS_POSITION Random/Original_REP: the groups that cannot be moved stay at
        # their original position
        if np.any(tmpl_fix):
            keep_orig |= tmpl_fix
            x_positions = np.where(tmpl_fix, src_x_orig, x_positions)
            y_positions = np.where(tmpl_fix, src_y_orig, y_positions)
        # The groups chosen as spurious follow the simulated counterpart of their source with
        # patterns: original offset from that source rotated by their small random angle, plus the shift of its counterpart
        n_sp_out_ = 0
        if spur_follow and src_group is not None and len(src_group)==N_final and src_x_orig is not None and len(src_x_orig)==N_final:
            for gid, (j_, dth_) in spur_follow.items():
                mo_ = np.where(src_group == rep_grp_of_done[j_])[0]
                mc_ = np.where(src_group == gid)[0]
                if len(mo_)==0 or len(mc_)==0:
                    continue
                sx_o = x_positions[mo_[0]] - src_x_orig[mo_[0]]; sy_o = y_positions[mo_[0]] - src_y_orig[mo_[0]]
                xo_, yo_ = float(rep_done[j_]['x']), float(rep_done[j_]['y'])
                dx_, dy_ = src_x_orig[mc_] - xo_, src_y_orig[mc_] - yo_
                c_, s_ = np.cos(dth_), np.sin(dth_)
                x_positions[mc_] = xo_ + sx_o + c_*dx_ - s_*dy_
                y_positions[mc_] = yo_ + sy_o + s_*dx_ + c_*dy_
                xr_ = np.round(x_positions[mc_]).astype(int); yr_ = np.round(y_positions[mc_]).astype(int)
                ins_ = (xr_>=0) & (xr_<nx) & (yr_>=0) & (yr_<ny)
                ins_[ins_] = Masked_P_data[yr_[ins_], xr_[ins_]] != Mask_P_val
                n_sp_out_ += int(np.sum(~ins_))
            print(' [spurious] %d groups (%d components) placed around the counterparts of their sources; %d components fall outside the valid area (not injected, as the patterns there)'
                  % (len(spur_follow), int(np.sum(np.isin(src_group, list(spur_follow.keys())))), n_sp_out_))
        # Integer shift of the groups simulated with their own original pixels (the
        # same for all their components; no interpolation of the original pixels). after the placement
        # of the spurious groups, which can be copies too (SRCS_TYPE Original): the copy follows the
        # new position of their first component (rigid shift, no rotation of the pixels)
        for gid, tg in tmpl_grp.items():
            mg_ = np.where(src_group == gid)[0]
            sx_t = int(np.round(x_positions[mg_[0]] - src_x_orig[mg_[0]])); sy_t = int(np.round(y_positions[mg_[0]] - src_y_orig[mg_[0]]))
            x_positions[mg_] = src_x_orig[mg_] + sx_t
            y_positions[mg_] = src_y_orig[mg_] + sy_t
            tg['shift'] = (sx_t, sy_t)
        # SRCS_TYPE=Realistic: where the deformed sources are placed (peak of the original source -> peak of
        # its simulated counterpart; before the random sub-pixel jitter of the injection)
        if 'real_info' in locals() and real_info and src_group is not None and len(src_group)==N_final:
            l_rc_ = []
            for d_ in sorted(real_info, key=lambda d: -abs(d['flux']))[:10]:
                mg_ = np.where(src_group == d_['gid'])[0]
                if len(mg_)==0:
                    continue
                l_rc_.append('(%.0f, %.0f) -> (%.0f, %.0f)%s' % (d_['x'], d_['y'], d_['x'] + x_positions[mg_[0]] - src_x_orig[mg_[0]],
                                                                  d_['y'] + y_positions[mg_[0]] - src_y_orig[mg_[0]], ' flipped' if d_['flip'] else ''))
            print(' [sources] SRCS_TYPE=Realistic: counterparts of the brightest deformed sources (peak x, y): ' + '; '.join(l_rc_))
        tmpl_st = []
        Valid_injected = np.zeros(N_final, dtype=bool)
        # peak and peak position of each injected component (patterns)
        comp_pk = np.zeros(N_final); comp_py = np.zeros(N_final, dtype=int); comp_px = np.zeros(N_final, dtype=int)
        PA_vect = np.random.uniform(0, 360, N_final)
        if pa_fix is not None and len(pa_fix)==N_final:
            PA_vect = np.where(np.isfinite(pa_fix), pa_fix, PA_vect)   # Orientation of the model components
        max_shift = 1.0

        for i, (x0, y0, flux, size_factor, axis_ratio, pa) in enumerate(zip(x_positions, y_positions, fluxes, size_factors, axis_ratios, PA_vect)):
            if not (0 <= int(round(x0)) < nx and 0 <= int(round(y0)) < ny):
                continue
            if Masked_P_data[int(round(y0)), int(round(x0))] == Mask_P_val:
                continue
            Valid_injected[i] = True
            sh_ = 0. if (keep_orig[i] or no_jit_[i]) else 1.   # no random shift at the original positions (SRCS_POSITION) and for the groups with patterns placed at the same distance from the border
            x0_shifted = x0 + sh_*np.random.uniform(-max_shift, max_shift)
            y0_shifted = y0 + sh_*np.random.uniform(-max_shift, max_shift)
            x0_int, y0_int = int(round(x0_shifted)), int(round(y0_shifted))

            # Source model = intrinsic (elliptical Gaussian) shape convolved with the beam.
            # - size_factor = observed size / PSF sigma -> intrinsic sigma = sigma_PSF*sqrt(size_factor^2-1)
            # - only the INTRINSIC shape has the position angle of the source; the beam keeps its own
            #   position angle, as in real interferometric images.
            if size_factor > 1.0:
                # intrinsic axes giving exactly the measured area (same peak)
                sigma_x, sigma_y = src_intrinsic_sigmas(size_factor, axis_ratio, pa, SPSF_a, SPSF_b, SPSF_pa)   # PSF of the sources
                kernel = Gaussian2DKernel(x_stddev=sigma_x, y_stddev=sigma_y, theta=np.deg2rad(pa))
                psf_resized_LARGE = convolve_fft(psf_norm_LARGE, kernel, normalize_kernel=True)
                psf_resized_LARGE /= np.sum(psf_resized_LARGE)
            else:
                psf_resized_LARGE = psf_norm_LARGE.copy()

            psf_rotated = psf_resized_LARGE  # (no rotation of the beam)
            psf_scaled_LARGE = psf_rotated * flux
            if mg_model is not None and mg_model[i]:
                # Component of a multi-Gaussian model at its exact (sub-pixel) position
                psf_scaled_LARGE = mg_stamp(psf_norm_LARGE.shape, x0_shifted - x0_int, y0_shifted - y0_int, flux, size_factor, axis_ratio, pa,
                                            SPSF_a, SPSF_b, SPSF_pa)

            psf_ny, psf_nx = psf_scaled_LARGE.shape
            x1 = max(0, x0_int - psf_nx // 2)
            x2 = min(nx, x0_int + psf_nx // 2)
            y1 = max(0, y0_int - psf_ny // 2)
            y2 = min(ny, y0_int + psf_ny // 2)
            psf_x1 = max(0, psf_nx // 2 - x0_int)
            psf_x2 = psf_x1 + (x2 - x1)
            psf_y1 = max(0, psf_ny // 2 - y0_int)
            psf_y2 = psf_y1 + (y2 - y1)

            stamp_mask = np.isclose(sim_data[y1:y2, x1:x2], Mask_P_val, atol=1e-12)
            psf_stamp = psf_scaled_LARGE[psf_y1:psf_y2, psf_x1:psf_x2].copy()
            psf_stamp[stamp_mask] = 0.0
            sim_data[y1:y2, x1:x2] += psf_stamp
            sim_srcs_map[y1:y2, x1:x2] += psf_stamp
            if tmpl_comp[i]:
                tmpl_st.append((y1, y2, x1, x2, psf_stamp))
            if psf_stamp.size>0:
                py_, px_ = np.unravel_index(np.argmax(psf_stamp), psf_stamp.shape)
                comp_pk[i], comp_py[i], comp_px[i] = np.max(psf_stamp), y1+py_, x1+px_
            if psf_stamp.size>0 and np.max(psf_stamp)>=rep_thr_abs:   # Sources carrying patterns
                # point at the source position with weight = peak x beam area, the same quantity
                # used to normalize the kernel in the original image (the kernel already includes
                # the smoothing by the beam and the extension of the cause source: convolving it
                # with the source map would smooth twice; weighting extended sources by their total
                # flux would overestimate their patterns, MKAT: x4)
                py_, px_ = np.unravel_index(np.argmax(psf_stamp), psf_stamp.shape)
                sim_srcs_rep_map[y1+py_, x1+px_] += np.max(psf_stamp)*np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
                sim_srcs_rep_peak[y1+py_, x1+px_] = max(sim_srcs_rep_peak[y1+py_, x1+px_], np.max(psf_stamp))

        # SRCS_TYPE='ORIGINAL': the sources removed from the original image ('sources only'
        # map) copied into the simulation in place of the Gaussian models injected above (at their
        # original positions, see SRCS_TYPE). The original pixels contain also the original noise
        # (and the other small-scale components): inside the sources only the original pixels
        # (image - bck1); within 1 FWHM around them original and simulation blended with constant
        # noise variance (weights t and sqrt(1 - t^2), t from 1 at the source border to 0); outside
        # only the simulation. The large-scale background (bck1) is the simulated one everywhere.
        # The corrections added below (noise halos, correlation with the sources, bowls, radial/
        # elliptical patterns) are weighted by sqrt(1 - t^2): the original pixels already contain them
        w_sim_bg=None
        if SRCS_TYPE=='ORIGINAL' and SRCS_POSITION=='ORIGINAL':
            from scipy.ndimage import distance_transform_edt as _edt_o
            valid_o=(Masked_P_data!=Mask_P_val)
            fp_o=valid_o & (data_srcs_only!=0)
            t_o=np.where(fp_o, 1., np.clip(1.-_edt_o(~fp_o)/max(FWHM_PIX_max, 1.), 0., 1.))
            t_o=np.where(valid_o, t_o, 0.)
            w_sim_bg=np.sqrt(np.clip(1.-t_o**2, 0., 1.))
            if BCK1_TYPE=='SIMULATE' and 'sim_bck_Ls' in locals():
                L_o=np.where(valid_o, sim_bck_Ls, 0.)
            elif BCK1_TYPE=='ORIGINAL':
                L_o=np.where(valid_o, data_bck1, 0.)
            else:
                L_o=np.zeros(np.shape(sim_data))
            bg_o=np.where(valid_o, sim_data-sim_srcs_map, 0.)
            orig_o=np.where(valid_o, NPdata-data_bck1, 0.)
            sim_data[valid_o]=(L_o+w_sim_bg*(bg_o-L_o)+t_o*orig_o)[valid_o]
            print(' [sources] SRCS_TYPE=Original: the %d sources removed from the original image copied into the simulation (%d pixels, total flux %.4g; '
                  'Gaussian models used only to attach patterns/halos: total flux %.4g); blended with the simulation within 1 FWHM around them'
                  % (int(ndi_label(fp_o)[1]), int(np.sum(fp_o)), np.sum(data_srcs_only[fp_o]), np.sum(sim_srcs_map[valid_o])))
            sim_srcs_map=np.where(valid_o, data_srcs_only, 0.)
        # The Gaussian models of the selected groups replaced by the original pixels of
        # their source (image - bck1, shifted by the integer shift of the group), as SRCS_TYPE='ORIGINAL' does for
        # all the sources at their original positions: inside the source only the original pixels (with the
        # original noise and small-scale components), within 1 FWHM around it original and simulation blended
        # with constant noise variance (weights t and sqrt(1 - t^2)); the corrections added below (noise halos,
        # correlation with the sources, bowls, radial/elliptical patterns) are weighted by sqrt(1 - t^2) (w_sim_bg)
        if tmpl_grp:
            from scipy.ndimage import distance_transform_edt as _edt_t
            valid_t_=(Masked_P_data!=Mask_P_val)
            G_t=np.zeros(np.shape(sim_data))
            for (y1_, y2_, x1_, x2_, st_) in tmpl_st:
                G_t[y1_:y2_, x1_:x2_]+=st_
            sim_data=np.where(valid_t_, sim_data-G_t, sim_data)
            sim_srcs_map=np.where(valid_t_, sim_srcs_map-G_t, sim_srcs_map)
            if BCK1_TYPE=='SIMULATE' and 'sim_bck_Ls' in locals():
                L_t=np.where(valid_t_, sim_bck_Ls, 0.)
            elif BCK1_TYPE=='ORIGINAL':
                L_t=np.where(valid_t_, data_bck1, 0.)
            else:
                L_t=np.zeros(np.shape(sim_data))
            orig_t=np.where(valid_t_, NPdata-data_bck1, 0.)
            w_t=np.ones(np.shape(sim_data))
            f_in_t=[]
            for gid, tg in tmpl_grp.items():
                sx_t, sy_t = tg['shift']
                ys_, xs_ = tg['fp']
                yn_, xn_ = ys_+sy_t, xs_+sx_t
                ok_ = (yn_>=0) & (yn_<ny) & (xn_>=0) & (xn_<nx)
                ok_[ok_] &= valid_t_[yn_[ok_], xn_[ok_]]
                if tg['flux'] != 0.:
                    f_in_t.append(np.sum(data_srcs_only[ys_[ok_], xs_[ok_]])/tg['flux'])
                if not np.any(ok_):
                    continue
                r_t=int(np.ceil(2.*FWHM_PIX_max))+1
                Ya, Yb = max(yn_[ok_].min()-r_t, 0), min(yn_[ok_].max()+r_t+1, ny)
                Xa, Xb = max(xn_[ok_].min()-r_t, 0), min(xn_[ok_].max()+r_t+1, nx)
                fpb=np.zeros((Yb-Ya, Xb-Xa), dtype=bool)
                fpb[yn_[ok_]-Ya, xn_[ok_]-Xa]=True
                t_=np.where(fpb, 1., np.clip(1.-_edt_t(~fpb)/max(FWHM_PIX_max, 1.), 0., 1.))
                yy_t, xx_t = np.mgrid[Ya:Yb, Xa:Xb]
                yo_t, xo_t = yy_t-sy_t, xx_t-sx_t
                inn_=(yo_t>=0) & (yo_t<ny) & (xo_t>=0) & (xo_t<nx)
                inn_[inn_] &= valid_t_[yo_t[inn_], xo_t[inn_]]
                inn_ &= valid_t_[Ya:Yb, Xa:Xb]
                t_=np.where(inn_, t_, 0.)
                o_=np.zeros(t_.shape); o_[inn_]=orig_t[yo_t[inn_], xo_t[inn_]]
                src_=np.zeros(t_.shape); src_[fpb & inn_]=data_srcs_only[yo_t[fpb & inn_], xo_t[fpb & inn_]]
                w_=np.sqrt(np.clip(1.-t_**2, 0., 1.))
                S_cur=sim_srcs_map[Ya:Yb, Xa:Xb].copy()
                X_cur=sim_data[Ya:Yb, Xa:Xb].copy()
                Lb_=L_t[Ya:Yb, Xa:Xb]
                m_=valid_t_[Ya:Yb, Xa:Xb]
                sim_data[Ya:Yb, Xa:Xb]=np.where(m_, Lb_+w_*(X_cur-S_cur-Lb_)+t_*o_+S_cur, X_cur)
                sim_srcs_map[Ya:Yb, Xa:Xb]=np.where(m_, S_cur+src_, S_cur)
                w_t[Ya:Yb, Xa:Xb]*=np.where(m_, w_, 1.)
            w_sim_bg=w_t
            n_cp_ = sum(1 for tg in tmpl_grp.values() if tg['flux'] != 0.)
            print(' [sources] %s: %d sources %s with their own original pixels (integer shift; total flux %.4g, fraction inside the valid area %.3f-%.3f); '
                  'blended with the simulation within 1 FWHM around them'
                  % ('SRCS_TYPE=Original', n_cp_, 'copied', sum(tg['flux'] for tg in tmpl_grp.values()),
                     min(f_in_t) if f_in_t else np.nan, max(f_in_t) if f_in_t else np.nan))
            PS_rep.add_note('Sources: all the sources are copies of the original ones (SRCS_TYPE=Original), moved with their group to the positions chosen with SRCS_POSITION=%s '
                            '(integer shift); %d stay at their original position (touching the border of the valid area or too large to lie entirely inside it).'
                            % (SRCS_POSITION, sum(1 for tg in tmpl_grp.values() if tg['fixed'])))
        if mg_info:
            PS_rep.add_note('Sources: %d island(s) of the source map not described by the Gaussian models of the catalog (chi^2 test, z > %g) simulated with fitted multi-Gaussian models (%d components, %s); the others are catalog Gaussians.'
                            % (len(mg_info), SRC_MULTIGAUSS_Z, int(np.sum(mg_model)) if mg_model is not None else 0,
                               'fitted orientation'))
        if spur_ is not None:
            PS_rep.add_note('Sources: part of the detections are spurious (crests of the artefacts around bright sources, noise peaks). They resemble sources and cannot be '
                            'identified one by one; only their number is measurable: %.0f of the %d detections of the deep catalog are expected spurious, from the %d detections '
                            'of the same extraction on the sign-inverted image (artefacts and noise have both signs, real sources are positive only), counted as a function of '
                            'the height in units of the local fluctuation level. The source comparisons include them on both sides. In the zones of high local level around the '
                            'sources with radial/elliptical patterns, %d groups chosen at random with that fraction follow the simulated counterpart of their source (same '
                            'distance, angle within +-%g FWHM of arc); the other sources are simulated as before.'
                            % (spur_['n_exp'], spur_['n_pos'], spur_['n_neg'], spur_.get('n_follow', 0), SRC_SPUR_ARC))
        # Excess of noise around the simulated sources that receive
        # radial/elliptical patterns: the own counterpart of a source with a halo (moved with it,
        # same halo), the other injected sources above the threshold of the patterns (halo of the
        # source nearest in flux, scaled by the flux^2)
        if noise_halos and sim_noise_base is not None:
            valid_h=(Masked_P_data!=Mask_P_val)
            beam_area_h=np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
            items_s=[]
            own_h=np.zeros(N_final, dtype=bool)
            if rep_grp_of_done is not None and src_group is not None and (len(src_group) == N_final):
                # counterparts of ALL the sources with patterns: their own halo, or none if theirs was not
                # significant (not the halo of another source)
                for j_, d_ in enumerate(rep_done):
                    if rep_grp_of_done[j_]<=0 or not (d_.get('sig_r') or d_.get('sig_e')):
                        continue
                    mg_=(src_group==rep_grp_of_done[j_])
                    own_h|=mg_
                    if j_ not in noise_halos:
                        continue
                    ok_=np.where(mg_ & Valid_injected)[0]
                    if len(ok_)==0:
                        continue
                    jj_=ok_[0]
                    items_s.append((d_['x']+x_positions[jj_]-src_x_orig[jj_], d_['y']+y_positions[jj_]-src_y_orig[jj_], 1., noise_halos[j_]))
            n_own_h=len(items_s)
            for i_ in np.where(Valid_injected & ~own_h & (comp_pk>=rep_thr_abs))[0]:
                j_=noise_halo_nearest(noise_halos, rep_done, comp_pk[i_]*beam_area_h)
                if j_ is not None:
                    items_s.append((comp_px[i_], comp_py[i_], (comp_pk[i_]*beam_area_h/rep_done[j_]['flux_norm'])**2, noise_halos[j_]))
            if items_s:
                H_s=noise_halo_map(sim_data.shape, items_s, FWHM_PIX_max)
                fac_s=np.where(valid_h, np.sqrt((noise_halo_base+H_s)/noise_halo_base), 1.)
                d_noise_h=np.where(valid_h, sim_noise_base*(fac_s-1.), 0.)
                if w_sim_bg is not None:
                    d_noise_h=d_noise_h*w_sim_bg
                sim_data[valid_h]=sim_data[valid_h]+d_noise_h[valid_h]
                print(' [noise halo] added around %d simulated counterparts and %d other simulated sources above the threshold of the patterns' % (n_own_h, len(items_s)-n_own_h))
                if DEBUG==True:
                    fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_nosrcs_bck3_HF_REP_sub_'+original_image_name, np.where(valid_h, sim_noise_base*fac_s, Mask_P_val), header, overwrite=True)
        # Correlation between injected sources and source-free simulation:
        # the difference between the correlated and the original sim_0 is added to the final image
        # (AUTO mode only: with USER the injected population is unrelated to the original sources)
        if SRCS_SIM_METHOD == 'AUTO' and np.sum(Valid_injected) > 0:
            # Source-free original image without the isolated radial/
            # elliptical patterns (the source-free simulation sim_0 does not contain them either);
            # img_norm_compare2 is already without them (patterns subtracted early):
            # nothing to subtract
            pat_ref_=0.
            sim0_corr=correlate_with_partner(sim_data_sim0, sim_srcs_map, img_norm_compare2-pat_ref_, data_srcs_only, PS_valid, smooth_modes=PS_MATCH_SMOOTH, taper_pix=PS_taper_pix, k_max=1./FWHM_PIX_max, label='source-free simulation vs injected sources')
            d_corr_=sim0_corr - sim_data_sim0
            if w_sim_bg is not None:
                d_corr_=d_corr_*w_sim_bg
            sim_data[PS_valid] = sim_data[PS_valid] + d_corr_[PS_valid]
            # Mean bowl profile around the injected sources matched
            # to that around the original sources (per peak bin, vs distance from the source edge)
            sig_bw=1.4826*np.median(np.abs(img_norm_compare2[PS_valid]-np.median(img_norm_compare2[PS_valid])))
            bowl_corr, bowl_lines=src_bowl_correction(np.where(PS_valid, img_norm_compare2, 0.), np.where(PS_valid, data_srcs_only, 0.),
                                                      np.where(PS_valid, sim_data-sim_srcs_map, 0.), sim_srcs_map, PS_valid, sig_bw, FWHM_PIX_max)
            print(' [bowls] mean background profile around the sources [noise sigma], rings at '+' '.join('%g' % e_ for e_ in (0., .5, 1., 1.5, 2., 3., 4., 6.))+' FWHM from the source edge:')
            for l_ in bowl_lines:
                print('   '+l_)
            if np.any(bowl_corr):
                if w_sim_bg is not None:
                    bowl_corr=bowl_corr*w_sim_bg
                sim_data[PS_valid] = sim_data[PS_valid] + bowl_corr[PS_valid]
                _, chk_=src_bowl_correction(np.where(PS_valid, img_norm_compare2, 0.), np.where(PS_valid, data_srcs_only, 0.),
                                            np.where(PS_valid, sim_data-sim_srcs_map, 0.), sim_srcs_map, PS_valid, sig_bw, FWHM_PIX_max)
                print(' [bowls] after the correction (remaining difference in the last column):')
                for l_ in chk_:
                    print('   '+l_)
            else:
                print(' [bowls] no correction applied')

        # Bowls: the local background of the sources removed from the original backgrounds (see
        # src_bowl_population()) added around the simulated counterpart of each source, moved with its group (the
        # integer shift of the group: median of position - original position of its injected components). Added after
        # the correlation/bowl corrections (measured on the original images without it) and before the radial/elliptical
        # patterns (isolated from the original image with it)
        rep_bowls_=None
        if src_att_bg is not None and SRCS_SIM_METHOD=='AUTO' and 'grp_lab' in locals() and src_group is not None and len(src_group)==N_final:
            valid_ab_=(Masked_P_data!=Mask_P_val)
            def bowls_on_sim_(unif_=None):   # unif_: None all, True only the uniform part of the patterns, False only the bowls
                # map of the bowls around the simulated counterparts (with the current profile of src_att_bg)
                # bowls and uniform part built separately; the uniform part solved around
                # each simulated counterpart after the bowls (see below)
                att_d_=np.zeros(np.shape(sim_data)); att_u_=np.zeros(np.shape(sim_data))
                n_att_=0; n_lost_=0; plc_=[]
                for it_ in src_att_bg['items']:
                    uu_=bool(it_.get('unif'))
                    sel_=(unif_ is None or uu_==unif_)
                    gid_=int(grp_lab[it_['y'], it_['x']])
                    mg_=np.where((src_group==gid_) & Valid_injected)[0] if gid_>0 else np.zeros(0, dtype=int)
                    if len(mg_)==0:
                        n_lost_+=int(sel_)   # no injected counterpart (source not in the simulated population)
                        continue
                    sx_=int(np.round(np.median(x_positions[mg_]-src_x_orig[mg_]))); sy_=int(np.round(np.median(y_positions[mg_]-src_y_orig[mg_])))
                    ya_, yb_, xa_, xb_ = it_['box']
                    map_=bowl_item_map(it_, src_att_bg)   # stored (SIGNIF) or rebuilt from the relation (RELATION)
                    rf_=(real_flip if 'real_flip' in locals() else {}).get(gid_)
                    if rf_ is not None:
                        # SRCS_TYPE=Realistic: source flipped by 180 deg around its peak (ax, ay): its local
                        # background flipped with it (pixel (y, x) -> (2 ay - y, 2 ax - x))
                        ax_, ay_ = rf_
                        ya_, yb_, xa_, xb_ = 2*ay_-yb_+1, 2*ay_-ya_+1, 2*ax_-xb_+1, 2*ax_-xa_+1
                        map_=map_[::-1, ::-1]
                    Ya_, Yb_, Xa_, Xb_ = ya_+sy_, yb_+sy_, xa_+sx_, xb_+sx_
                    cy1_, cy2_, cx1_, cx2_ = max(Ya_, 0), min(Yb_, ny), max(Xa_, 0), min(Xb_, nx)
                    if cy1_>=cy2_ or cx1_>=cx2_:
                        n_lost_+=int(sel_)
                        continue
                    n_att_+=int(sel_)
                    if uu_ and it_.get('dmap') is not None:
                        plc_.append((it_, map_, rf_ is not None, Ya_, Xa_, cy1_, cy2_, cx1_, cx2_))
                        continue
                    (att_u_ if uu_ else att_d_)[cy1_:cy2_, cx1_:cx2_]+=map_[cy1_-Ya_:cy2_-Ya_, cx1_-Xa_:cx2_-Xa_]
                tap_=np.ones(np.shape(sim_data)); fz_sim_=np.zeros(np.shape(sim_data), dtype=bool)
                if src_att_bg.get('beam') is not None:
                    # Nothing under the simulated sources (pixels of the islands of
                    # the source map with injected components, moved and flipped as the sources), as in the original image
                    from scipy.ndimage import find_objects as _fobj_ab
                    fp_sim_=np.zeros(np.shape(sim_data), dtype=bool)
                    sl_ab_=_fobj_ab(grp_lab)
                    for gid_ in np.unique(src_group[Valid_injected]):
                        gid_=int(gid_)
                        if gid_<1 or gid_>n_grp_lab or sl_ab_[gid_-1] is None:
                            continue
                        mg_=np.where((src_group==gid_) & Valid_injected)[0]
                        sx_=int(np.round(np.median(x_positions[mg_]-src_x_orig[mg_]))); sy_=int(np.round(np.median(y_positions[mg_]-src_y_orig[mg_])))
                        yf_, xf_ = np.nonzero((grp_lab[sl_ab_[gid_-1]]==gid_) & (data_srcs_only[sl_ab_[gid_-1]]!=0))
                        yf_=yf_+sl_ab_[gid_-1][0].start; xf_=xf_+sl_ab_[gid_-1][1].start
                        vf_=ves_only3_[yf_, xf_]
                        rf_=(real_flip if 'real_flip' in locals() else {}).get(gid_)
                        if rf_ is not None:
                            yf_, xf_ = 2*int(rf_[1])-yf_, 2*int(rf_[0])-xf_
                        yf_=yf_+sy_; xf_=xf_+sx_
                        in_=(yf_>=0) & (yf_<ny) & (xf_>=0) & (xf_<nx)
                        fz_sim_[yf_[in_], xf_[in_]]=True   # zero on all the source pixels
                        in_=in_ & ~vf_
                        fp_sim_[yf_[in_], xf_[in_]]=True
                    tap_=np.where(fz_sim_, 0., bowl_source_taper(fp_sim_, src_att_bg['beam']))
                wb_=np.where(valid_ab_, tap_*(w_sim_bg if w_sim_bg is not None else 1.), 0.)
                att_d_=att_d_*wb_; att_u_=att_u_*wb_
                if plc_:
                    # uniform part around each simulated counterpart (brightest first, as measured):
                    # profile solved so that the mean of each ring over its clean pixels (> 0.5 FWHM from the simulated source
                    # pixels, as in the measurement) of [simulated sources + bowls + uniform part] equals the measured mean of the
                    # original ring: uniform part = original - what the simulation already puts there (the simulated sources
                    # extend beyond the islands of the original ones). Previous counterparts: their injected part minus the
                    # part removed from the original (which the later measurements did not see)
                    Rb_=np.where(valid_ab_, sim_srcs_map, 0.)+att_d_
                    cl_=valid_ab_ & ~fz_sim_ & (tap_>0.5)
                    for (it_, map_, fl_, Ya_, Xa_, cy1_, cy2_, cx1_, cx2_) in plc_:
                        dm_=it_['dmap'][::-1, ::-1] if fl_ else it_['dmap']
                        s_=(slice(cy1_, cy2_), slice(cx1_, cx2_))
                        dloc_=dm_[cy1_-Ya_:cy2_-Ya_, cx1_-Xa_:cx2_-Xa_]; mloc_=map_[cy1_-Ya_:cy2_-Ya_, cx1_-Xa_:cx2_-Xa_]
                        st_=float(it_['step']); nr_=int(it_['n_ring']); j0_=int(it_['j0'])
                        jl_=np.where(np.isfinite(dloc_), np.floor(np.where(np.isfinite(dloc_), dloc_, 0.)/st_+0.5), -1).astype(int)
                        q_=cl_[s_] & (jl_>=1) & (jl_<=nr_)
                        nq_=np.bincount(jl_[q_], minlength=nr_+1)[:nr_+1]; Rm_=np.bincount(jl_[q_], Rb_[s_][q_], minlength=nr_+1)[:nr_+1]/np.maximum(nq_, 1)
                        tg_=np.asarray(it_['tgt'], float)-np.asarray(it_['we'], float)*Rm_
                        je_=it_.get('j_end')
                        b_=unif_ring_solve(np.where(q_, dloc_, np.nan), st_, nr_, j0_, tg_, wb_[s_], q_, j_end=je_)
                        if b_ is None:
                            add_=mloc_*wb_[s_]
                        elif je_ is not None:
                            add_=unif_profile(dloc_, st_, b_, je_)*wb_[s_]
                            if it_.get('tail') is not None:   # end of the bck1 share at the bck1 scale
                                tl_=it_['tail'][::-1, ::-1] if fl_ else it_['tail']
                                add_=add_+tl_[cy1_-Ya_:cy2_-Ya_, cx1_-Xa_:cx2_-Xa_]*wb_[s_]
                        else:
                            rk_=st_*np.arange(nr_+2)
                            add_=np.interp(np.where(np.isfinite(dloc_), dloc_, rk_[-1]+1.), rk_, b_, right=0.)*wb_[s_]
                        if unif_ is None:
                            fin_=np.isfinite(np.asarray(it_['tgt'], float))
                            print(' [REP] uniform part, counterpart of (x=%d, y=%d): rings %d, mean of simulated sources+bowls in the rings: largest %.4g, median %.4g; measured target: largest %.4g'
                                  % (it_['x'], it_['y'], int(np.sum(fin_)), np.max(np.abs(Rm_[fin_])) if np.any(fin_) else 0., np.median(Rm_[fin_]) if np.any(fin_) else 0.,
                                     np.max(np.abs(np.asarray(it_['tgt'], float)[fin_])) if np.any(fin_) else 0.))
                        att_u_[s_]+=add_
                        Rb_[s_]+=add_-mloc_*wb_[s_]
                att_sim=att_d_+att_u_ if unif_ is None else (att_u_ if unif_ else att_d_)
                return att_sim, n_att_, n_lost_
            att_sim, n_att_, n_lost_ = bowls_on_sim_()
            unif_sim_=bowls_on_sim_(True)[0] if np.any(unif_meas_) else np.zeros(np.shape(sim_data))
            sim_data[valid_ab_]=sim_data[valid_ab_]+att_sim[valid_ab_]
            print(' [sources] Local background added around %d simulated counterparts (%d sources without injected counterpart: '
                  'their local background is not simulated); integral %.4g (original %.4g)'
                  % (n_att_, n_lost_, np.sum(att_sim[valid_ab_]), np.sum((src_att_bg['D1']+src_att_bg['D2'])[valid_ab_])))
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_Bowls_'+original_image_name, np.where(valid_ab_, att_sim-unif_sim_, Mask_P_val).astype(np.float32), header, overwrite=True)
            if np.any(unif_sim_):
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_Uniform_Patterns_'+original_image_name, np.where(valid_ab_, unif_sim_, Mask_P_val).astype(np.float32), header, overwrite=True)
            def rep_bowls_():
                if np.any(unif_sim_[valid_ab_]!=0) and np.any(unif_meas_[valid_ab_]!=0):
                  PS_rep.add('Uniform part of the patterns', np.where(valid_ab_, unif_meas_, Mask_P_val), np.where(valid_ab_, unif_sim_, Mask_P_val), priority=25,
                           hist_nonzero=True, sig_stat='std', description='Uniform part (same value over the 360 degrees, positive or negative) of the radial/elliptical patterns around the '
                                       'bright sources of the original image, removed from its backgrounds, vs the same replicated as it is around their simulated counterparts.')
                if np.any((att_sim-unif_sim_)[valid_ab_]!=0) and np.any((att_meas_-unif_meas_)[valid_ab_]!=0):
                  PS_rep.add('Bowls around the sources', np.where(valid_ab_, att_meas_-unif_meas_, Mask_P_val), np.where(valid_ab_, att_sim-unif_sim_, Mask_P_val), priority=34,
                           hist_nonzero=True, sig_stat='std',
                           description=(('Local background attached to the sources (bowls): deficits around the sources of the original image, measured in rings with '
                                        'the shape of the beam up to the distance where they cannot be distinguished from those at random points (one curve flux - bowl for all the sources), removed from its '
                                        'large-scale background and source-free image (original), vs the same bowls added around the simulated counterparts (simulation). '
                                        '%d source(s).' % n_att_)))

        # Patterns of the simulated sources = their map
        # (sources brighter than the same threshold used for the original image) convolved
        # with the pattern kernels per unit flux (radial and elliptical separately)
        if len(rep_kernels) > 0:
            rep_out_mask=(Masked_P_data!=Mask_P_val) & (BW_map>0)
            rep_sim_parts={}
            rep_own_c={}     # pattern contribution of each simulated counterpart
            rep_oth_c={}     # contribution of the other simulated sources, per kernel of origin
            rep_oth_pos={}   # positions (x, y) of those other sources, per kind and kernel of origin
            rep_iso_info=None
            rep_cp_pos={}
            beam_area_s=np.pi/(4.*np.log(2.))*FWHM_PIX_x*FWHM_PIX_y
            key_s='kern_sim' if REP_TYPE=='SIMULATE' else 'kern_meas'
            for kind_, orig_ in (('RAD', rep_rad_orig), ('ELL', rep_ell_orig)):
                # zone of the patterns of the j-th source of rep_done (kind_) around the given
                # centres (None without centres); total of the contributions = sum of rep_own_c and rep_oth_c (sum_ok_)
                # or zone of all of them (zone_tot_)
                def _zone_j_(j_, centres_):
                    if not centres_:
                        return None
                    return rep_zone_weight((ny, nx), centres_, rep_done[j_]['r_core'], rep_done[j_].get('rlim', {}).get(kind_), FWHM_PIX_max, r_max=rep_rmax)
                sum_ok_=False
                zone_tot_=None
                if kind_ in rep_kernels and any((kind_ in d_.get('kern_meas', {}) for d_ in rep_done)):
                    # (1) the simulated counterpart (same group of
                    # catalog components, moved together) of each source with measured patterns
                    # receives the patterns of that source, moved with it, without flux scaling;
                    # (2) the other injected sources above the threshold receive the patterns of the
                    # source nearest in flux, scaled by the flux ratio (peak x beam area)
                    wm_s={}
                    wm_own={}   # counterparts only
                    own_=np.zeros(N_final, dtype=bool)
                    n_own_=0
                    if rep_grp_of_done is not None and src_group is not None and len(src_group)==N_final:
                        for j_, d_ in enumerate(rep_done):
                            if kind_ not in d_.get(key_s, {}) or rep_grp_of_done[j_]<=0:
                                continue
                            mg_=(src_group==rep_grp_of_done[j_])
                            own_|=mg_
                            ok_=np.where(mg_ & Valid_injected)[0]
                            if len(ok_)==0:
                                continue
                            jj_=ok_[0]
                            yn_=int(round(d_['y']+y_positions[jj_]-src_y_orig[jj_]))
                            xn_=int(round(d_['x']+x_positions[jj_]-src_x_orig[jj_]))
                            if 0<=yn_<ny and 0<=xn_<nx:
                                wm_s.setdefault(j_, np.zeros((ny, nx)))[yn_, xn_]+=d_['flux_norm']
                                wm_own.setdefault(j_, np.zeros((ny, nx)))[yn_, xn_]+=d_['flux_norm']
                                rep_cp_pos[j_]=(xn_, yn_)
                                n_own_+=1
                    n_oth_=0
                    for i_ in np.where(Valid_injected & ~own_ & (comp_pk>=rep_thr_kind[kind_]))[0]:
                        j_=rep_nearest_source(rep_done, kind_, comp_pk[i_]*beam_area_s)
                        if j_ is None:
                            continue
                        wm_s.setdefault(j_, np.zeros((ny, nx)))[comp_py[i_], comp_px[i_]]+=comp_pk[i_]*beam_area_s
                        rep_oth_pos.setdefault(kind_, {}).setdefault(j_, []).append((int(comp_px[i_]), int(comp_py[i_])))
                        n_oth_+=1
                    if not wm_s:
                        continue
                    part_=np.zeros((ny, nx))
                    for j_, dm_ in wm_s.items():
                        part_+=scipy.signal.fftconvolve(dm_, rep_done[j_][key_s][kind_], mode='same')
                    part_=np.where(rep_out_mask, part_, 0.)
                    for j_, dm_ in wm_own.items():
                        rep_own_c.setdefault(kind_, {})[j_]=np.where(rep_out_mask, scipy.signal.fftconvolve(dm_, rep_done[j_][key_s][kind_], mode='same'), 0.)
                    # the other simulated sources with the patterns of source j_: they receive
                    # the gains per band measured on the counterpart of j_ (see rep_iso_calibrate())
                    for j_, dm_ in wm_s.items():
                        do_=dm_-wm_own.get(j_, 0.)
                        if np.any(do_):
                            rep_oth_c.setdefault(kind_, {})[j_]=np.where(rep_out_mask, scipy.signal.fftconvolve(do_, rep_done[j_][key_s][kind_], mode='same'), 0.)
                    print(' [REP] %s patterns: %d simulated counterparts with the patterns of their own original source, %d other simulated sources with the patterns of the source nearest in flux'
                          % ('radial' if kind_=='RAD' else 'elliptical', n_own_, n_oth_))
                    sum_ok_=True
                elif kind_ in rep_kernels:
                    # only the simulated sources above the threshold of this kind of pattern
                    map_k_=np.where(sim_srcs_rep_peak>=rep_thr_kind[kind_], sim_srcs_rep_map, 0.)
                    if not np.any(map_k_):
                        continue
                    part_=np.where(rep_out_mask, scipy.signal.fftconvolve(map_k_, rep_kernels[kind_], mode='same'), 0.)
                    if kind_ in rep_kernel_zone:
                        yk_, xk_ = np.nonzero(map_k_)
                        zone_tot_=rep_zone_weight((ny, nx), list(zip(xk_.tolist(), yk_.tolist())), rep_kernel_zone[kind_][0], rep_kernel_zone[kind_][1], FWHM_PIX_max, r_max=rep_rmax)
                else:
                    continue
                # power spectrum of the simulated patterns matched to that of the patterns of the
                # original image (smooth 2D filter: the geometry of the patterns around each source
                # and their scaling with the flux are kept; the polar resampling of the kernel and
                # its extension change the spectrum: x2 at > 4 beams, x0.1 at 1-4 beams)
                if np.std(part_[rep_out_mask]) > 0 and np.std(orig_[rep_out_mask]) > 0:
                    rms_=np.std(part_[rep_out_mask])
                    win_=_apodization_window(rep_out_mask, PS_taper_pix)
                    def _p2(a_):
                        return gaussian_filter(np.abs(np.fft.fft2(np.where(rep_out_mask, a_-np.mean(a_[rep_out_mask]), 0.)*win_))**2, PS_MATCH_SMOOTH, mode='wrap')
                    P_o_, P_s_ = _p2(orig_), _p2(part_)
                    tiny_=1e-30*max(np.max(P_o_), 1e-300)
                    # The overall amplitude ratio (total power of the original patterns / of
                    # the simulated ones) removed from the filter BEFORE its limits (x1/30-30, <= 1 below the beam):
                    # the filter only reshapes the spectrum (the rms is restored below). Before, a counterpart near a
                    # border (part of its patterns outside the image: less total power, ratio > 1) made the limit
                    # below the beam act earlier, i.e. attenuated the power at < 1 beam relative to the other scales
                    g_psm_=np.sqrt(np.sum(P_o_)/max(np.sum(P_s_), 1e-300))
                    T_=np.clip(np.sqrt((P_o_+tiny_)/(P_s_+tiny_))/g_psm_, 1./30., 30.)
                    T_[0,0]=1.
                    # below the beam (tiny and noisy power) the filter can only attenuate
                    K_=np.hypot(np.fft.fftfreq(T_.shape[0])[:, None], np.fft.fftfreq(T_.shape[1])[None, :])
                    T_=np.where(K_>1./FWHM_PIX_max, np.minimum(T_, 1.), T_)
                    # Linear convolution (no re-entry from the opposite border)
                    _filt_=lambda a_: np.where(rep_out_mask, fft_filter_linear(np.where(rep_out_mask, a_, 0.), T_), 0.)
                    if sum_ok_ or zone_tot_ is not None:
                        # The filtered patterns back into the zone of the patterns of their
                        # source (counterparts and other sources separately), THEN the rms restored (the power that
                        # the filter spread outside the zone is not patterns); total = sum of the contributions
                        # (all of them available) or filtered total x zone of all of them
                        for j_ in list(rep_own_c.get(kind_, {}).keys()):
                            z_=_zone_j_(j_, [rep_cp_pos[j_]] if j_ in rep_cp_pos else [])
                            rep_own_c[kind_][j_]=_filt_(rep_own_c[kind_][j_])*(z_ if z_ is not None else 1.)
                        for j_ in list(rep_oth_c.get(kind_, {}).keys()):
                            z_=_zone_j_(j_, rep_oth_pos.get(kind_, {}).get(j_, []))
                            rep_oth_c[kind_][j_]=_filt_(rep_oth_c[kind_][j_])*(z_ if z_ is not None else 1.)
                        if sum_ok_:
                            part_=np.zeros((ny, nx))
                            for v_ in list(rep_own_c.get(kind_, {}).values())+list(rep_oth_c.get(kind_, {}).values()):
                                part_+=v_
                        else:
                            part_=_filt_(part_)*zone_tot_
                        sc_=rms_/np.std(part_[rep_out_mask]) if np.std(part_[rep_out_mask])>0 else 1.
                        part_=part_*sc_
                        for j_ in list(rep_own_c.get(kind_, {}).keys()):
                            rep_own_c[kind_][j_]=rep_own_c[kind_][j_]*sc_
                        for j_ in list(rep_oth_c.get(kind_, {}).keys()):
                            rep_oth_c[kind_][j_]=rep_oth_c[kind_][j_]*sc_
                        print(' [REP] %s patterns: power-spectrum match, then back into the zone of the patterns: rms restored x%.3f'
                              % ('radial' if kind_=='RAD' else 'elliptical', sc_))
                    else:
                        part_=_filt_(part_)
                        sc_=rms_/np.std(part_[rep_out_mask]) if np.std(part_[rep_out_mask])>0 else 1.
                        part_=part_*sc_
                        for j_ in list(rep_own_c.get(kind_, {}).keys()):
                            rep_own_c[kind_][j_]=_filt_(rep_own_c[kind_][j_])*sc_
                        for j_ in list(rep_oth_c.get(kind_, {}).keys()):
                            rep_oth_c[kind_][j_]=_filt_(rep_oth_c[kind_][j_])*sc_
                rep_sim_parts[kind_]=part_
            rep_final=np.zeros_like(sim_srcs_rep_map)
            for v_ in rep_sim_parts.values():
                rep_final+=v_
            rep_orig_total=np.where(rep_out_mask, rep_rad_orig+rep_ell_orig, 0.)
            rep_corr_delta=np.zeros_like(rep_final)
            # Per-image calibration on the patterns re-isolated from the
            # simulated image (power per scale band and rms per annulus equal to those of the patterns isolated
            # in the original image; see rep_iso_calibrate())
            if rep_own_c and rep_cp_pos:
                if BCK1_TYPE=='SIMULATE' and 'sim_bck_Ls' in locals():
                    L_c=np.where(PS_valid, sim_bck_Ls, 0.)
                elif BCK1_TYPE=='ORIGINAL':
                    L_c=np.where(PS_valid, data_bck1, 0.)
                else:
                    L_c=0.
                add_c=(rep_final+rep_corr_delta) if w_sim_bg is None else (rep_final+rep_corr_delta)*w_sim_bg
                X_c=np.where(PS_valid, sim_data+add_c-L_c-(att_sim if ((src_att_bg is not None and 'att_sim' in locals())) else 0.), 0.)   # without the bowls, as rep_img_
                # pixels of the strip averages chosen as in the original image (rep_valid_early): the compact
                # simulated sources brighter than REP_MASK_SNR x the local rms are masked (not the counterparts:
                # their segments stay, as those of the cause sources), plus the core of each counterpart (disc
                # of the r_core of its original source). (Offline test with ALL the sources masked instead:
                # the re-isolated patterns of the original differed from the pipeline ones up to x3)
                from scipy.ndimage import maximum as ndi_maximum_c, maximum_position as ndi_maxpos_c
                n0_c=(sim_data_sim0-L_c)[PS_valid]
                sg_c=1.4826*np.median(np.abs(n0_c-np.median(n0_c)))
                smap_c=np.where(PS_valid, sim_srcs_map, 0.)
                fp_c=smap_c>2.5*sg_c
                lab_c, n_c = ndi_label(fp_c)
                bright_c=np.zeros(fp_c.shape, dtype=bool)
                if n_c>0:
                    idx_c=np.arange(1, n_c+1)
                    pk_c=np.atleast_1d(ndi_maximum_c(smap_c, lab_c, idx_c))
                    pp_c=ndi_maxpos_c(smap_c, lab_c, idx_c)
                    v_c=(rep_out_mask & ~fp_c).astype(float)
                    loc_c=np.sqrt(_smooth_large(np.where(v_c>0, X_c, 0.)**2, 3.*rep_half_len)/np.maximum(_smooth_large(v_c, 3.*rep_half_len), 1e-6))
                    loc_c=np.maximum(loc_c, sg_c)
                    cause_c=set(int(lab_c[y_, x_]) for (x_, y_) in rep_cp_pos.values())
                    keep_c=[i_+1 for i_ in range(n_c) if pk_c[i_]>REP_MASK_SNR*loc_c[int(pp_c[i_][0]), int(pp_c[i_][1])] and (i_+1) not in cause_c]
                    bright_c=np.isin(lab_c, keep_c)
                yy_c, xx_c = np.indices(X_c.shape)
                core_c=np.zeros(X_c.shape, dtype=bool)
                for j_, (x_, y_) in rep_cp_pos.items():
                    core_c|=np.hypot(xx_c-x_, yy_c-y_)<rep_done[j_]['r_core']
                valid_c=PS_valid & rep_out_mask & ~bright_c & ~core_c
                del yy_c, xx_c, lab_c
                for k_ in ('RAD', 'ELL'):
                    rep_sim_parts.setdefault(k_, np.zeros_like(sim_srcs_rep_map))
                cal_lines, rep_iso_info = rep_iso_calibrate(X_c, valid_c, rep_out_mask, rep_done, rep_own_c, rep_cp_pos, rep_sim_parts, FWHM_PIX_x, FWHM_PIX_y, P_ANGLE, PSF_img,
                                                            rep_rmax, rep_half_len, oth=rep_oth_c, w_bg=w_sim_bg, n_iter=REP_ISO_ITER, c_lim=REP_ISO_CLIM,
                                                            iso_navg=REP_ISO_NAVG,
                                                            seed=(rep_seed if ('rep_seed' in locals()) else None),
                                                            oth_pos=rep_oth_pos, min_common=float(REP_ISO_MIN_COMMON),
                                                            orig_res=data_bck1_sub,     # (= original - detected/predicted patterns)
                                                            valid_o=(rep_valid_early if 'rep_valid_early' in locals() else None),
                                                            leak_n=int(REP_ISO_LEAK_N), leak_min=tuple(REP_ISO_LEAK_MIN),
                                                            leak_sim=('DIFF' if (not tmpl_grp or rep_grp_of_done is None)
                                                                      else [j_ for j_, g_ in enumerate(rep_grp_of_done) if int(g_) in tmpl_grp]))
                for k_ in ('RAD', 'ELL'):
                    if not np.any(rep_sim_parts[k_]):
                        rep_sim_parts.pop(k_)
                for l_ in cal_lines:
                    print(' [REP] calibration on the isolated patterns: '+l_)
                rep_final=np.zeros_like(sim_srcs_rep_map)
                for v_ in rep_sim_parts.values():
                    rep_final+=v_
                if any(rep_iso_info[k_]['notes'] for k_ in ('RAD', 'ELL')):
                    PS_rep.add_note('Radial/elliptical patterns: injected = detected x factors per scale band and radial profile, measured on this image '
                                    '(calibration on the isolated patterns, %d iterations), see the pages of the patterns' % REP_ISO_ITER
                                    + ('; NOT CALIBRATABLE cases present' if any('NOT CALIBRATABLE' in s_ for k_ in ('RAD', 'ELL') for s_ in rep_iso_info[k_]['status']) else '') + '.')
            print(' [REP] patterns of the simulated sources (radial: %d sources with peak above %.3g, elliptical: %d above %.3g): radial rms %.3g (original %.3g), elliptical rms %.3g (original %.3g)'
                  % (int(np.sum(sim_srcs_rep_peak>=rep_thr_kind['RAD'])), rep_thr_kind['RAD'], int(np.sum(sim_srcs_rep_peak>=rep_thr_kind['ELL'])), rep_thr_kind['ELL'],
                     np.std(rep_sim_parts['RAD'][rep_out_mask]) if 'RAD' in rep_sim_parts else 0., np.std(rep_rad_orig[rep_out_mask]),
                     np.std(rep_sim_parts['ELL'][rep_out_mask]) if 'ELL' in rep_sim_parts else 0., np.std(rep_ell_orig[rep_out_mask])))
            for kind_, lab_, orig_ in (('RAD','Radial patterns (REP)',rep_rad_orig),('ELL','Elliptical patterns (REP)',rep_ell_orig)):
                if kind_ in rep_sim_parts and np.std(orig_[rep_out_mask])>0:
                    # Two more curves (detected patterns x the factors, to be
                    # compared with the injected ones; patterns re-isolated from the simulation with the same
                    # procedure, to be compared with the detected ones) and the factors in a note
                    ex_=None
                    nt_=None
                    if rep_iso_info is not None and rep_iso_info[kind_]['notes']:
                        ex_=[dict(label='detected x factors', map=np.where(rep_out_mask, orig_+rep_iso_info[kind_]['det_delta'], 0.), color='tab:green', ls='--',
                                  tag='detXfac', ratio=('sim', 'self'), ratio_label='injected / (detected x factors)'),
                             dict(label='re-isolated from the simulation', map=np.where(rep_out_mask, rep_iso_info[kind_]['redet'], 0.), color='tab:purple', ls=':',
                                  tag='reisolated', ratio=('self', 'orig'), ratio_label='re-isolated in the simulation / detected')]
                        nt_=['The isolation recovers only part of the patterns, a different fraction at each scale and distance from the source: the injected patterns '
                             '(red) are the detected ones (blue) multiplied by gains per scale band and by a radial profile, measured on this image (%d iterations) '
                             'so that the patterns re-isolated from the simulation with the same procedure (purple) have the power spectrum and the flux '
                             'distribution of those detected in the original; the detected patterns x the same factors (green) correspond to the injected ones.' % REP_ISO_ITER]
                        #
                        nt_=[nt_[0].replace('so that the patterns re-isolated from the simulation with the same procedure (purple) have the power spectrum and the flux '
                                            'distribution of those detected in the original',
                                            'so that the part of the patterns re-isolated from the simulation with the same procedure equals the detected patterns '
                                            'minus the noise and other structures that the isolation lets through (leakage, measured separately in the two images); '
                                            'the re-isolated patterns (purple) differ from the detected ones (blue) by the difference of the leakage, given below per band '
                                            '(not due to the patterns)')]
                        nt_+=rep_iso_info[kind_]['notes']
                    # part of the power of the patterns of each source inside the image, around the original
                    # source and around its simulated counterpart: with a counterpart near a border part of its patterns
                    # falls outside the image, so the whole-image power of the simulated patterns (red, purple) is lower than
                    # the detected one (blue) by that amount; the amplitude is not changed to compensate, and the
                    # calibration compares the two only on the pixels available around both positions
                    vis_=rep_visible_fraction(rep_done, rep_cp_pos, kind_, key_s, rep_out_mask)
                    for (j_, fo_, fs_) in vis_:
                        print(' [REP] %s patterns of the source at (x=%d, y=%d): power inside the image %.0f%% around the original source, %.0f%% around its counterpart at (x=%d, y=%d)'
                              % ('radial' if kind_=='RAD' else 'elliptical', rep_done[j_]['x'], rep_done[j_]['y'], 100.*fo_, 100.*fs_, rep_cp_pos[j_][0], rep_cp_pos[j_][1]))
                    cut_=[(j_, fo_, fs_) for (j_, fo_, fs_) in vis_ if fs_ < 0.95*fo_]
                    if cut_:
                        nt_=(nt_ or [])+['Counterpart(s) near a border: '+'; '.join('source at (x=%d, y=%d): %.0f%% of the power of its patterns inside the image around the counterpart, %.0f%% around the original source'
                                                                                     % (rep_done[j_]['x'], rep_done[j_]['y'], 100.*fs_, 100.*fo_) for (j_, fo_, fs_) in cut_)
                                         + '. The part outside the image is lost (the amplitude of the visible part is not increased to compensate), so the whole-image power of the '
                                         'simulated patterns (red, purple) is expected lower than the detected one (blue) by about that ratio, mostly at the scales of the patterns of '
                                         'that source; the calibration compares the two only on the pixels available around both positions.']
                    PS_rep.add(lab_, np.where(rep_out_mask, orig_, Mask_P_val), np.where(rep_out_mask, rep_sim_parts[kind_], Mask_P_val),
                               priority=23 if kind_=='ELL' else 24, valid=rep_out_mask, sig_stat='std', extras=ex_, note=nt_,
                               description=lab_+' isolated around the bright sources of the original image vs patterns of the simulated sources (pattern kernel per unit flux, '
                                           + ('simulated' if REP_TYPE=='SIMULATE' else 'measured and extended with a model') + ', REP_TYPE=' + REP_TYPE
                                           + ').')
            if DEBUG==True and IMG_SIM2!=True:   # (with IMG_SIM2 written below, same name)
                fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_REP_'+original_image_name, rep_final, header, overwrite=True)
            if w_sim_bg is not None:
                sim_data[PS_valid] = sim_data[PS_valid] + ((rep_final + rep_corr_delta)*w_sim_bg)[PS_valid]
            else:
                sim_data[PS_valid] = sim_data[PS_valid] + rep_final[PS_valid] + rep_corr_delta[PS_valid]
        elif RAD_PATT_ISOLATE == True or ELL_PATT_ISOLATE == True:
            PS_rep.add_note('Radial/elliptical patterns (REP): no significant patterns found around the bright sources of the original image (nothing added to the simulation).')

        # radial/elliptical patterns added to the final image

        # SRC_ATTACH_BG_CHECK (user's request): final control of the bowls. How much of them there is in the image
        # (amplitude a = sum(bowls x image) / sum(bowls^2) over the pixels without sources; 1 = as much as the bowl map) is
        # measured on the original image, with the map of the measured bowls, and on the simulated one, with the map of the
        # injected bowls, in the same way: sources extracted with the same procedure (isolate_sources_like_original()),
        # pixels farther than 0.5 beams from them, whole images (backgrounds and radial/elliptical patterns around the
        # sources included: they deepen or fill the bowls). The injected bowls are ALWAYS multiplied by the factor that makes
        # the two amplitudes equal (attenuated or increased; a changes exactly as the factor), then everything is measured
        # again, SRC_ATTACH_BG_CHECK times. The other components take the difference: the part (1 - factor) of the bowls of
        # the original image belongs to its backgrounds, so the power spectrum of the simulated ones (final image - sources -
        # bowls - radial/elliptical patterns) is multiplied by the ratio between those of the source-free original image
        # with and without it
        if (src_att_bg is not None and src_att_bg['items'] and ('bowls_on_sim_' in locals()) and np.any(att_sim - unif_sim_ != 0)):
            t_ck_=time.time()
            be_=(FWHM_PIX_x, FWHM_PIX_y, P_ANGLE)
            pat_o_=np.where(valid_ab_, rep_rad_orig+rep_ell_orig, 0.) if 'rep_rad_orig' in locals() else np.zeros(np.shape(sim_data))
            pat_s_=np.where(valid_ab_, rep_final, 0.) if rep_final is not None else np.zeros(np.shape(sim_data))
            def bowl_amplitude_(img_, pat_, bowls_):
                # amplitude of the bowls (map bowls_) in the image img_; pat_: its radial/elliptical patterns, subtracted for
                # the extraction of the sources only (as in the extraction from the original image)
                srcs_=isolate_sources_like_original(np.where(valid_ab_, img_-pat_, 0.), valid_ab_, 'bowl_chk_')
                px_=valid_ab_ & (beam_metric_distance((srcs_!=0) & valid_ab_, be_, 0.5)>0.5)
                den_=np.sum(bowls_[px_]**2)
                return float(np.sum(bowls_[px_]*(img_[px_]-np.median(img_[px_])))/den_) if den_>0 else np.nan
            att_1_=att_sim-unif_sim_                                   # injected bowls, factor 1
            D_0_=att_meas_-unif_meas_                                   # bowls of the original image
            a_o_=bowl_amplitude_(np.where(valid_ab_, NPdata, 0.), pat_o_, D_0_)
            # source-free backgrounds: simulated (bg_s_), original (bg_o_)
            sim_1_=np.where(valid_ab_, sim_data, 0.)                  # simulated image before the control
            bg_s_=np.where(valid_ab_, sim_1_-att_1_-unif_sim_-pat_s_-sim_srcs_map, 0.)
            bg_o_=np.where(valid_ab_, data_bck1+np.where(data_srcs_only==0, data_bck1_sub, 0.), 0.)
            kr_=np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :])
            kb_=np.arange(0.5, max(ny, nx)//2+1)/max(ny, nx); ki_=np.digitize(kr_, kb_)
            def ps_ck_(im_):
                im_=np.where(valid_ab_, im_-np.mean(im_[valid_ab_]), 0.)
                return np.bincount(ki_.ravel(), (np.abs(np.fft.rfft2(im_))**2).ravel(), minlength=len(kb_)+1)
            P0_=ps_ck_(bg_o_); mb_=float(np.mean(bg_s_[valid_ab_])); fb_=np.fft.rfft2(np.where(valid_ab_, bg_s_-mb_, 0.))
            f_=1.; add_bg_=np.zeros(np.shape(sim_data)); lf_=[]
            for ck_ in range(int(SRC_ATTACH_BG_CHECK)+1):
                a_s_=bowl_amplitude_(np.where(valid_ab_, sim_data, 0.), pat_s_, att_1_)
                lf_.append('factor %.3f -> %.3f' % (f_, a_s_))
                if ck_==int(SRC_ATTACH_BG_CHECK) or not (np.isfinite(a_s_) and np.isfinite(a_o_)):
                    break
                f_=max(f_+(a_o_-a_s_), 0.)                            # (a negative factor would be a positive structure)
                P1_=ps_ck_(bg_o_+(1.-f_)*D_0_)
                g_=np.sqrt(np.where(P0_>0, P1_/np.where(P0_>0, P0_, 1.), 1.))
                add_bg_=np.where(valid_ab_, np.fft.irfft2(fb_*g_[ki_], s=(ny, nx))+mb_-bg_s_, 0.)
                add_bg_=np.where(valid_ab_, add_bg_-np.mean(add_bg_[valid_ab_]), 0.)
                sim_data[valid_ab_]=(sim_1_+(f_-1.)*att_1_+add_bg_)[valid_ab_]
            att_sim=f_*att_1_+unif_sim_
            fits.writeto(WORKDIR+'/'+ALL_IMG_PREFIX+'sim_Bowls_'+original_image_name, np.where(valid_ab_, f_*att_1_, Mask_P_val).astype(np.float32), header, overwrite=True)
            print(' [bowls check] amplitude of the bowls (1 = bowl map): original image %.3f; simulated image, with the injected bowls x factor: %s; backgrounds changed by rms %.3g '
                  '(their rms %.3g); time %.1f s' % (a_o_, '; '.join(lf_), np.std(add_bg_[valid_ab_]), np.std(bg_s_[valid_ab_]), time.time()-t_ck_))
        if rep_bowls_ is not None:
            rep_bowls_()

        sim_data[Masked_P_data == Mask_P_val] = Mask_P_val
        hdu_sim.data = sim_data

        if IMG_SIM2==True:
            # ------------------------------------------------------------
            # Write simulated image noise + real sky + simulated sources 
            # ------------------------------------------------------------
            hdu_sim.writeto(output_sim2_image_path, overwrite=True)
            # simulated sources only (models injected in sim_2) and, if any, the
            # radial/elliptical patterns of the simulated sources (names without '_2_', user request)
            fits.writeto(WORKDIR + '/' + ALL_IMG_PREFIX + 'sim_srcs_only_' + original_image_name, np.where(Masked_P_data!=Mask_P_val, sim_srcs_map, 0.), header_sim, overwrite=True)
            rep_out_all=(rep_final if rep_final is not None else 0.)+(rep_rsky_total if rep_rsky_total is not None else 0.)
            if np.any(rep_out_all):   # patterns of the simulated sources (+ real sky)
                fits.writeto(WORKDIR + '/' + ALL_IMG_PREFIX + 'sim_REP_' + original_image_name, np.where(Masked_P_data!=Mask_P_val, rep_out_all, 0.), header_sim, overwrite=True)
        # IMG_SIM_RAD / IMG_SIM_ELL: simulated radial and elliptical patterns saved
        # separately (patterns of the simulated sources + those of the bright structures of the real
        # sky); their sum is sim_REP_<image>
        for kind_, flag_, name_ in (('RAD', IMG_SIM_RAD, 'sim_Radial_Patterns_'), ('ELL', IMG_SIM_ELL, 'sim_Elliptical_Patterns_')):
            if flag_!=True:
                continue
            part_k = np.zeros(np.shape(sim_data))
            if 'rep_sim_parts' in locals() and kind_ in rep_sim_parts:
                part_k = part_k + rep_sim_parts[kind_]
            if kind_ in rep_rsky_parts:
                part_k = part_k + rep_rsky_parts[kind_]
            if np.any(part_k):
                fits.writeto(WORKDIR + '/' + ALL_IMG_PREFIX + name_ + original_image_name, np.where(Masked_P_data!=Mask_P_val, part_k, 0.), header_sim, overwrite=True)
            else:
                print(' [REP] %s: no simulated %s patterns (none detected in the original image), file not written' % (name_ + original_image_name, 'radial' if kind_=='RAD' else 'elliptical'))

        # ------------------------------------------------------------
        # Write Catalog of simulated sources (always do that if ADD_SIM_SOURCES is True
        # ------------------------------------------------------------
        if wcs_sim.naxis > 2:
            wcs_for_catalog = wcs_sim.celestial
        else:
            wcs_for_catalog = wcs_sim

        # RA/Dec only if the header has a celestial WCS and a pixel scale is available
        # (PIX_SCALE_OK); otherwise NaN (positions in pixels only)
        if PIX_SCALE_OK and wcs_for_catalog.has_celestial:
            ras, decs = wcs_for_catalog.wcs_pix2world(x_positions[Valid_injected], y_positions[Valid_injected], 0)
        else:
            ras = decs = np.full(int(np.sum(Valid_injected)), np.nan)
            print(' No celestial WCS / pixel scale: RA and Dec of the simulated sources set to NaN (positions in pixels: Xpix, Ypix)')
        catalog = np.column_stack([ras, decs, x_positions[Valid_injected], y_positions[Valid_injected],
                                   fluxes[Valid_injected], fluxes[Valid_injected]/std_x,
                                   size_factors[Valid_injected], axis_ratios[Valid_injected], PA_vect[Valid_injected]])
        np.savetxt(output_catalog_path, catalog,
                   header="RA  Dec  Xpix  Ypix  Flux  Significance  SizeFactor(NxPSF)  AxisRatio  PA", fmt="%.8f")

        print(f" Added {np.sum(Valid_injected)} simulated sources. Catalog saved to {output_catalog_path}")


    ###################################################
    # ADD simulated PSF-shaped sources -END
    ###################################################


    ###################################################
    # Isolation of the sources with the same procedure used for the original image
    ###################################################
    ###################################################
    # FLUX DISTRIBUTION + POWER SPECTRUM REPORT (PDF)
    ###################################################
    if PS_rep.enabled:
        print("\n Computing flux-distribution and power-spectrum report... \n")
        added_real_sky=(IMG_SIM==True and REAL_SKY_IMAGE!=None)
        added_sources=(ADD_SIM_SOURCES==True)
        final_label='sim_0'
        if added_real_sky: final_label='sim_1 (noise + real sky)'
        if added_sources: final_label='sim_2 (noise + simulated sources)'
        if added_real_sky and added_sources: final_label='sim_2 (noise + real sky + simulated sources)'

        # Pixels compared: valid in BOTH images. In the original, the pixels outside
        # [MIN_VAL, MAX_VAL] were masked: the pixels of the final simulation outside the same
        # range are masked as well, and the union of the two masks is used for both images.
        # The same rule used for the original image is applied: the
        # source-like regions above MAX_VAL (beam-like profile, far from problematic pixels)
        # are kept, the other pixels above MAX_VAL are masked.
        valid_cmp = (Masked_P_data!=Mask_P_val) & (sim_data!=Mask_P_val)
        if MIN_VAL is not None:
            valid_cmp &= (sim_data >= MIN_VAL)
        if MAX_VAL is not None:
            sim_hi = valid_cmp & (sim_data > MAX_VAL)
            sim_keep, _, _ = source_like_regions(sim_data, sim_hi, ~valid_cmp | (BW_map==0), min(FWHM_PIX_x, FWHM_PIX_y), FWHM_PIX_max)
            sim_hi &= ~sim_keep
            valid_cmp &= ~sim_hi
        n_sim_out = int(np.sum((Masked_P_data!=Mask_P_val) & ~valid_cmp))
        if n_sim_out > 0:
            PS_rep.add_note('%d pixels of the final simulation outside [MIN_VAL, MAX_VAL] are masked in both images (as in the original image) in the comparisons of the final images.' % n_sim_out)

        # Original image vs final simulated image
        PS_rep.add('Original image vs final simulation', Masked_P_data, sim_data, priority=1, valid=valid_cmp,
                   description='Original input image (problematic pixels masked) vs final simulated image: '+final_label+'. Pixels masked in either image are excluded from both.')

        # Sources only: the sources are isolated from the final simulation with the SAME procedure
        # used for the original image (see isolate_sources_like_original()), so that the two
        # source maps are directly comparable (same thresholds, same segmentation, noise included).
        if (added_sources or added_real_sky) and ('data_srcs_only' in locals()):
            try:
                # the sources of the original image are
                # extracted after the subtraction of the patterns (second pass): the same is done
                # on the simulation (simulated patterns subtracted before the isolation)
                sim_for_srcs = sim_data
                if rep_final is not None:
                    sim_for_srcs = np.where(PS_valid, sim_data - rep_final, sim_data)
                sim_srcs_isolated = isolate_sources_like_original(sim_for_srcs, valid_cmp, 'cmp_sim_')
                PS_rep.add('Sources only', data_srcs_only_iso if data_srcs_only_iso is not None else data_srcs_only, sim_srcs_isolated, priority=3, valid=valid_cmp, hist_nonzero=True,
                           description='Sources isolated from the original image (srcs_only) vs sources isolated, with the same procedure, from the final simulation. Flux distributions: source pixels only.')
            except Exception as err:
                print(' [PS report] WARNING: isolation of the sources in the simulation failed ('+repr(err)+')')

        # Components copied (not simulated) from the original image
        copied=['high-frequency (HF) patterns (HFN_TYPE=Original)'] if HFN_TYPE=='ORIGINAL' else []
        if SRCS_TYPE=='ORIGINAL' and ADD_SIM_SOURCES:
            copied.append('sources (SRCS_TYPE=Original; the "Sources only" row compares the original sources with their copies, extracted from the simulation'
                          + (')' if SRCS_POSITION=='ORIGINAL' else ', moved to the positions chosen with SRCS_POSITION=%s)' % SRCS_POSITION))
        if BCK1_TYPE=='ORIGINAL': copied.append('large-scale background (BCK1_TYPE=Original)')
        if BCK2_TYPE=='ORIGINAL': copied.append('small-scale background (BCK2_TYPE=Original)')
        if RAD_PATT_ISOLATE == True and (not REP_TYPE == 'SIMULATE'): copied.append('radial patterns')
        if ELL_PATT_ISOLATE == True and (not REP_TYPE == 'SIMULATE'): copied.append('elliptical patterns')
        if copied:
            PS_rep.add_note('Components copied unchanged from the original image (not simulated, hence not shown separately): '+', '.join(copied)+'.')
        else:
            PS_rep.add_note('All the components are simulated (none is copied from the original image).')
        PS_rep.add_note('Rows are ordered from the final images to the single components, as on the following pages.')
        PS_rep.add_note('P_sim/P_orig in the k ranges and rms[dex]: only the k bins where the original power is >= 1e-6 of its maximum are used (below that the ratios are dominated by numerical noise); "-": no power in that range.')

        title_info=['Input image : '+str(original_image_name),
                    'Program     : '+Name+' '+Version+'   run: '+datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                    'Image size  : %d x %d pix   valid pixels: %d' % (np.shape(Masked_P_data)[1], np.shape(Masked_P_data)[0], int(np.sum(Masked_P_data!=Mask_P_val))),
                    (('Pixel scale : %.4g arcsec/pix   Beam FWHM: %.4g x %.4g arcsec (%.3g x %.3g pix), PA %.1f deg' % (pix_scale, FWHM_x, FWHM_y, FWHM_PIX_x, FWHM_PIX_y, P_ANGLE)) if PIX_SCALE_OK
                     else ('Pixel scale : not available   Beam FWHM: %.3g x %.3g pix, PA %.1f deg' % (FWHM_PIX_x, FWHM_PIX_y, P_ANGLE)))
                    + (('   [beam measured from the image: %s]' % beam_img['method']) if beam_img is not None else ''),
                    'Options     : BCK1_TYPE=%s  BCK2_TYPE=%s  HFN_TYPE=%s  REP_TYPE=%s  RAD_PATT_ISOLATE=%s  ELL_PATT_ISOLATE=%s' % (str(BCK1_TYPE), str(BCK2_TYPE), str(HFN_TYPE), str(REP_TYPE), str(RAD_PATT_ISOLATE), str(ELL_PATT_ISOLATE)),
                    '              ADD_SIM_SOURCES=%s  SRCS_TYPE=%s  SRCS_POSITION=%s  SIM_SRCS_BORDER_CUT=%s  SIM_SRCS_PSF=%s' % (str(ADD_SIM_SOURCES), str(SRCS_TYPE), str(SRCS_POSITION), str(SIM_SRCS_BORDER_CUT), str(SIM_SRCS_PSF))]

        PS_report_root=WORKDIR+'/'+ALL_IMG_PREFIX+'PS_report_'+os.path.splitext(original_image_name)[0]
        PS_rep.write(PS_report_root+'.pdf', txt_filename=PS_report_root+'.txt', title_info=title_info)


    ###################################################
    # REMOVE IMAGES NOT REQUIRED BY THE USER
    ###################################################
    print("\n Cleaning out temporary and unneeded files... \n")

    for i in range(15):
        if i==0:
            img_rm=img_flc
            PAR_TEST=IMG_FLC
        if i==1:
            img_rm=img_NP
            PAR_TEST=IMG_NP
        if i==2:
            img_rm=img_bck1
            PAR_TEST=IMG_BCK1
        if i==3:
            img_rm=img_bck2
            PAR_TEST=IMG_BCK2
        if i==4:
            img_rm=img_HFN
            PAR_TEST=IMG_HFN
        if i==5:
            img_rm=img_flat_noise
            PAR_TEST=IMG_FLAT_NOISE
        if i==6:
            img_rm=img_PSF
            PAR_TEST=IMG_PSF
        if i==7:
            img_rm=img_rms1
            PAR_TEST=IMG_RMS
        if i==8:
            img_rm=img_srcs_only1
            PAR_TEST=IMG_SRCS1
        if i==9:
            img_rm=img_srcs_only2
            PAR_TEST=IMG_SRCS2
        if i==10:
            img_rm=img_srcs_only3
            PAR_TEST=IMG_SRCS3     
        if i==11:
            img_rm=img_srcs_only
            PAR_TEST=IMG_SRCS_ALL
        if i==12:
            img_rm=img_srcs_only_deep
            PAR_TEST=IMG_SRCS_4SIM
        if i==13:
            img_rm=img_ell_pat_name
            PAR_TEST=IMG_ELL
        if i==14:
            img_rm=img_rad_pat_name
            PAR_TEST=IMG_RAD

# The next two images are computed only if requied by the user in the config file. NOT TO BE REMOVED HERE!

        # Check file existence and then eliminate it
        if os.path.isfile(WORKDIR+'/'+ALL_IMG_PREFIX+img_rm)==True:
            if PAR_TEST==False:
                os.remove(WORKDIR+'/'+ALL_IMG_PREFIX+img_rm)

    ####################################################
    # REMOVE ALL THE OTHER IMAGES CREATED DURING THE RUN
    ####################################################
    # IMAGES ARE KEPT ONLY FOR DEBUGGING PURPOSES,
    # if specifically required by the user (--DEBUG True)
    # IMPORTANT : if --DEBUG is set to False, some images are not even created. 
    #             In this case they are not removed here!

    if DEBUG==False:
        for CatN in range(1):
            # Use complete path/name for catalog names
            if CatN==0: cat_rm=out_cat_deep_srcs_name
            # Check file existence and then eliminate it
            if os.path.isfile(cat_rm)==True:
                os.remove(cat_rm)

    # (srcs_only2 and Flat_noise are not in this list: they are kept or removed according
    #  to IMG_SRCS2 and IMG_FLAT_NOISE, above, as the other components)
    if DEBUG==False:
        for img_rm in (img_bck1_sub, img_nosrcs_patch, img_bck1_HF_sub, img_nosrcs_bck1_HF_sub, img_nosrcs_bck3_HF_sub,
                       img_nosrcs_bck3_HF_REP_sub, img_rms0, sim_tmp_Flat_PSFscale_noise, sim_bck_ss_tmp, sim_bck_tmp,
                       sim_bck_ss_bckrem_tmp, img_BW_map):
            # Check file existence and then eliminate it
            if os.path.isfile(WORKDIR+'/'+ALL_IMG_PREFIX+img_rm)==True:
                os.remove(WORKDIR+'/'+ALL_IMG_PREFIX+img_rm)


    end_time = time.time()
    execution_time = end_time - start_time
    print("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
    print(f"NOISEMPIRE execution time: {execution_time:.2f} seconds")
    print("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")


    if END_IN_PDB==True:
        stop()

if __name__ == '__main__':
    main()

