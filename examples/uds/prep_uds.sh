#!/bin/bash
# Links the MINERVA-UDS n3.0 inputs into the aperpy layout of config.py (OzStar). Usage: bash prep_uds.sh
#   external/uds_<band>_sci.fits, _wht.fits    native background-subtracted mosaics (uncompressed: memory-mapped by onecat)
#   external/uds_<band>_exp.fits.gz            grizli exposure-time maps (aperpy USE_EXPTIME)
#   output/uds_<band>_{sci,wht}_f444w-matched.fits   the v1.2 PSF-matched mosaics the v1.3 catalog was photometered on,
#                                              unzipped by gunzip_matched.sbatch (aperpy's convolve_images.py is not run)
#   intermediate/PSF/<band>_psf.fits, intermediate/kernels/<band>_kernel.fits   v1.3 empirical PSFs and matching kernels
#   output/star_masks/<PROJECT>_<VERSION>_<band>_starmask_dilated.fits.gz        v1.3 star masks, reused by aperpy
#   intermediate/diagnostics/<band>_star_cat.fits    v1.3 PSF star lists, where aperpy's combine step reads its
#                                              AUTOSTAR flags (aperpy's make_psfs.py is not run)
set -euo pipefail
shopt -s nullglob                                 # an empty folder (not fetched yet) adds no links
UDS_ROOT=${UDS_ROOT:-/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0}
VERSION=${UDS_VERSION:-onecat-v01}
W=${UDS_RUNS:-/fred/oz030/ilabbe/minerva/}UDS/$VERSION
M=$UDS_ROOT/mosaics
R=$UDS_ROOT/release_v1.3
mkdir -p $W/external $W/output/star_masks $W/intermediate/PSF $W/intermediate/kernels $W/intermediate/diagnostics \
         $W/catalogs
n=0
for f in $M/uds-grizli-v8.0-minerva-v3.0-40mas-*_sci_bkgsub.fits; do
  root=$(basename $f | sed 's/_sci_bkgsub.fits//')                  # ...-f090w-clear_drc, ...-f098m_drz
  tag=$(echo $root | sed 's/uds-grizli-v8.0-minerva-v3.0-40mas-//; s/_dr[cz]$//')   # f090w-clear, f098m, f150w2-f162m
  band=$(echo $tag | sed 's/-clear//; s/f150w2-//')
  ln -sf $f $W/external/uds_${band}_sci.fits
  ln -sf $M/${root}_wht.fits $W/external/uds_${band}_wht.fits
  ln -sf $M/${root}_exp.fits.gz $W/external/uds_${band}_exp.fits.gz
  mroot=$(echo $root | sed 's/f150w2-//')                          # matched F162M: ...-f162m_drc (no f150w2-)
  ln -sf $UDS_ROOT/psf_matched_v1.2/${mroot}_sci_f444w-matched.fits $W/output/uds_${band}_sci_f444w-matched.fits
  ln -sf $UDS_ROOT/psf_matched_v1.2/${mroot}_wht_f444w-matched.fits $W/output/uds_${band}_wht_f444w-matched.fits
  ln -sf $R/star_masks/MINERVA-UDS_n3.0_v1.3_${band}_starmask_dilated.fits.gz \
         $W/output/star_masks/MINERVA-UDS_${VERSION}_${band}_starmask_dilated.fits.gz
  n=$((n + 1))
done
for p in $R/psfs/empirical_psfs/*; do
  band=$(basename $p | grep -o 'f[0-9]*[a-z]*' | head -1)
  ln -sf $p $W/intermediate/PSF/${band}_psf.fits
done
for k in $R/psfs/kernels/*; do
  band=$(basename $k | grep -o 'f[0-9]*[a-z]*' | head -1)
  ln -sf $k $W/intermediate/kernels/${band}_kernel.fits
done
for s in $R/psfs/star_cats/*_star_cat.fits; do
  ln -sf $s $W/intermediate/diagnostics/$(basename $s)
done
echo "$n bands linked into $W, $(ls $W/intermediate/diagnostics | grep -c _star_cat.fits) PSF star lists"
missing=$(find -L $W/external $W/output $W/intermediate -maxdepth 2 -type l | wc -l)
echo "dangling links: $missing"
[ "$missing" = 0 ] || find -L $W/external $W/output $W/intermediate -maxdepth 2 -type l
