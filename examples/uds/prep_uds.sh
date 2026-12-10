#!/bin/bash
# Links the MINERVA-UDS n3.0 inputs into the aperpy layout of config.py (OzStar). Usage: bash prep_uds.sh
# Mosaics -> $W/external/uds_<band>_{sci_bkgsub,wht}.fits.gz; PSFs -> $W/intermediate/PSF/<band>_psf.fits.
set -euo pipefail
UDS_ROOT=${UDS_ROOT:-/fred/oz030/ilabbe/abckron_example/minerva-uds-n3.0}
W=${UDS_RUNS:-/fred/oz030/ilabbe/minerva/}UDS/onecat-v01
mkdir -p $W/external $W/output $W/intermediate/PSF $W/intermediate/kernels $W/catalogs
for f in $UDS_ROOT/mosaics/uds-grizli-v8.0-minerva-v3.0-40mas-*_drc_sci_bkgsub.fits.gz; do
  tag=$(basename $f | sed 's/uds-grizli-v8.0-minerva-v3.0-40mas-//; s/_drc_sci_bkgsub.fits.gz//')   # f090w-clear, f435w, f150w2-f162m
  band=$(echo $tag | sed 's/-clear//; s/f150w2-//')
  ln -sf $f $W/external/uds_${band}_sci_bkgsub.fits.gz
  ln -sf ${f/_sci_bkgsub/_wht} $W/external/uds_${band}_wht.fits.gz
  ln -sf $UDS_ROOT/psfs/${band}_psf_norm.fits $W/intermediate/PSF/${band}_psf.fits
done
ls $W/external | wc -l
