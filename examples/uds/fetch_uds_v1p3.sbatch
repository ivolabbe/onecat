#!/bin/bash
#SBATCH --job-name=uds-fetch-v1p3
#SBATCH --partition=datamover   # the login environment sets SBATCH_PARTITION=milan, which overrides this line:
#                                 submit with sbatch -p datamover (milan nodes have no internet)
#SBATCH --time=23:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=2
#SBATCH --output=fetch_v1p3_%j.log
# Read-only copies from CANFAR (vcp) of what the onecat UDS run compares to and photometers:
#   psf_matched_v1.2/   the 29 bands PSF-matched to F444W, sci and wht (minerva/uds/mosaics/nircam/n3.0/psf_matched/v1.2)
#   release_v1.3/       the n3.0_v1.3 ACS+WEBB SUPER catalog, segmentation map, star masks, PSFs, the PSF star lists
#                       (<band>_star_cat.fits: aperpy's AUTOSTAR flags) and README
#   mosaics/            grizli's exposure-time maps (*_exp.fits.gz) next to the native mosaics (aperpy USE_EXPTIME)
# Run from minerva-uds-n3.0/ on OzStar: sbatch -p datamover fetch_uds_v1p3.sbatch
set -u
V=/fred/oz030/ilabbe/mophongo/bin/venv-vos/bin
M=arc:projects/minerva/uds/mosaics/nircam/n3.0/psf_matched/v1.2
C=arc:projects/minerva/uds/catalogs/n3.0_v1.3
G=arc:projects/minerva/uds/mosaics/nircam/n3.0/grizli
ROOT=$PWD
getent hosts ws-uv.canfar.net >/dev/null || { echo "ws-uv.canfar.net does not resolve on $(hostname): stop"; exit 1; }
mkdir -p psf_matched_v1.2 release_v1.3/star_masks release_v1.3/psfs/kernels release_v1.3/psfs/empirical_psfs \
         release_v1.3/psfs/star_cats

cat > psf_matched_v1.2/README.md <<EOF
# MINERVA-UDS n3.0 mosaics PSF-matched to F444W (catalog pipeline v1.2 matching)

Copied read-only from CANFAR $M by fetch_uds_v1p3.sbatch (onecat examples/uds), job ${SLURM_JOB_ID}, $(date -u +%F).
29 bands (ACS, WFC3, NIRCam), sci and wht, gzipped. The images the n3.0_v1.3 catalog was photometered on; used by the
onecat UDS run for aperpy's photometry and the Kron images.
EOF
cat > release_v1.3/README.md <<EOF
# MINERVA-UDS n3.0_v1.3 catalog products (reference for the onecat UDS run)

Copied read-only from CANFAR $C by fetch_uds_v1p3.sbatch (onecat examples/uds), job ${SLURM_JOB_ID}, $(date -u +%F).
ACS+WEBB SUPER catalog, segmentation map, star masks (dilated, per band), PSF-matching kernels and empirical PSFs, and
the release README. v1.3 was Sam Cutler's catalog run of 2026-08-12; the onecat catalogs are crossmatched to its IDs.
EOF

fetch() {   # fetch <source> <destination directory>: skip a file already copied whole
  local src=$1 dst=$2 name size have
  name=$(basename "$src")
  size=$($V/vls -l "$src" 2>/dev/null | grep -v WARNING | awk '{print $5}')
  have=$(stat -c %s "$dst/$name" 2>/dev/null || echo 0)
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "have $name"; return; fi
  echo "$(date -u +%FT%TZ) $name ($size bytes)"
  $V/vcp "$src" "$dst/" || echo "FAILED $name"
}

NPAR=${NPAR:-4}   # parallel vcp streams: one stream from CANFAR runs at about 2 MB/s
cd $ROOT/psf_matched_v1.2
for f in $($V/vls $M 2>/dev/null | grep -v WARNING | grep 'f444w-matched.fits.gz$'); do
  while [ $(jobs -rp | wc -l) -ge $NPAR ]; do wait -n; done
  fetch "$M/$f" . &
done
wait

cd $ROOT/release_v1.3
fetch $C/README_n3.0_v1.3.txt .
fetch $C/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_v1.3_ACS+WEBB_Kf444w_SUPER_CATALOG.fits .
fetch $C/ACS+WEBB_chi-mean/ancillary/MINERVA-UDS_n3.0_v1.3_ACS+WEBB_SEGMAP.fits.gz .
for d in star_masks psfs/kernels psfs/empirical_psfs; do
  for f in $($V/vls $C/$d 2>/dev/null | grep -v WARNING); do fetch "$C/$d/$f" $d; done
done
S=$C/psfs/psf_diagnostics/individual_psf_results   # the PSF star lists of v1.3 (aperpy find_stars), one per band
for f in $($V/vls $S 2>/dev/null | grep -v WARNING | grep '_star_cat.fits$'); do fetch "$S/$f" psfs/star_cats; done

cd $ROOT/mosaics
for f in $($V/vls $G 2>/dev/null | grep -v WARNING | grep '_exp.fits.gz$'); do fetch "$G/$f" .; done

cd $ROOT
for d in psf_matched_v1.2 release_v1.3; do
  find $d -type f | xargs stat -c %s | awk -v d=$d '{s+=$1; n++} END {printf "%s: %.1f GB in %d files\n", d, s/1e9, n}'
done
grep -c FAILED fetch_v1p3_${SLURM_JOB_ID}.log || true
echo done
