#!/bin/bash
#SBATCH --job-name=uds-gunzip
#SBATCH --partition=milan
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=gunzip_matched_%j.log
# Unzips the PSF-matched mosaics (psf_matched_v1.2/*.fits.gz, kept) next to themselves, 8 at a time: aperpy, onecat and
# ABC-Kron's injection workers memory-map uncompressed FITS, and would read a .gz whole. Run from minerva-uds-n3.0/
# after fetch_uds_v1p3.sbatch: sbatch gunzip_matched.sbatch
set -euo pipefail
cd psf_matched_v1.2
ls *_f444w-matched.fits.gz | sed 's/.gz$//' | while read f; do [ -s "$f" ] || echo "$f.gz"; done | \
  xargs -r -P 8 -I{} sh -c 'gunzip -k -f "{}" && echo "unzipped {}"'
ls *_f444w-matched.fits | wc -l
du -sh --apparent-size . | cut -f1
