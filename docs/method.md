# onecat: method

## Noise

Each band's rms is 1/√w from its weight map w, times a factor per weight region. The regions come from a multi-Otsu
split of the weights (3 by default). In each region, the factor is the width of a zero-mean Gaussian fitted to the
negative half of the histogram of the science pixels normalized by 1/√w. Sources are positive, so that half is noise.

## Matched stack of one template

A template is the relative flux t_b of an SED in each band b. With all bands on one PSF:

D = Σ_b t_b sci_b / rms_b² / √(Σ_b t_b² / rms_b²)

D is the S/N image of a source with that SED; it is the optimal linear combination of the bands for it. The flux
stack

F = Σ_b t_b sci_b / rms_b² / (Σ_b t_b² / rms_b²)

is its total-magnitude image.

## Smoothing and the maximum over templates

Each D_k is smoothed with one Gaussian (FWHM 3.5 px, the MINERVA release kernel) and divided by its measured smoothed
noise σ_k (σ-clipped standard deviation on a fixed grid of pixels):

S_k = (kernel ∗ D_k) / σ_k,   S_max = max_k S_k.

A pixel is above a threshold in S_max if and only if it is above it in at least one S_k. S_max is mapped to a
unit-normal significance

G = Φ⁻¹(Φ(S_max)^K_eff),

with K_eff, the effective number of independent templates, from the median of max_k(−S_k): K_eff = ln(1/2) / ln Φ(median).
SEP segments and deblends G without a further filter, at a threshold t in σ. The equivalent threshold on one template
is t_flag = Φ⁻¹(Φ(t)^(1/K_eff)).

## Detection columns

For each segment: the peak of G (`det_peak`), the S/N of the best template there, S_max = Φ⁻¹(Φ(det_peak)^(1/K_eff))
(`det_snr`), the winning template (`det_template`), and `det_flag`, bit k set where at least minarea pixels of the
segment have S_k ≥ t_flag: the source is detected by template k alone. A sample selected on template X is the
catalog with bit X set; its completeness follows from injections and S_X alone (`template_selection`).

## Purity

The negated bands, run through the same detection (same noise factors, σ_k, K_eff and threshold), turn sources into
negative features that G does not detect; noise, its correlation and the reduction artifacts stay. Their detections
estimate the false detections. The threshold is set so that the false fraction among detections with
t ≤ det_snr < 2t (the faintest factor of two) is at most 10%. In words, f(t) is the fraction of catalog entries in the
faintest 0.75 mag above the limit that are expected to be spurious (2.5 log₁₀ 2 = 0.75 mag); a `use_det` flag marks det_snr ≥ 5.

## Completeness

Sources (Sérsic, default exponential with r_e = 0.07", convolved with the one PSF, scaled per band by an SED) are added
at empty positions; G is rebuilt in a window around each with the data's noise factors, σ_k, K_eff and threshold.
Every S_k is linear, so this is exact away from the window edge. A detection within 2.5 px recovers the source.
