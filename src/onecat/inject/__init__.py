"""Injection: rendering (pixel-integrated Sersic profiles convolved with the PSF; moved here from ABC-Kron 0.6.1), placement (positions, sky blocks, train/test split) and
completeness by injection through the full detection chain, the detections that real sources add on their outskirts, and
the static population mix that gives an injected source its SED."""
from onecat.inject.completeness import InjectConfig, completeness, logistic_fit
from onecat.inject.design import block_ids, empty_positions, n_block_columns, train_test_split, uniform_positions
from onecat.inject.outskirts import induced_detections, outskirt_fraction
from onecat.inject.population import PopulationMix
from onecat.inject.render import render_angular_source, render_source, render_unit_bands, render_unit_pair

__all__ = ["InjectConfig", "PopulationMix", "block_ids", "completeness", "empty_positions", "induced_detections",
           "logistic_fit", "n_block_columns", "outskirt_fraction", "render_angular_source", "render_source",
           "render_unit_bands", "render_unit_pair", "train_test_split", "uniform_positions"]
