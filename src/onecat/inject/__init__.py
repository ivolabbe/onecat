"""Injection: rendering (ABC-Kron's pixel-integrated renderer), placement (positions, sky blocks, train/test split) and
completeness by injection through the full detection chain."""
from onecat.inject.completeness import InjectConfig, completeness, logistic_fit
from onecat.inject.design import block_ids, empty_positions, n_block_columns, train_test_split, uniform_positions
from onecat.inject.render import render_angular_source, render_source, render_unit_pair

__all__ = ["InjectConfig", "block_ids", "completeness", "empty_positions", "logistic_fit", "n_block_columns",
           "render_angular_source", "render_source", "render_unit_pair", "train_test_split", "uniform_positions"]
