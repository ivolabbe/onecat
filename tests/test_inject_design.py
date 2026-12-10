"""Injection placement: uniform positions on valid pixels, sky blocks, the train/test checkerboard."""
import numpy as np
import pytest

from onecat import block_ids, train_test_split, uniform_positions


def test_uniform_positions_stay_on_valid_pixels_inside_the_margin():
    valid = np.zeros((300, 400), bool)
    valid[:, 200:] = True
    x, y = uniform_positions(np.random.default_rng(3), 500, valid, margin=20)
    assert len(x) == 500 and np.all(x >= 199.5) and np.all((x < 380) & (y >= 20) & (y < 280))


def test_uniform_positions_same_seed_same_positions():
    valid = np.ones((200, 200), bool)
    a = uniform_positions(np.random.default_rng(7), 50, valid, 10)
    b = uniform_positions(np.random.default_rng(7), 50, valid, 10)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_uniform_positions_refuse_an_image_without_room():
    with pytest.raises(ValueError):
        uniform_positions(np.random.default_rng(0), 10, np.ones((30, 30), bool), margin=20)


def test_block_ids_unique_for_wide_images():
    x = np.array([100.0, 8000.0, 100.0]); y = np.array([100.0, 100.0, 1600.0])
    ids = block_ids(x, y, width_pix=9000, block_pix=1500)
    assert len(set(ids.tolist())) == 3 and ids[2] == 6


def test_split_is_a_checkerboard():
    x = np.array([0.0, 1500.0, 0.0, 1500.0]); y = np.array([0.0, 0.0, 1500.0, 1500.0])
    assert train_test_split(x, y, 1500).tolist() == ["train", "test", "test", "train"]
