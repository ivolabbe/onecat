"""J8: the static population mix (SED classes and their shares against magnitude)."""
import numpy as np
import pytest

from onecat import PopulationMix, nircam_1_5um_weights

from conftest import BANDS


def two_class_mix() -> PopulationMix:
    return PopulationMix(names=("a", "b"), redshifts=np.array([1.0, 7.0]), mag_centers=np.array([24.0, 26.0, 28.0]),
                         fraction=np.array([[0.9, 0.5, 0.2], [0.1, 0.5, 0.8]]),
                         shapes={"a": {"f150w": 1.0, "f444w": 1.0}, "b": {"f150w": 0.5, "f444w": 1.0}})


def test_packaged_table_is_consistent():
    mix = PopulationMix.load()
    assert len(mix.names) == 15 and mix.reference_band == "f444w"
    assert np.allclose(mix.fraction.sum(axis=0), 1.0)
    assert np.all(mix.seds(BANDS)[:, BANDS.index("f444w")] == 1.0)


def test_packaged_table_numbers():
    """The numbers of scripts/make_population_mix.py on GOODS-S + GOODS-N (fractions) and PRIMER-UDS (SEDs)."""
    mix = PopulationMix.load()
    k = {n: i for i, n in enumerate(mix.names)}
    faint = mix.fractions(28.5)
    assert faint[k["z4.5-6"]] == pytest.approx(0.0826, abs=5e-4) and faint[k["z8-20"]] == pytest.approx(0.0091, abs=5e-4)
    assert mix.fractions(22.5)[k["z0-1_red"]] == pytest.approx(0.2326, abs=5e-4)
    assert mix.redshifts[k["z6-8"]] == pytest.approx(6.78, abs=0.01)
    sed = mix.seds(("f090w", "f115w", "f444w"))
    assert sed[k["z8-20"], 0] < 0.01 and sed[k["z8-20"], 1] > 0.1      # the Lyman break lies between F090W and F115W
    assert 0.5 < sed[k["z0-1_mid"], 0] < 1.0


def test_fractions_interpolate_between_bin_centers_and_hold_outside():
    mix = two_class_mix()
    assert mix.fractions(25.0) == pytest.approx([0.7, 0.3])
    assert mix.fractions(31.0) == pytest.approx(mix.fractions(28.0)) and mix.fractions(20.0) == pytest.approx([0.9, 0.1])
    many = mix.fractions([24.0, 27.0])
    assert many.shape == (2, 2) and np.allclose(many.sum(axis=1), 1.0)


def test_draw_follows_the_shares_and_the_seed():
    mix = two_class_mix()
    mags = np.full(20000, 27.0)
    k = mix.draw(np.random.default_rng(5), mags)
    assert np.array_equal(k, mix.draw(np.random.default_rng(5), mags))
    assert np.mean(k == 1) == pytest.approx(0.65, abs=4 * np.sqrt(0.65 * 0.35 / mags.size))
    assert set(np.unique(mix.draw(np.random.default_rng(1), np.array([[24.0, 28.0]]))).tolist()) <= {0, 1}


def test_seds_for_unit_flux_in_a_stack():
    mix = two_class_mix()
    assert mix.seds(("F150W", "f444w")) == pytest.approx(np.array([[1.0, 1.0], [0.5, 1.0]]))
    sed = mix.seds(("f150w", "f444w"), weights=(1.0, 1.0))
    assert sed.mean(axis=1) == pytest.approx([1.0, 1.0]) and sed[1, 0] / sed[1, 1] == pytest.approx(0.5)
    w = nircam_1_5um_weights(list(BANDS))
    packaged = PopulationMix.load().seds(BANDS, weights=w)
    assert packaged @ w / w.sum() == pytest.approx(np.ones(15))


def test_unknown_band_and_bad_tables_are_refused():
    mix = two_class_mix()
    with pytest.raises(KeyError, match="f999x"):
        mix.seds(("f444w", "f999x"))
    with pytest.raises(ValueError, match="sum to 1"):
        PopulationMix(names=("a",), redshifts=np.array([1.0]), mag_centers=np.array([24.0]), fraction=np.array([[0.5]]),
                      shapes={"a": {"f444w": 1.0}})
