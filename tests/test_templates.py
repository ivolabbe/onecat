"""F4: the template bank."""
import numpy as np
import pytest

from onecat import BAND_EDGES, Bands, continuum_templates, covered_bank, default_bank, line_templates, shape_templates

from conftest import BANDS


def test_line_in_a_medium_band_also_counts_in_its_broad_band():
    t = {x.name: x.weights for x in line_templates(BANDS)}
    w = t["line_f335m"]
    i335, i356 = BANDS.index("f335m"), BANDS.index("f356w")
    assert w[i335] > 0 and w[i356] > 0 and np.count_nonzero(w) == 2
    bw = {b: BAND_EDGES[b][1] - BAND_EDGES[b][0] for b in ("f335m", "f356w")}
    assert w[i335] / w[i356] == pytest.approx(bw["f356w"] / bw["f335m"])


def test_identical_line_templates_are_dropped():
    names = [x.name for x in line_templates(("f356w", "f360m", "f444w"))]
    assert names.count("line_f356w") + names.count("line_f360m") == 1


def test_total_image_weights_are_every_band_redward_of_f090w():
    from onecat import nircam_1_5um_weights

    w = nircam_1_5um_weights(list(BANDS))
    assert w[BANDS.index("f090w")] == 0 and w[BANDS.index("f115w")] == 1 and w[BANDS.index("f814w")] == 0
    assert w.sum() == len(BANDS) - 3


def test_shape_template_without_a_band_value_is_skipped_with_a_warning():
    with pytest.warns(UserWarning, match="skipped"):
        out = shape_templates(("f444w", "f999x"))
    assert out == []


def test_default_bank_order_and_unknown_band():
    names = [t.name for t in default_bank(BANDS)]
    assert names[-8:] == ["flat", "quiescent_z3", "dropout_f090w", "dropout_f115w", "dropout_f150w", "dropout_f200w",
                          "dropout_f277w", "lrd_z6"]
    with pytest.raises(KeyError, match="no bandpass"):
        default_bank(("f444w", "f999x"))


def test_covered_bank_drops_templates_of_patchy_bands():
    """The line of a band with 10% coverage goes; a line in a well-covered MB inside a patchy BB stays; flat stays."""
    names = ["f277w", "f356w", "f410m", "f444w"]
    rng = np.random.default_rng(0)
    whts = {b: np.ones((100, 100), np.float32) for b in names}
    whts["f444w"][:, 10:] = 0                                   # F444W covers 10% of the footprint
    bands = Bands.from_arrays({b: rng.normal(0, 1, (100, 100)) for b in names}, whts=whts)
    cov = bands.coverage(strip_rows=30)
    assert cov == pytest.approx([1, 1, 1, 0.1])
    bank = line_templates(names) + continuum_templates(names)
    kept = [t.name for t in covered_bank(bank, cov, 0.2)]
    assert "line_f444w" not in kept
    assert {"line_f277w", "line_f356w", "line_f410m", "flat"} <= set(kept)


def test_no_line_templates_for_hst_bands_but_their_flux_counts():
    """A line in F814W adds a few percent to the broad band: no template of its own; the F090W line still includes F814W."""
    names = ["f606w", "f814w", "f090w", "f115w"]
    t = {x.name: x.weights for x in line_templates(names)}
    assert "line_f606w" not in t and "line_f814w" not in t
    assert t["line_f090w"][1] > 0                               # the F090W line also falls in F814W


def test_dropout_templates_need_their_band_and_measured_priors_apply():
    """A dropout template is in the bank only with its dropout band; with_priors sets the measured weights by name."""
    from onecat.templates import SHAPE_SOURCES, log_priors, with_priors

    names = [t.name for t in default_bank(("f115w", "f150w", "f200w", "f277w", "f356w", "f444w"))]
    assert "dropout_f090w" not in names and {"dropout_f115w", "dropout_f150w", "dropout_f200w", "dropout_f277w"} <= set(names)
    assert "z = 7.25" in SHAPE_SOURCES["dropout_f090w"] and "z = 24.72" in SHAPE_SOURCES["dropout_f277w"]
    bank = with_priors(default_bank(BANDS))
    pri = {t.name: t.prior for t in bank}
    assert pri["flat"] > 0.5 > pri["dropout_f115w"] > pri["lrd_z6"] > 0
    assert np.isclose(np.exp(log_priors(bank)).sum(), 1.0)
    assert with_priors(default_bank(BANDS), {"flat": 3.0})[[t.name for t in bank].index("flat")].prior == 3.0
