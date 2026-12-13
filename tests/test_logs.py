"""onecat.logs: the log file always gets DEBUG; the screen INFO by default, DEBUG when verbose, warnings when quiet;
range checks warn with the expected range."""
import logging
import warnings

from onecat.logs import check_range, setup_logging


def emit() -> None:
    lg = logging.getLogger("onecat.noise")
    lg.debug("region 3: 41210 blank pixels, factor 1.0312")
    lg.info("f444w: noise factors of 8 of 8 exposure regions")
    lg.warning("too few blank pixels")


def test_file_always_gets_everything_and_the_screen_follows_the_flags(tmp_path, capfd):
    expect = {"default": (False, True, True), "verbose": (True, True, True), "quiet": (False, False, True)}
    for mode, (debug, info, warn) in expect.items():
        f = tmp_path / f"{mode}.log"
        setup_logging(f, verbose=mode == "verbose", quiet=mode == "quiet")
        emit()
        text = f.read_text()
        assert "region 3: 41210" in text and "noise factors of 8" in text and "WARNING onecat.noise: too few" in text
        assert text.splitlines()[0].split(": ", 1)[1].startswith("onecat ")    # first line: the code version
        err = capfd.readouterr().err
        assert ("region 3: 41210" in err, "noise factors of 8" in err, "WARNING: too few" in err) == (debug, info, warn)


def test_python_warnings_go_to_the_log(tmp_path):
    """pytest intercepts warnings itself, so the capture is installed and removed inside a catch_warnings block."""
    f = tmp_path / "w.log"
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        logging.captureWarnings(False)
        setup_logging(f, quiet=True)
        warnings.warn("a template was skipped", stacklevel=1)
        logging.captureWarnings(False)
    assert "a template was skipped" in f.read_text()


def test_check_range_names_the_value_and_the_expected_range(tmp_path):
    f = tmp_path / "c.log"
    setup_logging(f, quiet=True)
    lg = logging.getLogger("onecat.detimage")
    assert check_range(lg, "f444w: kappa", 1.6, 1.0, 2.5)
    assert not check_range(lg, "f444w: kappa", 3.1, 1.0, 2.5, why="drizzled pixels correlate over a few pixels")
    assert "f444w: kappa = 3.1 outside the expected 1-2.5 (drizzled pixels correlate over a few pixels)" in f.read_text()
