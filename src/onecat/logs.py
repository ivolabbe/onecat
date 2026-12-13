"""Logging of onecat: short feedback on the screen, a detailed leveled log in a file, warnings when a number does not
make sense.

Rules (also in AGENTS.md and docs/DESIGN.md, "Logging"):
- Library modules log to `logging.getLogger(__name__)` (under "onecat") and never configure handlers or print.
- Entry points (the onecat CLI, drivers, study scripts) call `setup_logging` once.
- Screen: INFO by default (one line per step or result: what was done, the key numbers with units, the time taken);
  DEBUG with verbose (per band, per region, parameters, intermediate values); WARNING and above only with quiet.
- Log file: always DEBUG and above, with time, level and module. Its first lines are the code version, the command,
  the host and the versions of Python, numpy and astropy.
- WARNING: a check failed but the run can go on (a factor outside its expected range, a fallback taken, too little
  blank sky, a band with almost no coverage). Use `check_range` / `check` so the expected range is in the message.
- Errors raise; never log an error and continue.
- Python warnings (warnings.warn, e.g. from astropy) go to the same log.
"""
from __future__ import annotations

import logging
import platform
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
SCREEN_FORMAT = "%(asctime)s %(message)s"
SCREEN_DATE = "%H:%M:%S"


class _ScreenFormatter(logging.Formatter):
    """Screen lines: time and message; warnings and errors carry their level."""

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        if record.levelno >= logging.WARNING:
            head, _, msg = line.partition(" ")
            return f"{head} {record.levelname}: {msg}"
        return line


def setup_logging(log_file: str | Path | None = None, verbose: bool = False, quiet: bool = False,
                  extra: tuple[str, ...] = ()) -> None:
    """Configure the "onecat" logger, the Python warnings and `extra` loggers (e.g. a driver's own).

    Args:
        log_file: Log file (appended); None: screen only.
        verbose: Screen at DEBUG (default INFO).
        quiet: Screen at WARNING (batch jobs whose output nobody reads live); the file is unchanged.
        extra: Further logger names to route to the same handlers.

    Calling it again replaces the handlers of these loggers.
    """
    screen = logging.StreamHandler(sys.stderr)
    screen.setLevel(logging.WARNING if quiet else logging.DEBUG if verbose else logging.INFO)
    screen.setFormatter(_ScreenFormatter(SCREEN_FORMAT, SCREEN_DATE))
    handlers: list[logging.Handler] = [screen]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, mode="a")
        file.setLevel(logging.DEBUG)
        file.setFormatter(logging.Formatter(FILE_FORMAT))
        handlers.append(file)
    logging.captureWarnings(True)
    for name in ("onecat", "py.warnings", *extra):
        lg = logging.getLogger(name)
        lg.setLevel(logging.DEBUG)
        lg.propagate = False
        for h in list(lg.handlers):
            lg.removeHandler(h)
        for h in handlers:
            lg.addHandler(h)
    log = logging.getLogger("onecat")
    import astropy
    import numpy

    from onecat.strategy import code_version

    log.debug("onecat %s; command: %s", code_version(), " ".join(sys.argv))
    log.debug("host %s, Python %s, numpy %s, astropy %s; log file %s", platform.node(), platform.python_version(),
              numpy.__version__, astropy.__version__, log_file)


@contextmanager
def step(log: logging.Logger, what: str) -> Iterator[None]:
    """Log the start of a step (DEBUG) and its end with the time taken (INFO)."""
    t0 = time.time()
    log.debug("%s ...", what)
    yield
    log.info("%s: done in %.1f s", what, time.time() - t0)


def check(log: logging.Logger, ok: bool, msg: str, *args: object) -> bool:
    """Log a WARNING with msg % args when ok is False; returns ok."""
    if not ok:
        log.warning(msg, *args)
    return bool(ok)


def check_range(log: logging.Logger, what: str, value: float, lo: float, hi: float, unit: str = "",
                why: str = "") -> bool:
    """Log a WARNING when value lies outside [lo, hi]: the message names the quantity, its value, the expected range
    and, if given, why the range is expected. Returns True when the value is inside."""
    ok = lo <= value <= hi
    if not ok:
        u = f" {unit}" if unit else ""
        log.warning("%s = %.4g%s outside the expected %.4g-%.4g%s%s", what, value, u, lo, hi, u, f" ({why})" if why else "")
    return ok
