# Install

onecat is not on PyPI. Install it from the repository; Python 3.11 or later.

```bash
pip install git+https://github.com/ivolabbe/onecat.git
```

This installs onecat with its dependencies: numpy, scipy, astropy, scikit-image, SEP 1.4.1 (the version aperpy pins)
and [regionmap](https://github.com/ivolabbe/regionmap), which builds the exposure overlap region maps.

For development, a checkout in editable mode:

```bash
git clone https://github.com/ivolabbe/onecat.git
cd onecat
pip install -e ".[test]"
```

## Optional extras

| extra | adds | for |
|---|---|---|
| `test` | pytest, ruff, matplotlib, photutils | the test suite |
| `plots` | matplotlib | the noise QA figures and plotting scripts |
| `strategy` | photutils | PSF-matching kernels of the detection-strategy test (`onecat strategy`) |
| `docs` | mkdocs-material, mkdocstrings | this manual |

```bash
pip install -e ".[test,plots]"
```

## Check the install

```bash
onecat --help
pytest                      # about 265 tests on mock images, a few minutes
```

## With aperpy

Install onecat in the same environment as aperpy. aperpy needs the detection method `'onecat'`
(`src/onecat_detection.py`); until it is in aperpy's main branch, use the branch `feat/onecat-detection-module` of
<https://github.com/ivolabbe/aperpy>. See [onecat with aperpy](aperpy.md).

## On a cluster

On OzStar (Ngarrgu Tindebeek) the MINERVA-UDS run uses one virtual environment built in a SLURM job
(`examples/uds/setup_venv.sbatch`, Python 3.12 from the module system) and copies of onecat, aperpy and abckron in the
run's version directory. `examples/uds/README.md` has the commands. Compute nodes have no internet: install on the
login node or in a datamover job.

## Build this manual

```bash
pip install -e ".[docs]"
mkdocs serve                # http://127.0.0.1:8000
mkdocs build --strict       # into site/
```

Read the Docs builds it from `.readthedocs.yaml`.
