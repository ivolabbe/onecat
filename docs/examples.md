# Examples

Each folder under `examples/` in the repository has a README with the commands, what they write and the results.

| example | what it shows | data |
|---|---|---|
| [`examples/aperpy`](https://github.com/ivolabbe/onecat/tree/main/examples/aperpy) | onecat with aperpy, run separately and inside aperpy (identical results), aperpy's chi-mean for comparison, the detection cost against aperpy (`cost.py`) and the overlap-region figure (`region_figure.py`) | a 1024 px mock, made on the first run |
| [`examples/uds_lw_1k`](https://github.com/ivolabbe/onecat/tree/main/examples/uds_lw_1k) | onecat on its own (`onecat run`, a TOML config) and inside aperpy on 1024 x 1024 px of MINERVA-UDS in F277W, F356W and F444W; the two write the same detection | 30 MB cut from the MINERVA-UDS mosaics (`make_data.py`) |
| [`examples/end_to_end`](https://github.com/ivolabbe/onecat/tree/main/examples/end_to_end) | the whole chain: onecat detection, aperpy photometry, ABC-Kron totals, catalog checks and completeness | a 512 px MINERVA-UDS cutout or its mock (`make_mock.py --size N`) |
| [`examples/uds`](https://github.com/ivolabbe/onecat/tree/main/examples/uds) | the MINERVA-UDS catalogs on a SLURM cluster: onecat detection, aperpy photometry, ABC-Kron; the run script, its steps and options | the MINERVA-UDS mosaics (OzStar) |
| [`examples/noise_maps`](https://github.com/ivolabbe/onecat/tree/main/examples/noise_maps) | onecat's noise model as images for other packages | an aperpy configuration or an onecat TOML file |
| [`examples/noise_check`](https://github.com/ivolabbe/onecat/tree/main/examples/noise_check) | the noise width and background offset per overlap region for every noise model | a section or a mock |
| [`examples/detection_strategies`](https://github.com/ivolabbe/onecat/tree/main/examples/detection_strategies) | several detection images of one section at a common false count, and their completeness for injected sources of several SEDs | a section, from a TOML file |

## The aperpy example in short

```bash
APERPY=~/code/aperpy python examples/aperpy/run.py          # separate, inside and chi-mean on the mock
python examples/aperpy/run.py --p-astro 0.9                  # a stricter purity
python examples/aperpy/cost.py DATA --regions REGIONS        # time and memory of the detection step alone
```

Results are in [onecat with aperpy](aperpy.md#worked-example) and [Speed and memory](performance.md#time).
