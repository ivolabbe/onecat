# Speed and memory

## Settings

onecat works in threads: numpy, scipy and SEP release Python's lock in their image loops, so bands, strips of rows,
regions and templates run in parallel without copies of the images. Two settings:

| setting | what runs in parallel | default |
|---|---|---|
| `ONECAT_THREADS` | strips, regions and templates of one band (little memory each) | `SLURM_CPUS_PER_TASK`, else the machine's CPUs (on Apple silicon its performance cores) |
| `ONECAT_BAND_THREADS` | whole bands, each holding its own band-sized arrays | as many bands as fit 80% of the memory limit, at most the threads |
| `ONECAT_MEMORY_GB` | the memory limit | the SLURM job's memory, else the cgroup limit, else the RAM |

A limit that is set wins. `make_catalog` logs what it chose and the expected peak, for example:

```text
compute: 32 threads, 2 of 19 bands at once (fit in memory); memory limit 137 GB (SLURM_MEM_PER_NODE), expected peak 95.5 GB on 876 Mpx
```

`--strip-rows` (default 1024) sets the rows per strip of the builds; it changes speed and memory, not the result.

## Memory

The arrays of a run, in bytes per pixel of the image (traced on a 4096 px window of MINERVA-UDS):

| | bytes per pixel |
|---|---|
| one band in flight | about 45 |
| the rest of the run | about 21 |
| the steps on G (any number of threads) | about 64-70 |

The input mosaics are memory-mapped and read a strip or a band at a time; they are not counted. The peak of a run is
about max(21 + 45 × bands at once, 70) bytes per pixel. For the 876 Mpx MINERVA-UDS mosaic:

| machine | bands at once | expected peak |
|---|---|---|
| laptop, 64 GB | 1 | 57 GB, above 80% of the memory |
| 128 GB node | 2 | 95 GB |
| 256 GB node | 4 | 172 GB |
| 514 GB node | 9-10 | 370-410 GB |

## Time

The detection step alone, against aperpy's (`examples/aperpy/cost.py`): 4 bands of a 4096 × 4096 px UDS window, a
laptop, one process per run. The last two columns scale by the pixel count to 200 Mpx per band (an 800 MB float32
image).

| | cores | wall | peak memory | 200 Mpx: time | 200 Mpx: memory |
|---|---|---|---|---|---|
| aperpy (chi-mean, SEP twice) | 1 | 17 s | 56 B/px | 3.4 min | 11 GB |
| onecat | 1 | 73 s | 85 B/px | 15 min | 17 GB |
| onecat | 8 | 36 s | 213 B/px | 7 min | 43 GB |

onecat does more per band: it measures the noise and the sky per overlap region, and builds G three times (the data,
the negated data and the catalog) with three SEP runs, to set the threshold from the negated data. With 4 bands at
most 4 bands run at once and SEP runs on one core, so more cores than about 4 add little; with 19 bands the band steps
spread over more cores.

Where the time goes, at 8 threads on the same window: the noise of the bands 34%, SEP and the purity test 22%, the
template step 17%, catalog columns and aperture photometry 8%.

## Benchmark a machine

`onecat bench` times a 4096 px window of the data at 1, 2, 4, ... threads, measures the bytes per pixel, and
recommends the bands at once, the threads and the strip rows for the whole image on each kind of node:

```bash
onecat bench <aperpy config dir> ACS+WEBB --nodes milan:64:256 milan-c:64:514 largemem1t:64:1030
```

Every step of a run logs its wall time (`noise of the bands: done in 9.0 s`, `strip pass: done in 1.3 s (reading and
noise 0.3 s, matched filters 0.6 s, 1 templates 0.4 s)`), so the log of a real run is also its profile.
