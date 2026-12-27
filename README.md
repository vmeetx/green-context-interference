# Interference between kernels in CUDA green contexts

CUDA green contexts give two kernels separate SMs of one GPU, but the kernels still share the L2 cache and the memory bandwidth. This repository contains the code and the results for the paper

> Veer Meet. *What SM Partitioning Leaves Shared: Prefill and Decode Under CUDA Green Contexts on an H100.* 2026.

The main result: a decode kernel on 92 SMs slows a prefill kernel on the other 40 SMs by about 2×, although the two share no SM.

One CUDA program runs a *measured* kernel in one green context and a *colocated* kernel in another. It launches the measured kernel in blocks of 20, alternating between blocks alone and blocks next to the colocated kernel, and times every launch.

```
src/            the program
experiments/    one folder per experiment: runs.txt (what to run) and analyze.py (what it shows)
scripts/        run.sh runs an experiment, collect.py turns its output into tables
data/           our tables, one row per run of the program
plots/          one script per figure of the paper
```

## Get the results of the paper from our data

This needs Python 3.9 or later and no GPU.

```
pip install -r requirements.txt                 # matplotlib, only for the figures
python experiments/batch_size/analyze.py        # prints the numbers
python plots/share_vs_batch.py                  # writes plots/figures/share_vs_batch.pdf
```

| Experiment | Question | In the paper |
|---|---|---|
| `batch_size` | How do the slowdown of prefill and decode's share of the bandwidth depend on the decode batch size? | Figures 1 and 2 |
| `stream_vs_decode` | How does a plain read kernel compare with decode? | Sections 4 and 6 |
| `five_kernels` | Are other kernels slowed as well? | Section 5 |
| `sm_split` | Does the SM allocation matter? | Figure 3 |
| `duty_cycle` | What if decode runs only part of the time? | Section 5 |
| `bursty_vs_paced` | Does it matter when the reads arrive, at equal average bandwidth? | Figure 4 |
| `shorter_bursts` | What if the bursts are half as long? | Section 5 |
| `bytes_in_flight` | Does a kernel that requests more bytes at the same time cause more slowdown, at equal bandwidth alone? | Section 6 |
| `gemm_selection` | Which GEMM kernel does cuBLASLt choose for a partition, and is it a good choice? | Section 7 |
| `compute_only` | Does a kernel that does not use memory cause a slowdown? | Section 8 |
| `sm_confinement` | Does a green context really stay on its SMs? | Section 8 |
| `l2_eviction` | Does eviction from the L2 explain the slowdown? | Section 8 |

The scripts for the figures are `share_vs_batch.py`, `slowdown_vs_batch.py`, `slowdown_vs_split.py` and `slowdown_bursts.py` in `plots/`.

## Run an experiment

You need an H100 with 132 SMs that nobody else is using, CUDA 12.8 and a driver with green context support (we used driver API 12.8).

```
make -C src                                     # add CUDA_HOME=/path/to/cuda if it is not in /usr/local/cuda
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh batch_size node1
python scripts/collect.py runs/batch_size my_data
python experiments/batch_size/analyze.py my_data
```

`run.sh` runs every line of `experiments/batch_size/runs.txt` six times in random order. A third argument changes the number of repetitions; each `runs.txt` says how many the paper uses. `collect.py` turns the raw output into tables with the same columns as those in `data/`.

You can also run a single configuration. This times prefill on 40 SMs next to decode with batch size 8 on the other 92:

```
src/interference pair --measured prefill --colocated decode:8 --out test
```

It writes the time of every launch to `test/launches.csv`, one line per block of launches to `test/blocks.csv`, and the settings to `test/run.json`. `src/interference --help` lists all kernels and options.

## Kernels

All LLM kernels are bf16 matrix multiplies with the shapes of Llama-3-8B. `--active 50` turns the reader into the *bursty* reader of the paper (100 µs on, 100 µs off), and `--pause 9500` into a *paced* one, which waits 9,500 cycles after every 2 KiB that a warp reads. The `latency` command replaces the measured kernel by a single thread that times one read after the other.

| Name | Operation | Output rows × columns × inner dimension |
|---|---|---|
| `prefill` | attention output projection, 512 tokens | 512 × 4096 × 4096 |
| `prefill2` | gate and up projection, 4,096 tokens | 4096 × 28672 × 4096 |
| `prefill-down` | down projection, 4,096 tokens | 4096 × 4096 × 14336 |
| `decode:B` | gate and up projection, batch size B | B × 28672 × 4096 |
| `decode2:B` | down projection, batch size B | B × 4096 × 14336 |
| `copy:MB` | copies an array of MB million bytes (default 64) | |
| `stream`, `reader` | read a 256 MiB buffer, with 64 and 512 thread blocks | |
| `gemv` | our own GEMV, with a chosen number of loads in flight | |
| `spin` | takes all warp slots and does not use memory | |

## Data

Each row of a table in `data/` is one run of the program. `session` is one call of `run.sh` on one GPU: `node1` and `node2` are two machines, and `node1_a` to `node1_d` are four sessions on the first. `run` is the name in `runs.txt`, and `repetition` counts from 1. A column is empty if it does not apply to a run or could not be measured.

| Column | Meaning |
|---|---|
| `ms_alone`, `ms_colocated` | mean time of a launch of the measured kernel |
| `slowdown` | ratio of the two |
| `slowdown_timer`, `slowdown_median` | the same from the GPU timer around each block, and from medians |
| `clock_ratio_during`, `clock_ratio_after` | SM clock when colocated divided by the clock alone, read during and right after a block |
| `measured_alone_gbps` | bandwidth of the copy kernel alone |
| `colocated_alone_gbps`, `colocated_alone_launches_per_s` | rate of the colocated kernel alone |
| `colocated_gbps` | its rate next to the measured kernel, averaged over its whole run |
| `colocated_gbps_in_block`, `colocated_launches_per_s` | the same, counting only launches inside the blocks |
| `share_lower_bound` | lower bound on its share of the bandwidth |
| `colocated_busy` | share of the block in which one of its launches was running |
| `long_read_share` | share of the time of the latency probe that goes to reads of 1,300 cycles or more |
| `busy_us`, `silent_us`, `busy_share` | length of the busy and silent phases of the bursty reader, seen by the latency probe |
| `ms_other_sms_idle`, `ms_other_sms_held`, `idle_over_held` | run time while the SMs of the other partition are idle or occupied, and the ratio |
| `sms`, `rank`, `algorithm`, `tile`, `split_k`, `waves` | SMs of the partition, and what cuBLASLt reports for its candidate number `rank` |

## Limitations

- The data was measured with an earlier version of the program, and its output was converted to the present format before running `scripts/collect.py`. The present version has not been run on an H100 yet, only tested on a laptop GPU.
- During some sessions on both nodes, another idle process held memory on the GPU (Appendix A of the paper lists them). `collect.py` is stricter with new runs and leaves out every run during which another process was on the GPU.
- `collect.py` does not apply two checks of the paper: that runs without a colocated kernel differ from isolation by at most 0.5% (0.2% in some experiments), and that the launches of prefill cover at least 95% of the run time of the reader.
- The SM clock during a block cannot be read next to `spin`, which takes all warp slots.
- The rate of the colocated kernel alone is measured before the warm-up of the measured kernel, both here and in the version that produced the data. We have not tested whether this changes it.
- `data/gemm_selection_candidates.csv` was put together from 32 runs of the earlier version, one for each of the eight candidates on each of four SM counts. The present program lists all candidates in one run.
- The programs run single kernels in a loop, not an LLM server.
- `sm_confinement`, `l2_eviction`, `compute_only` and `bytes_in_flight` were measured on one node only.
- In `compute_only`, a typical launch of prefill is not slowed, but about one launch per block stalls for 0.65 ms. We do not know why.

## License

The code is under the MIT license (`LICENSE`), the tables in `data/` are under CC BY 4.0 (`data/LICENSE`).
