# Subagent 6 delivery: benchmark and visual parity evaluation

## Files added (owned path only)

| path | what |
|---|---|
| `scripts/bench_and_verify.py` | benchmark + parity harness for `build/vosr-native`: 512x512 tap parity against `build/test_ref/*.bin`, 2K and 4K speed / peak memory / visual comparisons, JSON report + markdown summary |
| `build/test_ref/benchmark_report.json` | generated report (79 KB, every individual run kept) |
| `~/works/artifacts/product-photo/filetto-attempt-10-vosr2-native/` | 4K native outputs and the 1:1 label crop (dir 0700, files 0600) |
| `build/bench/` | 2K native outputs, parity PNG and dump dirs (per-layer dumps are kept only for a failing checkpoint, `--keep-dumps` overrides; 9.6 MB after a passing run) |

Nothing under `src/`, `shaders/`, `tools/`, `scripts/export_vosr_weights.py`,
`scripts/eval_quant_quality.py` was touched; those are other lanes' files.

## Reproduce

```
PY=/Users/ffrappo/works/artifacts/imagineer/moss-baseline-20261020/tools/vosr-venv/bin/python
$PY scripts/bench_and_verify.py                 # full report, ~9.5 min
$PY scripts/bench_and_verify.py --only parity   # taps only, ~15 s
$PY scripts/bench_and_verify.py --only 2k
$PY scripts/bench_and_verify.py --only 4k
$PY scripts/bench_and_verify.py --self-test     # validate the metric code
$PY scripts/bench_and_verify.py --rerender      # rebuild only the markdown of an existing report
$PY scripts/bench_and_verify.py --dry-run       # print the planned commands
```

Exit code is 0 only when every executed check passes. Per-run timeout
`--timeout`, repetitions `--reps-2k` (default 5) / `--reps-4k` (default 3).

## What it measures

* **512 parity** (`--dump-dir`, `--noise-file build/test_ref/noise_z.bin`, `-u 1`,
  512x512 input rebuilt from the reference `lq_rgb.bin`): every tap gets
  rel-L2, max|d|, Pearson r, energy SNR, and for colour taps PSNR / SSIM (11x11
  Gaussian sigma 1.5) / CIEDE2000 mean+max. Both checkpoints (`w8a8`, `fp16`)
  are run, `--align nofix` is run as well and its PNG is required to equal
  `round(clip((vae_dec + 1) / 2) * 255)` exactly. Tolerances are not invented:
  each tap allows 3x the published PyTorch error of the same precision variant
  from `build/test_ref/quant_eval.json` (1e-6 for taps published as exact).
* **2K / 4K**: one cold run plus N warm runs per image, `/usr/bin/time -l` for
  peak RSS and process peak footprint, stage split from the binary's own
  `timings (ms)` line, output determinism across runs (SHA-256 of the PNG),
  image metrics against the PyTorch MPS output, low-band (sigma 2) metrics to
  separate structure/colour from noise-driven texture, and luma gradient energy
  vs a Lanczos upsample. The 4K labelled case writes the 1:1 label crop at
  `(800, 1200, 1850, 1550)` and re-verifies that this box reproduces
  `crop-label-nb10-vosr2.png` bit-exactly.
* **Build integrity**: binary and metallib digests are taken before and after
  the run; a rebuild in the middle fails the report because the timings would
  mix two builds.

## Measured (binary `67ae7358…`, metallib `d83b2378…`, W8A8 `cfb8aa97…`)

512 parity, `vae_dec_rgb` rel-L2 / PSNR / SSIM / dE2000 mean:

| variant | rel-L2 | PSNR | SSIM | dE2000 mean | worst tap |
|---|---|---|---|---|---|
| w8a8 | 9.55e-3 | 48.89 dB | 0.99816 | 0.107 | dino_layer17 2.32e-2 (tol 6.90e-2) |
| fp16 | 8.19e-4 | 70.23 dB | 0.99998 | 0.011 | dino_layer17 6.64e-4 (tol 3.91e-3) |

All 9 taps pass in both variants; `lq_rgb` and `noise_z` are bit-exact.

| case | cold total | warm pass (min of N) | PyTorch MPS | speedup | peak RSS |
|---|---|---|---|---|---|
| 2K dress | 7.28 s | 5.87 s (N=5) | 12.8 s | 2.18x | 2.72 GB |
| 2K flyer | 6.89 s | 6.21 s (N=5) | 12.8 s | 2.06x | 2.70 GB |
| 4K top-label-upright | 41.40 s | 22.73 s (N=3) | 46.5 s | 2.05x | 5.71 GB |
| 4K top-clean-upright | 25.06 s | 23.34 s (N=3) | 56.6 s | 2.42x | 5.68 GB |

The 4K labelled cold total (41.40 s) includes its weight load and happened while
other lanes were building; the warm passes are the comparable figures and every
individual run is in the JSON.

Visual similarity against the PyTorch MPS outputs (different noise stream, so
this is rendering agreement, not bit parity): 2K 37.8 / 39.4 dB, SSIM 0.991 /
0.975, dE2000 mean 0.75 / 0.52; 4K 42.3 / 44.7 dB, SSIM 0.988 / 0.990, dE2000
mean 0.56 / 0.49. Label crop vs the PyTorch crop: 37.4 dB, SSIM 0.983,
dE2000 mean 0.686. Detail energy vs Lanczos: 1.42x / 1.69x at 2K against the
PyTorch run's 1.39x / 1.65x, 1.24x / 1.02x at 4K.

## Findings handed to the owning lanes

1. `src/dinov2.cpp` gated `dino_input_448.bin` and `dino_layer17.bin` on the
   `VOSR_DUMP_DIR` environment variable while `src/pipeline.mm` uses
   `--dump-dir`; a plain `--dump-dir` run therefore left both taps missing.
   The harness now sets `VOSR_DUMP_DIR` as well, so the current build dumps all
   nine taps. The host lanes may want to read `VosrConfig::dump_dir` instead.
2. `tools/main.mm` prints the `timings (ms)` line on stdout, all other
   diagnostics on stderr. The harness parses both.
3. A rebuild during a run is now detected through the pre/post digests. It
   caught a real mid-run rebuild; that first pass also explained a spurious
   flyer result (detail energy 0.001887 instead of 0.002852, PSNR 20.1 dB
   instead of 39.4 dB) which disappeared on the stable build.
4. Peak memory of the 4K path is 5.6 GB RSS / 8.7 GB process footprint against
   18.1 GiB MPS driver memory for the PyTorch 2K run.

## Verified

* `--self-test`: CIEDE2000 matches all 23 Sharma 2005 test pairs within 5e-4;
  the separable Gaussian equals a 2-D outer-product convolution to 8e-16;
  separable SSIM equals the sliding-window definition from
  `scripts/eval_quant_quality.py` to 1e-16; the cv2 and numpy blur paths agree
  bit for bit.
* Full report run: exit 0, `verdict.ok = true`, `build_changed_during_run = false`,
  output determinism true for all four benchmark cases, all tap tolerances met,
  parity dumps dropped after the pass.
* `build/test_ref/benchmark_report.json` parses with
  `json.dump(..., allow_nan=False)`-safe values (non-finite numbers become null).
* No file outside `scripts/bench_and_verify.py` (plus the generated artifacts)
  was modified by this lane.

## Not tested

* An isolated, unloaded machine: these timings were taken while other lanes were
  building and running on the same M5 Max. Each figure is the minimum of the
  recorded repetitions and every raw run is in the JSON.
* `w4a8` weights: only `w8a8` and `fp16` checkpoints exist today.
