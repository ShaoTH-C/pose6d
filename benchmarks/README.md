# Reproducing the pose experiments

## Camera sweep

Run from the repository root after installing pose6d. The angle list below reproduces the two panels in the [main figure](../docs/results.svg).

```sh
python benchmarks/spread.py --draws 64 0 5 15 30 60 90 180
```

For each angle the generator starts from the seed pair `(0, round(10 * angle))`. Each draw samples a world pose and a plane of camera motion. Ten cameras at 750 mm point at the same origin along an arc in that plane. Their extrinsics are exact. The default experiment adds independent pose noise with standard deviations of 4 mm across each ray, 2% of range along it and 3° in rotation. Pass `--common 0.02` to inject an additional 2% shared range bias.

The script compares the newest observation, the mean of the measured world translations and two calls to `fuse` with a 3% scale prior. The error is the absolute projection of the world translation error onto the last camera's true viewing direction. Each ratio divides two medians. The 95% intervals use the 2.5 and 97.5 percentiles of 500 paired bootstrap resamples of the windows within an angle.

## Inputs for BOP evaluation

The dataset results in the [README](../README.md) use previously published BOP pose submissions. Supply the datasets, the result CSVs and a separate checkout of `bop_toolkit` under a writable directory `DIR`. Obtain them from their respective publishers under the applicable terms. Use the BOP test splits with scene metadata, depth images, models, model metadata and BOP'19 targets.

```text
DIR/
  bop_toolkit/
  lmo/
    models/
    models_eval/
    test/000002/
    test_targets_bop19.json
  tless/
    models_eval/
    test_primesense/000001/  ...  000020/
    test_targets_bop19.json
  subs/
    cdpnv2-pbr_lmo-test.csv
    gdrnpp-smodel_lmo-test.csv
    cdpnv2_tless-test.csv
    gdrnpp_tless-test.csv
```

| CSV stem | BOP submission | Estimator |
|---|---:|---|
| `cdpnv2-pbr_lmo-test` | 1351 | CDPNv2 |
| `gdrnpp-smodel_lmo-test` | 3095 | GDRNPP, shared model |
| `cdpnv2_tless-test` | 1318 | CDPNv2 |
| `gdrnpp_tless-test` | 2654 | GDRNPP, one model per object |

Use a toolkit environment with NumPy 1.x, the toolkit dependencies and the pose6d core dependencies. The historical run used toolkit revision `de5451f`. The evaluator uses the toolkit's scoring scripts and a local CPU depth rasterizer. In the commands below replace `BOP_PYTHON` with that interpreter. Use a fresh results directory when changing inputs or code. Intermediate files contain Python pickles, so resume only runs you generated yourself.

## LM-O

```sh
python benchmarks/fusion.py --data DIR --method cdpnv2
python benchmarks/score_bop.py DIR/subs/cdpnv2-pbr_lmo-test.csv --data DIR --bop-python BOP_PYTHON
python benchmarks/score_bop.py DIR/results/cdpnv2-default10_lmo-test.csv --data DIR --bop-python BOP_PYTHON
python benchmarks/fusion.py --data DIR --method cdpnv2
```

Repeat for `gdrnpp`, using the input stem listed above. The last command reads back available scores. `DIR/results/fusion` holds summaries and fitted constants. Keep the default and fitted rows separate. For the fitted coverage comparison, the script learns the noise model on other camera tracks. For the motion perturbation experiment it adds 1 mm and 0.2° camera noise. The median translation error then rises from 8.4 to 10.9 mm for CDPNv2 and from 7.4 to 9.6 mm for GDRNPP.

## T-LESS

Start with the LM-O inputs for the same estimator. The transfer file is required for the separate calibration comparison. It does not alter the default fused rows. Run the scoring commands in a POSIX shell from the repository root or set `PYTHONPATH` to that directory for the toolkit interpreter.

```sh
python benchmarks/transfer_constants.py --data DIR --method cdpnv2
python benchmarks/tless.py --data DIR --method cdpnv2
PYTHONPATH=. BOP_PYTHON benchmarks/score_pieces.py DIR/subs/cdpnv2_tless-test.csv --data DIR --out DIR/results/tless/cdpnv2.scores.json
PYTHONPATH=. BOP_PYTHON benchmarks/score_pieces.py DIR/results/tless/cdpnv2-default10_tless-test.csv --data DIR --out DIR/results/tless/cdpnv2-default10.scores.json
python benchmarks/tless.py --data DIR --method cdpnv2
```

Repeat for `gdrnpp`. Both the fusion and scoring scripts save partial work by scene. If a script reports unfinished scenes, repeat that command until the output is complete. Additional CSV labels include `default3`, `mean10` and `nearest10`. Score each under its matching stem to add it to the summary.

For each object ID in a frame, keep the highest-scoring estimates up to the target instance count. Associate them to existing instances by world-space distance within one object diameter, closest pairs first. Each instance accepts one observation per image. An unmatched observation opens a track. Continuous symmetries use 5° steps. Allowing multiple observations to join one track within an image (`nearest10`) lowered ten-frame AR from 0.564 to 0.553 for CDPNv2 and from 0.929 to 0.888 for GDRNPP.

The paired median translation changes for ten-frame fusion relative to a single frame were −23.6 mm for CDPNv2 and −6.1 mm for GDRNPP. The respective 95% bootstrap intervals over object–scene sequences were [−25.6, −20.3] and [−6.9, −5.3] mm. For CDPNv2 on continuously symmetric objects alone, the interval reached zero [−27.62, +0.07] mm.
