# Local erasure and rematching for background pose recovery in point cloud registration

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/reproduction.md) · [Checkpoints](CHECKPOINTS.md) · [Third-party software](THIRD_PARTY.md)

Manuscript authors — Minghu Wu, Yiming Zhang, Juan Wang, Nan Zhao, Haina Song, and Liquan Guo

LER-PCR stands for local erasure and rematching for point cloud registration. An object can move between scans while the room stays fixed. This project estimates the source-to-reference transform of the static background. It checks an initial CAST pose against both full scans. If support is weak, it removes one source neighborhood at a time and runs up to six additional fits with the same weights. A replacement must recur across trials and improve support in multiple regions on both sides.


## Numerical checks for the manuscript

Use [the numerical archive](reproduction/README.md) for Tables 1–4 and S1–S6. The paired joint success test and the benchmark recall test are separate endpoints. The benchmark command reads the archived errors using the Python standard library. It reports the static indoor and HybridMatch rows of Table 4 and the separate analysis on translated inputs.

~~~sh
python tools/benchmark_recall.py
python -m pip install -r reproduction/requirements.txt
python reproduction/verify.py
python reproduction/replay.py > results.json
python reproduction/figures.py
~~~

To score new default runs, pass all JSONL shards from one method and one full cohort, for example python tools/benchmark_recall.py --cohort indoor outputs/recovery.jsonl. Use --cohort hybrid for the 4,000 HybridMatch inputs. The indoor cohort must contain all 21,035 indoor observations, including the original and deletion controls. Only static pairs and controlled translations enter the benchmark recall summary.

The numerical replay uses the recorded matcher outputs. See [CITATION.cff](CITATION.cff) for the project title and author order.


## Start on a CPU

Run from the repository root. The first two commands use only the Python standard library. The reference command recomputes metrics from archived per-input errors. It does not run a neural network.

```sh
python tools/check_files.py
python tools/protocol.py reference
python -m pip install -r requirements.txt
python tools/check_geometry.py
python tools/replay_case.py
python -m unittest discover -s tests
```

The geometry check uses synthetic clouds and a controlled matcher. The replay runs the actual selection rule on two saved proposals for input 18783. It selects trial 4, reducing translation error from **0.737 m to 0.031 m**. To recompute regional support from the original clouds, see the [example with data](docs/reproduction.md#replay-input-18783).

## Reference results

Each of 128 indoor pairs contributes one unmodified input, one deletion and one local translation. Success requires rotation error below 5° and translation error below 0.20 m.

| Method | Successes on the same 384 inputs |
| --- | ---: |
| GeoTransformer | 273 |
| Released CAST | 285 |
| Fine-tuned CAST, initial pose | 291 |
| Fine-tuned CAST with recovery | **293** |

The difference attributable to recovery with fixed weights is **two additional successes** on this subset. The full translation experiment uses a larger set. Averaging the paired change equally across eight scenes per dataset gives **+0.75 percentage points** on 3DMatch and **+0.34** on 3DLoMatch. [Metric definitions and record layout](benchmarks/README.md)

## Register a pair with CAST

Use the [Linux and CUDA setup](docs/reproduction.md#environment) and stage [the fine-tuned weights](CHECKPOINTS.md) at `weights/augmented_cast.pt`. The file `pair.npz` must contain the two arrays `src_points` and `ref_points`. Each is a finite float32 array with three columns, in metres.

```sh
python tools/check_files.py weights/augmented_cast.pt
python predict_translation_recovery.py --package . --input pair.npz --output pose.json --seed 11
```

Use a new output path. When `valid` is true, apply the 4 × 4 matrix `source_to_reference` to row vectors as `src @ R.T + t`. The JSON also records the initial pose, the number of distinct alternatives and any selected replacement.

## Reproduce an experiment

| Task | Entry point |
| --- | --- |
| Train on the three views of 240 parent pairs | [Training](docs/reproduction.md#training) |
| Generate a benchmark input without pose labels | [Input export](docs/reproduction.md#replay-input-18783) |
| Run the paired subset or all 25,035 observations | [Evaluation](docs/reproduction.md#evaluation) |
| Recompute summaries from a fresh run | [Scoring](docs/reproduction.md#scoring) |
| Vary the erasures, support rule or motion | [Controls](docs/reproduction.md#controls) |
| Build external comparison methods | [Adapters](comparators/README.md) |

The selection logic is in [erasure_recovery.py](erasure_recovery.py). Full-scan evidence is computed in [geometry_verification.py](geometry_verification.py) and [pose_support.py](pose_support.py).

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software and record the revision you used. The authors' original code is released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY.md) for CASTv2, KPConv and external methods. Download scans and third-party weights separately.
