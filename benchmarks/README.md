# Reference measurements

These small tables contain errors from archived runs. They allow a CPU to recompute the main counts and scene averages without access to the raw point clouds. They are kept separate from the inputs consumed by the model.

| File | Content |
| --- | --- |
| [recovery.csv](recovery.csv) | 25,035 observations, with errors for each fine-tuned initial pose and its selected pose |
| [comparisons.csv](comparisons.csv) | Six independent runs on the same 384 indoor inputs. SC2PCR, TEASER and the two MAC solvers share released CAST correspondences |
| [case-18783.json](case-18783.json) | Initial estimate and two distinct proposals with their geometric evidence. Erasure indices 3 and 4 correspond to trials 4 and 5 |

## Joining and scoring

Join the CSV field `id` to [the input manifest](../config/test_inputs.jsonl). The field `parent` alone cannot identify a row. One physical scan pair may appear under multiple conditions or seeds.

The suffixes `_rre_deg` and `_rte_m` give the rotation error in degrees and translation error in metres. Both comparisons use strict thresholds. A pair of blank cells denotes an invalid prediction and counts as a failure. The six invalid predictions in the external table are retained. The separate `official_RR` flag in raw evaluation logs uses an RMSE threshold and is not used for the counts here.

The [paired list](../config/paired-384.txt) selects 128 parent pairs from the main indoor run. The `baseline` columns refer to the fine-tuned initial pose. The `initial` columns in the external table refer to released CAST weights. A separate fixed candidate bank used for other ablations must be kept out of this comparison.

For the scene-weighted effect, keep the dynamic `local_motion_25` inputs only. On each input subtract initial success from final success, average within each scene, then average the eight scene values and multiply by 100. Round only the final value.

| Dataset | Observations | Rescued | Regressed | Equal-scene change |
| --- | ---: | ---: | ---: | ---: |
| 3DMatch | 2,558 | 28 | 3 | +0.75 pp |
| 3DLoMatch | 3,452 | 22 | 11 | +0.34 pp |

The full protocol contains 3,005 static indoor observations, 18,030 dynamic indoor observations and 4,000 HybridMatch observations. HybridMatch controls and animated cases are reported separately. The two CSVs omit poses, timings and point coordinates. They cover the primary comparison and scene effects. To obtain new predictions and timings, follow the [evaluation instructions](../docs/reproduction.md#evaluation).
