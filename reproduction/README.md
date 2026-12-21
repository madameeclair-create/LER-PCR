# LER-PCR numerical archive

**Local erasure and rematching for background pose recovery in point cloud registration**

Minghu Wu, Yiming Zhang, Juan Wang, Nan Zhao, Haina Song and Liquan Guo

This archive supports numerical checks of the reported experiments from per-input records. It includes no raw scans, checkpoint binaries or complete pose trajectories. The frozen matcher and the inference pipeline are documented in the [source repository](https://github.com/madameeclair-create/LER-PCR). These records supplement the two benchmark CSVs in the source tree.

## Run on a CPU

Extract the archive, open a terminal in the directory containing this file and use Python 3.10 or later. The tested environment used Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8.

~~~sh
python -m pip install -r requirements.txt
python verify.py
python replay.py > results.json
python figures.py
~~~

The first script checks SHA-256 digests and compares recomputed results with reference_results.json. The second writes the numerical report to standard output. The last saves PDF and PNG versions of Fig. 3 and Figs. S1–S4 under plots/. The script uses Times New Roman if installed, otherwise DejaVu Serif. The other figures use scan geometry or illustrate the algorithm and are supplied separately. No inference or network access is required after dependency installation.

## Units and comparison design

Columns ending in _deg use degrees, _m meters and _s seconds. Joint success requires a rotation error strictly below 5 degrees and a translation error strictly below 0.20 m. Benchmark recall uses the separate error field ending in _rmse_m with a strict threshold of 0.20 m. Eqs. (11) and (12) define the indoor and HybridMatch errors. An empty error for a tested prediction denotes failure. Some fields are inapplicable, such as HybridReg on the indoor lists. Scene averages assign equal weight to all eight scenes. HybridMatch uses pooled pair counts.

The input ID joins data files. A parent pair may recur under multiple conditions, seeds and runs. The 18,030 dynamic rows represent 3,005 pairs, three conditions and two seeds. The 384 comparison inputs are 128 pairs under three conditions at seed 11. Do not treat the three conditions as independent pairs. The 3,005 static rows and 4,000 HybridMatch rows use distinct protocols. The 4,000 rows correspond to 2,000 animated inputs and their rigid controls.

## Records in data/

| File | Contents |
|---|---|
| main.csv | 25,035 inputs. The initial pose uses tuned CAST. Final denotes the pose after the recovery decision. The trigger incurs either zero or six extra matching passes. Replaced records the decision and covered records success anywhere in the retained pool, including the initial estimate. Native time and extra time add up to total time. |
| comparisons.csv | Six comparator outputs on 384 common inputs. In the comparator records, initial denotes released CAST. Join with main.csv by id for the tuned and final rows of Table 2. |
| bank_baselines.csv, candidates.csv | The Table 3 run. All 384 initial outcomes and 469 candidates on 188 inputs. Heldout_baseline gives the support of the initial pose. Agreement includes the trial itself. Witnesses is the smaller qualifying cell count across the two scans. Margin and full_margin use the trimmed and untrimmed gains. Only the trial error columns are used to label selected outcomes. |
| sides.csv | Another run for source-only, reference-only and bilateral verification. The spatial-18-6 column is bilateral. Swapped records replacement. |
| masks.csv, centers.csv | The Table S2 and Fig. 4 runs. Coverage is binary pose coverage. Moving_coverage is the fraction of moving points covered by the union of masks, and best_single is the largest single-mask fraction. |
| released.csv | Initial and final errors for recovery using the released weights on the 128 translated inputs in the separate mask experiment. |
| motion.csv, motion_external.csv | Motion series on the same 128 pairs. d30, d60 and d90 represent translations in centimeters. r15 and r30 represent rotations in degrees. Mixed denotes 30 degrees plus 60 cm. |
| training_summary.csv, competing_pose_summary.json | Historical training comparison and counts for the competing foreground pose. Only aggregate evidence is available here. |
| training.json, recovery.json, checkpoints.sha256 | Training parent indices, settings, selection configuration and expected model digests. The configuration seed labels the experimental design. Per-input inference seeds are stored in main.csv. |

The archived pool includes candidates above the usual support threshold. This allows replay with the trigger disabled. Recurrence was counted before export, so discarded poses cannot be reconstructed. Do not mix the initial and final estimates of different runs. Table S6 explains differences at inputs 17329 and 9843. The center and mask runs differ in pose coverage at input 20925. Thresholds were informed by exploratory trials on the same eight test scenes. The leave-one-scene-out calculation describes sensitivity of the recorded results.

## Reading reference_results.json

- T1 gives observation count, initial and final success percentages, change in percentage points, lower and upper 95% scene bootstrap bounds, recoveries and regressions. Each bootstrap draws eight scenes with replacement 10,000 times using seed 261126. The center coverage interval resamples scenes with seed 261125.
- T2 gives successful registrations on original, deleted, translated and all inputs. T3 gives total successes, net change, translated successes, replacements, recoveries and regressions. The T3 initial row is the no-replacement baseline.
- T4 gives initial and final benchmark recall percentages followed by HybridReg where tested. Separate counts give initial, final, recovered and regressed observations. Translated RR uses the same benchmark rule.
- S1 gives both successful, deletion only, translation only and both failed. S2 gives passes, coverage and final successes. S3/S4 give initial and final counts for tuned recovery or the comparator count. S5 gives failures, recoveries and conditional percentage. S6 gives initial and final counts on all inputs followed by initial and final counts on translated inputs.
- Replacements gives the subset size, number with smaller translation error, median translation and rotation reductions, and mean translation errors before and after replacement. Centers gives median union coverage, median best single-mask coverage, passes, pose coverage and final successes. Latency rows give the median and P95, with initial and total times in milliseconds.

Under 0.60 m local translation, 50 failures are recovered and 14 successes are lost across 6,010 observations. On the 384-input comparison, the same tuned matcher gives 291 successes initially and 293 with recovery. The separate candidate run starts at 290 and ends at 293.
