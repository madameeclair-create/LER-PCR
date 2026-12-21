# Reproducing the experiments

For the archived error tables, candidate replay and statistical figures, see the [numerical archive](../reproduction/README.md). Run python tools/benchmark_recall.py from the repository root for the benchmark criterion in Section 5.7. The standard protocol command reports joint success.


Run the commands from the repository root in a Linux shell. Use a new output directory for each protocol. The [reference measurements](../benchmarks/README.md) are sufficient for a CPU-only audit.

## Environment

For the CPU tools, use Python 3.10 or newer and `python -m pip install -r requirements.txt`. The checksum and summary tools use only the standard library.

For model training and inference, the archived experiments used Python 3.13.5, PyTorch 2.8.0 with CUDA 12.8, PyTorch3D 0.7.9, MinkowskiEngine 0.5.4, Open3D 0.20.0, NumPy 2.4.4 and SciPy 1.16.1. These describe the original environment. Wheel availability depends on your platform.

1. Install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) and the CUDA build tools appropriate to your GPU.
2. Install [PyTorch3D](https://github.com/facebookresearch/pytorch3d) and [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine) against that PyTorch build. The matcher uses CPU sparse voxel pooling inside a CUDA pipeline.
3. Install the remaining Python packages and check the setup.

```sh
python -m pip install -r requirements-gpu.txt
python -c "import torch, open3d, pytorch3d.ops, MinkowskiEngine, einops, matplotlib; assert torch.cuda.is_available()"
mkdir -p outputs weights
```

For a build restricted to the PyTorch3D operators used by CAST, provide a local PyTorch3D 0.7.9 checkout in `PYTORCH3D_SOURCE`. Use this alternative to the full PyTorch3D installation for the core matcher only. The launcher replaces the script invocation after `python`.

```sh
export OPS_BUILD="$PWD/build/ops"
python tools/build_ops.py --source "$PYTORCH3D_SOURCE" --build "$OPS_BUILD"
python tools/run_with_ops.py --source "$PYTORCH3D_SOURCE" --extension "$OPS_BUILD/_C.so" predict_translation_recovery.py --help
```

## Data and checkpoints

Prepare the preprocessed indoor fragments linked in [CASTv2, section 5](https://github.com/RenlangHuang/CASTv2#5-3dmatch-and-3dlomatch) and, for the extended evaluation, [HybridMatch](https://huggingface.co/datasets/dukeyu/HybridMatch). The hybrid root is optional for indoor runs. Set these variables to the directories containing the indicated splits.

```sh
export INDOOR_ROOT="$PWD/data/3dmatch"
export HYBRID_ROOT="$PWD/data/HybridMatch"
export POSE_WEIGHTS="$PWD/weights"
```

```text
$INDOOR_ROOT/
  train/<scene>/fragments/cloud_bin_<number>.ply
  test/<scene>/fragments/cloud_bin_<number>.ply

$HYBRID_ROOT/test/{sp,bp}/{high,low}/<pair_id>/
  src.npy
  ref.npy
  ref_wo_anim.npy
  relative_transform.npy
```

The indoor evaluation uses the supplied scene metadata and excludes consecutive fragment pairs. Keep scene and fragment names unchanged. Download the [required weights](../CHECKPOINTS.md) for your chosen task. Verify bundled metadata with `python tools/check_files.py` before using it. Use only trusted model and training metadata files.

## Replay input 18783

This example is a local translation in `sun3d-hotel_umd-maryland_hotel1`. It uses the 3DLoMatch pair of fragments 36 and 39. The benchmark exporter constructs exactly the perturbed input and omits pose labels from the NPZ.

```sh
python export_pair.py --indoor "$INDOOR_ROOT" --id 18783 --output outputs/case.npz
python tools/replay_case.py --pair outputs/case.npz
python predict_translation_recovery.py --package . --input outputs/case.npz --seed 1361 --output outputs/case-pose.json
```

The second command checks support for the archived proposals on both complete clouds. The third runs fresh inference. The archived example has 13,305 source points and 15,378 reference points. Trials 4 and 5 differ by 3.081° and 0.086 m. Rounding and native kernels can affect reruns.

## Training

Start from `weights/cast_initial.pth.tar`. The three views for each training parent are the original input, deletion of one quarter of the source points and local translation of that same quarter. The three losses are averaged for each update. The [training configuration](../config/training.json) fixes 240 parent indices from 60 scenes, the seed and the optimizer. Three epochs give 720 updates.

```sh
python tools/check_files.py weights/cast_initial.pth.tar
python cast_final.py train --data "$INDOOR_ROOT" --output outputs/retrained.pt
```

To use this new model, place it in a separate directory. Select the new directory only for the run that uses those weights. Keep the original initialization under `weights/`.

```sh
mkdir -p outputs/retrained
cp outputs/retrained.pt outputs/retrained/augmented_cast.pt
POSE_WEIGHTS="$PWD/outputs/retrained" python predict_translation_recovery.py --package . --input outputs/case.npz --seed 1361 --output outputs/retrained-pose.json
```

## Evaluation

For the paired subset, run both models on exactly the same IDs. Each recovery record already includes the same-weights initial estimate. The `initial` method loads the upstream checkpoint separately.

```sh
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --method recovery --input-ids config/paired-384.txt --output outputs/paired.jsonl
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --method initial --input-ids config/paired-384.txt --output outputs/released.jsonl
```

For an indoor-only run with 21,035 observations or a run with all 25,035 observations, choose one of the following pairs of commands.

```sh
python tools/protocol.py ids indoor outputs/indoor.txt
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --input-ids outputs/indoor.txt --output outputs/indoor.jsonl

python tools/protocol.py ids all outputs/all.txt
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --hybrid "$HYBRID_ROOT" --input-ids outputs/all.txt --output outputs/full.jsonl
```

The input-list writer refuses to overwrite a file. The benchmark runner appends records and supports resuming an interrupted run. Resume only with the same code, weights, data and arguments. Use one output file per method and run. Keep timing measurements with cached initial poses separate from full forward-pass timings.

## Scoring

Choose the command matching the completed run. For sharded runs, pass all disjoint JSONL shards after the group name. Only one method and one complete group may be combined.

```sh
python tools/protocol.py score paired outputs/paired.jsonl
python tools/protocol.py score paired outputs/released.jsonl
python tools/protocol.py score indoor outputs/indoor.jsonl
python tools/protocol.py score all outputs/full.jsonl
```

The scorer verifies the exact ID set, manifest fields and error thresholds. It rejects duplicate or missing rows and incompatible motion variants. It does not compare retrained predictions to a fixed target. For archived values run `python tools/protocol.py reference`.

## Controls

These examples use the 128 translated observations in the paired subset. The fixed candidate, alternative motion and budget experiments have different scoring protocols. Keep their outputs distinct from the primary comparison.

```sh
python tools/protocol.py ids moved outputs/moved.txt
python run_erasure_ablation.py --package . --indoor "$INDOOR_ROOT" --input-ids outputs/moved.txt --output outputs/budget.jsonl
python run_erasure_ablation.py --package . --indoor "$INDOOR_ROOT" --input-ids outputs/moved.txt --side-scoring --output outputs/side.jsonl
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --method random_erasure --input-ids outputs/moved.txt --output outputs/random.jsonl
python run_final_benchmark.py --package . --indoor "$INDOOR_ROOT" --motion-scenario rotate30 --input-ids outputs/moved.txt --output outputs/rotate30.jsonl
```

See `python run_final_benchmark.py --help` for translation distances, rotation scenarios and candidate logging. The [recovery settings](../config/recovery.json) document the fixed parameters. The runtime thresholds are defined in [erasure_recovery.py](../erasure_recovery.py) and [pose_support.py](../pose_support.py). Editing the JSON alone does not change inference.
