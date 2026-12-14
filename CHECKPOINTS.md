# Model files

The source archive contains no checkpoints. The CPU examples and the archived scores run without them. The default model directory for CAST is `weights/` in this repository. Set `POSE_WEIGHTS` to use another directory.

| Task | File | Source |
| --- | --- | --- |
| Background recovery and the same-weights comparison | `augmented_cast.pt` | Fine-tuned model distributed separately from the source tree. See the release assets for the revision you use. |
| Training, original CAST and shared-correspondence comparisons | `cast_initial.pth.tar` | [CASTv2 release v1.0.0](https://github.com/RenlangHuang/CASTv2/releases/tag/v1.0.0) |
| Independent GeoTransformer comparison | `geotransformer.pth.tar` | [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) |
| Independent HybridReg comparison | `best.pth.tar` | [HybridReg](https://github.com/mapledky/HybridReg_PyTorch) |

## Fine-tuned model

If you have the authors' `augmented_cast.pt` file, copy it into `weights/` and check it before inference. If the asset is unavailable, follow the [training instructions](docs/reproduction.md#training) to create a new model. Retrained models can differ from the archived checkpoint.

```sh
mkdir -p weights
python tools/check_files.py weights/augmented_cast.pt
```

## Initialization

Download [ckpt.zip](https://github.com/RenlangHuang/CASTv2/releases/download/v1.0.0/ckpt.zip) from the CASTv2 authors. From the extracted archive, copy the indoor model as follows.

```sh
mkdir -p weights
cp ckpt/3dmatch/cast-epoch-08-7500.pth.tar weights/cast_initial.pth.tar
python tools/check_files.py weights/cast_initial.pth.tar
```

The file is identical to the CAST initialization used here. No conversion is needed.

## External methods

Use `GEOTRANSFORMER_WEIGHT` and `HYBRIDREG_WEIGHT` for the two independent model paths. Their required sources and build directories are listed in [comparators](comparators/README.md).

All four expected SHA-256 values are recorded in [config/checkpoints.sha256](config/checkpoints.sha256). The checker reads the files as bytes and accepts either the upstream or local name for the CAST initialization. It checks the authors' archived files only. Do not expect a matching hash for an independently trained model.
