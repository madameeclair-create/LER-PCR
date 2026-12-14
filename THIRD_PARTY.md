# Attribution

The top-level MIT license covers original registration, training and evaluation code. CASTv2 remains attributed to Renlang Huang in `cast/LICENSE`. The supplied indoor runtime includes the CASTv2 matcher, training criterion, indoor pair lists and a regional solver integration used by the shared-correspondence comparisons. The KPConv kernel-point routines retain their original author notice and the licenses under `licenses/`.

- [CASTv2](https://github.com/RenlangHuang/CASTv2) supplies the matcher, indoor configuration and training initialization.
- [KPConv](https://github.com/HuguesTHOMAS/KPConv) supplies kernel-point routines.
- External adapters target [SC²-PCR](https://github.com/ZhiChen902/SC2-PCR), [TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus), [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques), [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) and [HybridReg](https://github.com/mapledky/HybridReg_PyTorch). Upstream notices are retained in `licenses/`; frozen revisions for the first four are in `comparators/snapshot_inventory.json`.
- [3DMatch](https://3dmatch.cs.princeton.edu/) and [HybridMatch](https://huggingface.co/datasets/dukeyu/HybridMatch) supply benchmark data. Pair identifiers, scene names and poses in the included indoor metadata identify public benchmark examples.

The repository includes the indoor split metadata and the 15-point kernel layout used by the matcher. The kernel layout is a model component. Raw scene scans and third-party model weights are obtained separately from their providers. The project MIT license applies to the authors' original code. See the upstream notices above for dependencies. No license for data or model weights is implied by this file.
