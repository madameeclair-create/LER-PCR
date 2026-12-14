# Comparison models

Run `python comparators/fetch_sources.py` from the repository root to populate the four pinned checkouts. The official sources and commits are also in `snapshot_inventory.json`. Use each project's installation instructions to build its dependencies for your Python, PyTorch and CUDA versions.

- **SC²-PCR** uses the Python checkout and released CAST correspondences.
- **MAC basic** needs python-igraph and the pybind11 helper built by `build_mac_helper.py`. The released equivalence check compares the accelerated clique selection with the reference traversal. The helper expects `deps/pybind11/include` and writes its extension under `deps/`.
- **MAC Linux** uses PCL, Eigen, OpenMP and igraph 0.10.6. Stage native dependencies under `native_deps/mac_linux/` as used by `build_mac_linux_adapter.py`; run that script to generate the executable and the build audit for the local paths.
- **TEASER++** uses its Python extension under `build/teaser/python/teaserpp_python/` and the status binding built by `build_teaser_status.py`. It expects pybind11 in the location above and Eigen under `native_deps/eigen/usr/include/eigen3/`.
- **GeoTransformer** uses the pinned indoor experiment, with its compiled extension under `frontend_lib/GeoTransformer/geotransformer/`. Point `GEOTRANSFORMER_WEIGHT` at the indoor checkpoint.
- **HybridReg** uses the HybridMatch experiment at commit `74bf05fab74e` in the [official repository](https://github.com/mapledky/HybridReg_PyTorch). Under `HYBRIDREG_RUNTIME` place the checkout in `hybridreg-release-src/` and the built extension in `hybridreg-extension/geotransformer/`. Apply `hybridreg-syntax.patch` with `git apply` from that checkout to correct the duplicated comma before `laplace_mask`. Set `HYBRIDREG_WEIGHT` to its official `best.pth.tar`.

Select a method via `run_final_benchmark.py --method`. The four shared-correspondence solvers use the CAST initialization. GeoTransformer and HybridReg use independent model weights. A compiled runtime with the same layout can be supplied using `CAST_BASELINE_RUNTIME` for the shared solvers and GeoTransformer.
