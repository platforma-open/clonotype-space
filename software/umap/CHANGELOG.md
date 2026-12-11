# @platforma-open/milaboratories.clonotype-space.umap

## 2.19.1

### Patch Changes

- 690d013: SDK upgrade: refreshed dependencies.

## 2.19.0

### Minor Changes

- 98ac6e6: Embedding mode: clonotypes with identical embeddings now always share one point in the UMAP. Identical vectors are collapsed before the UMAP fit and each distinct vector is placed once, its copies reusing its coordinates; before, copies processed in different batches could land far apart. Only byte-identical embeddings are merged. SDK upgrade.

## 2.18.1

### Patch Changes

- f83ff98: Fix python run env, SDK upgrade

## 2.18.0

### Minor Changes

- 73bbfdb: Speed up the CPU transform phase, and cap SVD dimensionality on large inputs

  The CPU pipeline transforms every sequence through the fitted models in chunks, and that phase
  dominates the runtime of a large run. Chunks are now spread across worker processes on
  fork-capable systems instead of being transformed one at a time — roughly 6x on 8 cores.
  umap-learn rebuilds its transform RNG on every call and keeps no state between calls, so a
  chunk's coordinates do not depend on which process handled it: parallel output is identical to
  sequential, byte for byte.

  Inputs above 1M unique sequences now keep fewer SVD components, because the nearest-neighbour
  query that dominates the transform grows with the reduced dimensionality:

      > 1M: 400    > 2M: 300    > 5M: 200    > 10M: 150    > 20M: 100

  Previously every input used up to 500. Fewer components retain less variance, so **UMAP
  coordinates for inputs above 1M will differ from earlier versions** — an existing project
  re-run on this version will not reproduce its previous layout. Inputs at or below 1M keep the
  500-component ceiling and are unaffected, as are the GPU pipeline and the embedding path, which
  size their own reduction.

## 2.17.1

### Patch Changes

- 409cf45: Fix PATH resulolution for python environment

## 2.17.0

### Minor Changes

- 075792e: Embedding mode: stream the embedding matrix instead of eager-loading it, so large inputs no longer OOM.

  The `--encoding embedding` path in `main.py` now streams the long-format parquet in fixed 4M-row batches
  rather than materializing the full N×D matrix. The CPU path collects a bounded, seeded fit sample
  (~`--max-sequences` vectors), fits PCA + UMAP on it, then re-streams to project every clonotype in
  batches, so its peak is bounded by the fit sample, independent of the clonotype count. The GPU path
  streams through cuML IncrementalPCA (partial_fit on ~100k-clonotype batches) so the raw N×D matrix
  never lives in VRAM; its footprint scales with the reduced N×k array and the fit-on-all UMAP, not N×D.

  The workflow passes the embedding length as `--dims` (from the `pl7.app/embedding/length` annotation),
  and the embedding RAM request is lowered to match the streamed footprint. The pre-PCA global vector
  dedup is dropped; the GPU path still collapses exact duplicates, but after PCA on the reduced vectors
  (the CPU path does not dedup). The fit sample is drawn over all clonotypes. These shift coordinates slightly versus prior
  builds (a memory fix — output already varies across backends and machines). PCA/UMAP parameters and
  sample sizes are unchanged. Sequence-feature mode is untouched.

## 2.16.0

### Minor Changes

- fcd3aa3: Request GPU explicitly via `exec.builder().gpuMemory(...)` instead of relying on the UMAP software's runtime CuPy/cuML probe. The block now ships a `gpu` tag, a "Require run on GPU" checkbox (default on), and a "GPU memory (GB)" number field that is left empty by default. When the field is empty and GPU is required, the workflow falls back to a `16 GiB` request — covers T4-class hardware and the dataset sizes most clonotype repertoires fall into (<1M unique sequences after dedup). `.gpuMemory()` is gated on `exec.hasGpu && requireGpu`, so the block still runs on backends without GPU support and falls back to the existing CPU code path. Unchecking the box forces the CPU path on any backend.

  The UMAP software now prints a banner-style `GPU STATUS:` log line at startup, definitive `>>> SVD/UMAP EXECUTED ON GPU|CPU` markers at the exact return site of each compute call, and a closing `COMPUTATION SUMMARY:` line — so users have a ground-truth record of which backend ran each stage.

## 2.15.0

### Minor Changes

- 7991214: Adapt block to embeddings

## 2.14.0

### Minor Changes

- dd55c8f: Positional k-mer encoder for short peptides

## 2.13.1

### Patch Changes

- 45681c5: Fix CPU SVD path computing the same TruncatedSVD twice when the 95% explained variance target is not reached within the component cap. The already-fit model is now reused via `transform()` instead of being re-fit via `fit_transform()`. Roughly halves runtime of the SVD step on inputs that hit the component cap (e.g. small datasets with high k-mer entropy).
- 52a2b3f: Refactor `software/umap/src/main.py` for readability without changing behavior:

  - Split the ~340-line `main()` into focused functions (`parse_args`, `validate_args`, `load_and_filter_input`, `run_gpu_pipeline`, `run_cpu_pipeline`, `write_outputs`).
  - Extract magic numbers (`RANDOM_STATE`, `SVD_TARGET_VARIANCE`, `SVD_MAX_COMPONENTS`, `UMAP_FIT_MAX_SAMPLE_SIZE`, `KMER_PARALLEL_THRESHOLD`) to module-level constants.
  - Replace the `_orig_print = print; def print(...)` shim with `print = functools.partial(print, flush=True)`.
  - Drop dead code (redundant `import os` inside `kmer_count_vectors`, redundant `(ImportError, Exception)` catches, dead UMAP backend choice check).
  - Surface previously-discarded `n_components_used` and `explained_var_sum` in the SVD completion log line.
  - Fix the skipped-clonotypes summary message hardcoding "amino acid" — now matches the configured alphabet.
  - Change `Error: Input file is empty`/`No non-empty sequences after filtering` (which exited 0) to `Warning: ...` to match the exit code.
  - Use `(arr).sum()` / `float(...)` on numpy arrays instead of Python `sum()`.
  - Update module and `compute_svd_embedding` docstrings; add a determinism note about CPU vs GPU SVD divergence.
  - Use `if backend in (...)` instead of `if backend == 'a' or backend == 'b'`.
  - Relax `umap_min_dist` validation upper bound (defer to umap-learn).

## 2.13.0

### Minor Changes

- 11dff2f: Improved performance on large datasets.

## 2.12.0

### Minor Changes

- b014947: Improved automatic detection and graceful handling of GPU availability

## 2.11.0

### Minor Changes

- 8b5acc7: fix scfv input, dependencies updates

## 2.10.0

### Minor Changes

- 45fcc5c: Allow to select feature for calculations

## 2.9.0

### Minor Changes

- 8f155eb: Fix possible hanging of python script

## 2.8.5

### Patch Changes

- 86cdd7d: Improve UMAP performance by using parallelization for kmer generation and gpu for svd

## 2.8.4

### Patch Changes

- 38d8642: Block metadata update

## 2.8.3

### Patch Changes

- a680286: Fix GPU usage

## 2.8.2

### Patch Changes

- ecb03c9: Install CUDA dependencies only in Linux

## 2.8.1

### Patch Changes

- 09d3ae6: Fix cuda error

## 2.8.0

### Minor Changes

- d2c5287: Use new python env with RAPIDS

## 2.7.6

### Patch Changes

- b5f75cb: technical release
- d7482f5: technical release
- afa2968: technical release
- b467126: technical release

## 2.7.5

### Patch Changes

- 8fca895: technical release

## 2.7.4

### Patch Changes

- 59192ec: Update python

## 2.7.3

### Patch Changes

- 27066d8: Full SDK update

## 2.7.2

### Patch Changes

- 22d11c3: Updated SDK.

## 2.7.1

### Patch Changes

- 611033a: Update used python package versions

## 2.7.0

### Minor Changes

- efcaca3: Add UMAP log to UI and fix UMAP error on insufficient clonotype sequences

## 2.6.0

### Minor Changes

- 7cd404b: Fix software issue

## 2.5.0

### Minor Changes

- a89c77d: try to update software

## 2.4.0

### Minor Changes

- 5142159: Updated to handle non valid aa sequences as input

## 2.3.0

### Minor Changes

- 009c475: Deal with empty inputs and implement batch system

## 2.2.4

### Patch Changes

- 280e8c4: [sdk/msa] seqlogo overlaps

## 2.2.3

### Patch Changes

- 888dd27: SDK Upgrade

## 2.2.2

### Patch Changes

- c25ef01: Update SDK

## 2.2.1

### Patch Changes

- 095aa9a: SDK update

## 2.2.0

### Minor Changes

- 934ea49: Improved parameter handling and dimension calculation.

## 2.1.0

### Minor Changes

- 2ef021c: Update umap script and plot defaults

## 2.0.1

### Patch Changes

- eaf8a85: Update scripts

## 2.0.0

### Major Changes

- 9d10697: MVB
