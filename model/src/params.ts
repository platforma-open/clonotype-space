import type { BlockParams } from "@platforma-open/milaboratories.clonotype-space.kind";
import { defaultBlockData } from "./dataModel";
import type { BlockData } from "./types";

/**
 * Projects block data onto the kind's params, for template export.
 *
 * `graphStateUMAP` and `alignmentModel` are view state and never cross the
 * boundary: they say how one result was being looked at, not how to produce it.
 * Both modes' fields go out as they stand; the off-mode ones are inert until
 * the mode is switched back, and dropping them would lose a configuration the
 * user actually set.
 */
export function templateParams(data: BlockData): BlockParams {
  return {
    inputAnchor: data.inputAnchor,
    filterRef: data.filterRef,
    embeddingRef: data.embeddingRef,

    inputMode: data.inputMode,
    sequencesRef: data.sequencesRef,
    sequenceType: data.sequenceType,
    umap_neighbors: data.umap_neighbors,
    umap_min_dist: data.umap_min_dist,

    sequenceLabels: data.sequenceLabels,
    selectedEmbeddingLabel: data.selectedEmbeddingLabel,

    directPerformanceSettings: data.directPerformanceSettings,
    cpu: data.cpu,
    mem: data.mem,
    requireGpu: data.requireGpu,
    gpuMemory: data.gpuMemory,

    customBlockLabel: data.customBlockLabel,
  };
}

/**
 * The inverse of `templateParams`: writes the params onto live data.
 *
 * `templateParams` emits every field of the contract, so each one is written
 * from the params, and a field absent from them takes its default rather than
 * keeping the current value. The view state the params leave out
 * (`graphStateUMAP`, `alignmentModel`) is kept.
 */
export function applyParams(data: BlockData, params: BlockParams): BlockData {
  const defaults = defaultBlockData();
  return {
    ...data,

    inputAnchor: params.inputAnchor,
    filterRef: params.filterRef,
    embeddingRef: params.embeddingRef,

    inputMode: params.inputMode ?? defaults.inputMode,
    sequencesRef: params.sequencesRef ?? defaults.sequencesRef,
    sequenceType: params.sequenceType ?? defaults.sequenceType,
    umap_neighbors: params.umap_neighbors ?? defaults.umap_neighbors,
    umap_min_dist: params.umap_min_dist ?? defaults.umap_min_dist,

    sequenceLabels: params.sequenceLabels ?? defaults.sequenceLabels,
    selectedEmbeddingLabel: params.selectedEmbeddingLabel ?? defaults.selectedEmbeddingLabel,

    directPerformanceSettings:
      params.directPerformanceSettings ?? defaults.directPerformanceSettings,
    cpu: params.cpu ?? defaults.cpu,
    mem: params.mem ?? defaults.mem,
    requireGpu: params.requireGpu ?? defaults.requireGpu,
    gpuMemory: params.gpuMemory,

    customBlockLabel: params.customBlockLabel ?? defaults.customBlockLabel,
  };
}
