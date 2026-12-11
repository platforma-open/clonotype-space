import type { BlockParams } from "@platforma-open/milaboratories.clonotype-space.kind";
import { kind } from "@platforma-open/milaboratories.clonotype-space.kind";
import type { PlRef, SUniversalPColumnId } from "@platforma-sdk/model";
import { describe, expect, test } from "vitest";
import { blockDataModel } from "./dataModel";
import { applyParams, templateParams } from "./params";
import type { BlockData } from "./types";

const defaults = (): BlockData => blockDataModel.getDefaultData().data;

/** Params as the block receives them: across a JSON boundary, then through the kind's parser. */
const viaTransport = (params: BlockParams): BlockParams =>
  kind.parseInitializationParams(JSON.parse(JSON.stringify(params)));

const ref = (blockId: string, name: string): PlRef => ({ __isRef: true, blockId, name });

const sequenceId = (feature: string): SUniversalPColumnId =>
  JSON.stringify({
    axes: [{ anchor: "main", idx: 1 }],
    domain: { "pl7.app/alphabet": "aminoacid", "pl7.app/vdj/feature": feature },
    name: "pl7.app/vdj/sequence",
  }) as SUniversalPColumnId;

/** A block configured in sequence mode, with its plot and alignment looked at. */
function filled(): BlockData {
  return {
    customBlockLabel: "Heavy chains",
    inputAnchor: ref("upstream-block-1", "clonotypes"),
    filterRef: ref("upstream-block-2", "subset"),
    inputMode: "sequence-features",
    sequencesRef: [sequenceId("CDR3"), sequenceId("VDJRegion")],
    sequenceLabels: ["CDR3 aa", "VDJ region aa"],
    sequenceType: "aminoacid",
    embeddingRef: ref("upstream-block-3", "embedding"),
    selectedEmbeddingLabel: "Embedding",
    umap_neighbors: 30,
    umap_min_dist: 0.1,
    directPerformanceSettings: true,
    cpu: 16,
    mem: 128,
    requireGpu: true,
    gpuMemory: 24,
    graphStateUMAP: viewedGraph(),
    alignmentModel: viewedAlignment(),
  };
}

/** Another configuration: embedding mode, no filter, no GPU memory set. */
function other(): BlockData {
  return {
    ...defaults(),
    customBlockLabel: "",
    inputAnchor: ref("upstream-block-4", "clonotypes"),
    inputMode: "embedding",
    embeddingRef: ref("upstream-block-5", "embedding"),
    selectedEmbeddingLabel: "Protein embedding",
    umap_neighbors: 5,
    umap_min_dist: 0.9,
  };
}

function viewedGraph(): BlockData["graphStateUMAP"] {
  return {
    title: "Light chains",
    template: "dots",
    currentTab: null,
    zoomState: 150,
    layersSettings: { dots: { dotFill: "#5E5E5E" } },
  };
}

function viewedAlignment(): BlockData["alignmentModel"] {
  return {
    colorScheme: { type: "chemical-properties" },
    widgets: ["consensus", "seqLogo"],
    alignmentParams: { gpo: 5.5, gpe: 2, tgpe: 1 },
  };
}

/** The data model's `init` as it was when it still took params, kept to check the move. */
function previousInit(params?: BlockParams): BlockData {
  return {
    customBlockLabel: params?.customBlockLabel ?? "",
    inputAnchor: params?.inputAnchor,
    filterRef: params?.filterRef,
    inputMode: params?.inputMode ?? "sequence-features",
    sequencesRef: params?.sequencesRef ?? [],
    sequenceLabels: params?.sequenceLabels ?? [],
    sequenceType: params?.sequenceType ?? "aminoacid",
    embeddingRef: params?.embeddingRef,
    selectedEmbeddingLabel: params?.selectedEmbeddingLabel ?? "",
    umap_neighbors: params?.umap_neighbors ?? 15,
    umap_min_dist: params?.umap_min_dist ?? 0.5,
    directPerformanceSettings: params?.directPerformanceSettings ?? false,
    cpu: params?.cpu ?? 8,
    mem: params?.mem ?? 64,
    requireGpu: params?.requireGpu ?? false,
    gpuMemory: params?.gpuMemory,
    graphStateUMAP: defaults().graphStateUMAP,
    alignmentModel: {},
  };
}

const datas: Record<string, () => BlockData> = { defaults, filled, other };

const paramSets: Record<string, () => BlockParams> = {
  empty: () => ({}),
  "from filled": () => templateParams(filled()),
  "from other": () => templateParams(other()),
  partial: () => ({ inputAnchor: ref("upstream-block-6", "clonotypes"), umap_neighbors: 50 }),
};

describe("applyParams", () => {
  describe("puts params onto any data the same way it puts them onto the defaults", () => {
    for (const [dataName, data] of Object.entries(datas)) {
      for (const [paramsName, params] of Object.entries(paramSets)) {
        test(`${paramsName} params onto ${dataName} data`, () => {
          const p = viaTransport(params());
          expect(viaTransport(templateParams(applyParams(data(), p)))).toEqual(
            viaTransport(templateParams(applyParams(defaults(), p))),
          );
        });
      }
    }
  });

  describe("returns the data unchanged when given the data's own params", () => {
    for (const [dataName, data] of Object.entries(datas)) {
      test(`${dataName} data`, () => {
        const d = data();
        expect(applyParams(d, viaTransport(templateParams(d)))).toEqual(d);
      });
    }
  });

  test("builds from params what init built from them before", () => {
    for (const params of Object.values(paramSets)) {
      const p = viaTransport(params());
      expect(applyParams(defaults(), p)).toEqual(previousInit(p));
    }
  });

  test("keeps the plot and alignment state, which params do not describe", () => {
    const applied = applyParams(filled(), viaTransport(templateParams(other())));
    expect(applied.graphStateUMAP).toEqual(viewedGraph());
    expect(applied.alignmentModel).toEqual(viewedAlignment());
  });

  test("unsets a field absent from params instead of keeping it", () => {
    const applied = applyParams(filled(), viaTransport({ inputMode: "embedding" }));
    expect(applied.inputAnchor).toBeUndefined();
    expect(applied.filterRef).toBeUndefined();
    expect(applied.gpuMemory).toBeUndefined();
    expect(applied.sequencesRef).toEqual([]);
    expect(applied.cpu).toBe(defaults().cpu);
    expect(applied.customBlockLabel).toBe("");
  });
});
