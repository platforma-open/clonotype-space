import { ML, awaitStableState, tplTest } from "@platforma-sdk/test";
import { deepStrictEqual } from "node:assert";

const key = {
  name: "pl7.app/vdj/clonotypeKey",
  type: "String",
  annotations: { "pl7.app/label": "Key" },
};
const dim = { name: "test/dim", type: "Int", annotations: { "pl7.app/label": "Dim" } };
const column = (name: string, valueType: string, ...axesSpec: (typeof key)[]) => ({
  kind: "PColumn",
  name,
  valueType,
  axesSpec,
});
const specs = {
  first: column("test/first", "String", key),
  second: column("test/second", "String", key),
  subset: { ...column("pl7.app/tag", "Int", key), annotations: { "pl7.app/isSubset": "true" } },
  embedding: {
    ...column("test/embedding", "Double", key, dim),
    annotations: { "pl7.app/label": "Value" },
  },
};

tplTest.skipIf(!process.env.PL_ADDRESS)(
  "sequence and embedding exports with and without a subset",
  { timeout: 360000 },
  async ({ helper, driverKit }) => {
    const result = await helper.renderTemplate(
      false,
      { type: "from-file", path: "../workflow/dist/tengo/tpl/test.export-input.test.plj.gz" },
      ["plain", "filtered", "single", "matrix", "restricted"],
      (tx) => {
        const data = (keyLength: number, values: Record<string, number | string>) => {
          const ref = tx.createStruct(
            { name: "PColumnData/Json", version: "1" },
            JSON.stringify({ keyLength, data: values }),
          );
          tx.lockInputs(ref);
          return ref;
        };
        return {
          specs: tx.createValue(ML.Pl.JsonObject, JSON.stringify(specs)),
          first: data(1, { '["a"]': "A", '["b"]': "B" }),
          second: data(1, { '["a"]': "X", '["c"]': "Y" }),
          subset: data(1, { '["b"]': 1, '["c"]': 1 }),
          embedding: data(2, { '["a",0]': 0.25, '["b",0]': 1.25, '["b",1]': 2.5 }),
        };
      },
    );
    const header = "clonotypeKey\tsequence_0\tsequence_1";
    const expected = {
      plain: [header, "a\tA\tX", 'b\tB\t""', 'c\t""\tY'],
      filtered: [header, "b\tB\t", "c\t\tY"],
      single: ["clonotypeKey\tsequence_0", "b\tB"],
      matrix: ["Key\tDim\tValue", "a\t0\t0.25", "b\t0\t1.25", "b\t1\t2.5"],
      restricted: ["Key\tDim\tValue", "b\t0\t1.25", "b\t1\t2.5"],
    };
    for (const output of Object.keys(expected) as (keyof typeof expected)[]) {
      const handle = await awaitStableState(
        result.computeOutput(output, (acc, ctx) =>
          acc ? driverKit.blobDriver.getOnDemandBlob(acc.persist(), ctx).handle : undefined,
        ),
        300000,
      );
      const tsv = (await driverKit.blobDriver.getContent(handle!)).toString().trimEnd();
      deepStrictEqual(tsv.split(/\r?\n/), expected[output], output);
    }
  },
);
