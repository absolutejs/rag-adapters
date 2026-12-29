import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { createSQLiteRAGStore } from "../src/createSQLiteRAGStore";
import { resolveAbsoluteSQLiteVec } from "../src/resolveAbsoluteSQLiteVec";
const first = { chunkId: "a", text: "apple fruit", embedding: [1, 0] };
const second = { chunkId: "b", text: "berry fruit", embedding: [0, 1] };
for (const native of [false, true]) {
  const run = test.skipIf(
    native && resolveAbsoluteSQLiteVec().status === "unsupported_platform",
  );
  const options = native
    ? { native: { mode: "vec0" as const, requireAvailable: true } }
    : {};
  run("cancel during embedding prevents writes, native=" + native, async () => {
    const db = new Database(":memory:");
    try {
      const controller = new AbortController();
      const store = createSQLiteRAGStore({
        ...options,
        db,
        dimensions: 2,
        mockEmbedding: async () => {
          controller.abort();
          return [0, 1];
        },
      });
      await expect(
        store.upsert({
          chunks: [first, { chunkId: "b", text: "berry" }],
          signal: controller.signal,
        }),
      ).rejects.toThrow();
      expect(await store.count!()).toBe(0);
    } finally {
      db.close();
    }
  });
  run("pre-aborted explicit vector batch, native=" + native, async () => {
    const db = new Database(":memory:");
    try {
      const store = createSQLiteRAGStore({ ...options, db, dimensions: 2 });
      await expect(
        store.upsert({ chunks: [first], signal: AbortSignal.abort() }),
      ).rejects.toThrow();
      expect(await store.count!()).toBe(0);
    } finally {
      db.close();
    }
  });
  for (const lexical of [true, false])
    run(
      "invalid limits, native=" + native + ", lexical=" + lexical,
      async () => {
        const db = new Database(":memory:");
        try {
          const store = createSQLiteRAGStore({ ...options, db, dimensions: 2 });
          await store.upsert({ chunks: [first, second] });
          const query = (topK: number) =>
            lexical
              ? store.queryLexical!({ query: "fruit", topK })
              : store.query({ queryVector: [1, 0], topK });
          for (const k of [-1, 0.5, NaN, Infinity])
            await expect(query(k)).rejects.toThrow("topK");
          expect(await query(0)).toEqual([]);
          expect((await query(1)).length).toBe(1);
        } finally {
          db.close();
        }
      },
    );
}
test("JSON upserts roll back when the second row cannot serialize", async () => {
  const db = new Database(":memory:");
  try {
    const store = createSQLiteRAGStore({ db, dimensions: 2 });
    await store.upsert({ chunks: [first] });
    const metadata: Record<string, unknown> = {};
    metadata.circular = metadata;
    await expect(
      store.upsert({
        chunks: [
          { ...first, text: "changed" },
          { ...second, metadata },
        ],
      }),
    ).rejects.toThrow();
    expect(
      (await store.query({ queryVector: [1, 0], topK: 1 }))[0]?.chunkText,
    ).toBe(first.text);
  } finally {
    db.close();
  }
});
