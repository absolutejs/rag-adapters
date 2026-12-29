import { afterAll, describe, expect, test } from "bun:test";
import { createPostgresRAGStore } from "../src/createPostgresRAGStore";

const url = process.env.RAG_LEXICAL_TEST_URL;
const suite = url ? describe : describe.skip;
suite("Postgres store cancellation and limits", () => {
  const options = {
    connectionString: url,
    dimensions: 3,
    schemaName: "cancel_" + crypto.randomUUID().replaceAll("-", ""),
    indexType: "none" as const,
  };
  afterAll(async () => {
    const db = new Bun.SQL(url!);
    try {
      await db.unsafe(
        'drop schema if exists "' + options.schemaName + '" cascade',
      );
    } finally {
      await db.close();
    }
  });
  test("pre-aborted embedding never runs the callback", async () => {
    let calls = 0;
    const store = createPostgresRAGStore({
      ...options,
      mockEmbedding: async () => {
        calls++;
        return [1, 0, 0];
      },
    });
    try {
      await expect(
        store.embed({
          text: "sample",
          signal: AbortSignal.abort(Error("stop")),
        }),
      ).rejects.toThrow("stop");
      expect(calls).toBe(0);
    } finally {
      await store.close?.();
    }
  });
  test("cancellation while preparing embeddings prevents every insert", async () => {
    const controller = new AbortController();
    const store = createPostgresRAGStore({
      ...options,
      mockEmbedding: async () => {
        controller.abort(Error("stop"));
        return [1, 0, 0];
      },
    });
    try {
      await expect(
        store.upsert({
          chunks: [
            { chunkId: "1", text: "one", embedding: [1, 0, 0] },
            { chunkId: "2", text: "two" },
          ],
          signal: controller.signal,
        }),
      ).rejects.toThrow("stop");
      expect(await store.count!()).toBe(0);
    } finally {
      await store.close?.();
    }
  });
  for (const mode of ["vector", "portable", "native"] as const)
    test(mode + " rejects invalid topK", async () => {
      const store = createPostgresRAGStore({
        ...options,
        lexicalMode: mode === "portable" ? "portable" : "native",
      });
      const search = (topK: number) =>
        mode === "vector"
          ? store.query({ queryVector: [1, 0, 0], topK })
          : store.queryLexical!({ query: "one", topK });
      try {
        for (const k of [-1, 0.5, NaN, Infinity])
          await expect(search(k)).rejects.toThrow("topK");
        expect(await search(0)).toEqual([]);
      } finally {
        await store.close?.();
      }
    });
});
