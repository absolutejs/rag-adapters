import { resolveAbsoluteSQLiteVec } from "../src/resolveAbsoluteSQLiteVec";
import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { createSQLiteRAGStore } from "../src/createSQLiteRAGStore";

test.skipIf(resolveAbsoluteSQLiteVec().status === "unsupported_platform")(
  "vec0 preserves nullable fields, filters before KNN and commits both stores together",
  async () => {
    const db = new Database(":memory:");
    try {
      const store = createSQLiteRAGStore({
        db,
        dimensions: 2,
        native: { mode: "vec0", requireAvailable: true },
      });
      const query = { queryVector: [1, 0], topK: 1, candidateLimit: 1 };
      const first = { chunkId: "a", text: "first", embedding: [1, 0] };
      await store.upsert({
        chunks: [
          first,
          {
            chunkId: "b",
            text: "second",
            embedding: [0, 1],
            title: "",
            source: "",
            metadata: { tenant: "t" },
          },
        ],
      });
      expect(await store.count?.()).toBe(2);
      const hits = await store.query(query);
      expect(hits[0]?.chunkId).toBe("a");
      expect(hits[0]?.source).toBeUndefined();
      expect(hits[0]?.title).toBeUndefined();
      expect(hits[0]?.metadata).toBeUndefined();
      const filtered = await store.query({ ...query, filter: { tenant: "t" } });
      expect(filtered[0]).toMatchObject({
        chunkId: "b",
        title: "",
        source: "",
      });
      await expect(
        store.upsert({
          chunks: [
            { ...first, text: "changed" },
            { ...first, chunkId: "c", embedding: [1, 0, 0] },
          ],
        }),
      ).rejects.toThrow();
      expect(await store.count?.()).toBe(2);
      expect((await store.query(query))[0]?.chunkText).toBe("first");
      expect(await store.delete?.({ filter: { tenant: "t" } })).toBe(1);
      await store.upsert({
        chunks: [
          { ...first, text: "replacement" },
          { ...first, text: "last" },
        ],
      });
      expect(
        (await store.query({ ...query, topK: 4 })).map((hit) => hit.chunkText),
      ).toEqual(["last"]);
      await store.clear?.();
      expect(await store.count?.()).toBe(0);
      expect(await store.query(query)).toEqual([]);
    } finally {
      db.close();
    }
  },
);

test.skipIf(resolveAbsoluteSQLiteVec().status === "unsupported_platform")(
  "imports old native rows once and reconciles offline updates and deletions",
  async () => {
    const db = new Database(":memory:");
    const options = {
      db,
      dimensions: 2,
      native: { mode: "vec0" as const, requireAvailable: true },
    };
    try {
      db.loadExtension(resolveAbsoluteSQLiteVec().libraryPath!);
      db.exec(`CREATE VIRTUAL TABLE rag_chunks_vec0 USING vec0(chunk_id TEXT,embedding float[2] distance_metric=cosine,+chunk_text TEXT,title TEXT,source TEXT,metadata TEXT);
    INSERT INTO rag_chunks_vec0(chunk_id,embedding,chunk_text,title,source,metadata) VALUES ('legacy',vec_f32('[1,0]'),'old','Title','source','{}')`);
      const store = createSQLiteRAGStore(options);
      expect(await store.count?.()).toBe(1);
      const q = { queryVector: [1, 0], topK: 1 };
      expect((await store.query(q))[0]?.title).toBe("Title");
      const offline = createSQLiteRAGStore({ db, dimensions: 2 });
      await offline.delete?.({ chunkIds: ["legacy"] });
      await offline.upsert({
        chunks: [{ chunkId: "new", text: "new", embedding: [1, 0] }],
      });
      const resumed = createSQLiteRAGStore(options);
      expect(await resumed.count?.()).toBe(1);
      expect((await resumed.query(q))[0]?.chunkId).toBe("new");
    } finally {
      db.close();
    }
  },
);
