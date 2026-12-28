import { expect, test } from "bun:test";
import { createPostgresRAGStore } from "../src";
import { withTenantDatabase } from "./tenantDatabase";

const databaseUrl = process.env.RAG_POSTGRES_URL;

test.skipIf(!databaseUrl)(
  "an app that may not create schemas keeps its content in its own",
  () =>
    withTenantDatabase(databaseUrl!, async (sql, own) => {
      for (const schemaName of [null, own]) {
        const store = createPostgresRAGStore({
          dimensions: 3,
          indexType: "hnsw",
          schemaName,
          sql,
          tableName: "app_chunks",
        });
        await store.upsert({
          chunks: [
            { chunkId: "one", embedding: [1, 0, 0], text: "garden roses" },
            { chunkId: "two", embedding: [0, 1, 0], text: "winter boots" },
          ],
        });
        const [best] = await store.query({
          queryVector: [1, 0, 0],
          topK: 1,
        });
        expect(best?.chunkId).toBe("one");
        expect(await store.count?.()).toBe(2);
        await store.analyze?.();
        const status = store.getStatus?.();
        expect(status?.native).toMatchObject({ indexPresent: true });
        await store.clear?.();
      }
      await expect(
        createPostgresRAGStore({ dimensions: 3, sql }).query({
          queryVector: [1, 0, 0],
          topK: 1,
        }),
      ).rejects.toThrow("permission denied");
    }),
  30_000,
);
