import { describe, expect, test } from "bun:test";
import { createPostgresRAGStore } from "../src/createPostgresRAGStore";

const url = process.env.RAG_LEXICAL_TEST_URL;
const suite = url ? describe : describe.skip;

suite("postgres store health", () => {
  test("a schema setup that failed once is tried again, not kept", async () => {
    const db = new Bun.SQL(url!);
    const schema = `health_${Date.now()}`;
    let failures = 1;
    const flaky = new Proxy(db, {
      get: (target, property) => {
        const value = Reflect.get(target, property, target);
        if (property !== "unsafe" || typeof value !== "function") return value;
        return (text: string, ...rest: unknown[]) => {
          if (failures > 0) {
            failures -= 1;
            return Promise.reject(
              Object.assign(new Error("Connection closed"), {
                code: "ERR_POSTGRES_CONNECTION_CLOSED",
              }),
            );
          }
          return Reflect.apply(value, target, [text, ...rest]);
        };
      },
    });
    const store = createPostgresRAGStore({
      sql: flaky,
      schemaName: schema,
      dimensions: 3,
      indexType: "none",
    });
    const chunk = { chunkId: "a", text: "x", embedding: [1, 0, 0] };
    await expect(store.upsert({ chunks: [chunk] })).rejects.toThrow();
    await store.upsert({ chunks: [chunk] });
    expect(await store.count?.()).toBe(1);
    await db.unsafe(`drop schema if exists "${schema}" cascade`);
    await db.close();
  });
});
