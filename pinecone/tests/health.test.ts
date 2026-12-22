import { describe, expect, test } from "bun:test";
import { ragFailureKind } from "@absolutejs/rag/health";
import { createPineconeStore } from "../src/index";

type FakeIndex = Record<string, (...args: unknown[]) => Promise<unknown>>;

const notFound = (message: string) =>
  Object.assign(new Error(message), { name: "PineconeNotFoundError" });

const storeWith = (index: FakeIndex) =>
  createPineconeStore({
    // The store only calls the methods the fake has.
    client: index as unknown as NonNullable<
      Parameters<typeof createPineconeStore>[0]["client"]
    >,
    vector: { dimensions: 3, provider: "pinecone" },
  });

describe("pinecone store health", () => {
  test("a missing index is missing, not an unknown model or a deleted count", async () => {
    const store = storeWith({
      deleteMany: async () => {
        throw notFound("Index 'docs' not found");
      },
      fetch: async () => {
        throw notFound("Index 'docs' not found");
      },
    });
    const failed = await store
      .delete?.({ chunkIds: ["a"] })
      .catch((error: unknown) => error);
    expect(ragFailureKind(failed)).toBe("schema");
  });

  test("an empty namespace deletes nothing, and says so", async () => {
    const store = storeWith({
      deleteMany: async () => {
        throw notFound("Namespace not found");
      },
      fetch: async () => ({ records: {} }),
    });
    expect(await store.delete?.({ chunkIds: ["a", "b"] })).toBe(0);
  });

  test("the delete count is what existed, not what was asked for", async () => {
    const store = storeWith({
      deleteMany: async () => undefined,
      fetch: async () => ({ records: { a: {} } }),
    });
    expect(await store.delete?.({ chunkIds: ["a", "b"] })).toBe(1);
  });

  test("refused credentials say so", async () => {
    const store = storeWith({
      query: async () => {
        throw Object.assign(new Error("rejected"), {
          name: "PineconeAuthorizationError",
        });
      },
    });
    const failed = await store
      .query({ queryVector: [1, 0, 0], topK: 1 })
      .catch((error: unknown) => error);
    expect(ragFailureKind(failed)).toBe("credentials");
  });
});
