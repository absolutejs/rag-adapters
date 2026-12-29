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

test("cancellation stops embedding and future upsert batches", async () => {
  const controller = new AbortController();
  const { signal } = controller;
  let calls = 0;
  const store = storeWith({
    upsert: async () => {
      calls++;
      controller.abort(new Error("stopped"));
    },
  });
  const chunks = Array.from({ length: 101 }, (_, i) => ({
    chunkId: String(i),
    text: "item",
    embedding: [1, 0, 0],
  }));
  await expect(store.upsert({ chunks, signal })).rejects.toThrow("stopped");
  expect(calls).toBe(1);
  await expect(store.upsert({ chunks, signal })).rejects.toThrow("stopped");
  await expect(store.embed({ text: "test", signal })).rejects.toThrow(
    "stopped",
  );
  expect(calls).toBe(1);
});

test("fallback embedding receives the signal and cancellation prevents writes", async () => {
  const controller = new AbortController();
  const { signal } = controller;
  let forwarded = false;
  let written = false;
  const store = createPineconeStore({
    client: {
      upsert: async () => {
        written = true;
      },
    } as unknown as NonNullable<
      Parameters<typeof createPineconeStore>[0]["client"]
    >,
    vector: { dimensions: 3, provider: "pinecone" },
    embedding: async (input) => {
      forwarded = input.signal === signal;
      controller.abort(new Error("stopped"));
      return [1, 0, 0];
    },
  });
  await expect(
    store.upsert({ chunks: [{ chunkId: "1", text: "item" }], signal }),
  ).rejects.toThrow("stopped");
  expect(forwarded).toBe(true);
  expect(written).toBe(false);
});

test("duplicate identifiers across fetch boundaries count and delete once", async () => {
  const fetched: string[] = [];
  const deleted: string[] = [];
  const store = storeWith({
    fetch: async (input) => {
      const { ids } = input as { ids: string[] };
      fetched.push(...ids);
      return { records: Object.fromEntries(ids.map((id) => [id, {}])) };
    },
    deleteMany: async (input) => {
      deleted.push(...(input as { ids: string[] }).ids);
    },
  });
  const chunkIds = [...Array.from({ length: 1000 }, (_, i) => String(i)), "0"];
  expect(await store.count!({ chunkIds })).toBe(1000);
  expect(fetched).toHaveLength(1000);
  expect(await store.delete!({ chunkIds })).toBe(1000);
  expect(deleted).toHaveLength(1000);
});
