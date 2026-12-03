import { expect, test } from "bun:test";
import {
  PineconeEmbeddingResponseError,
  createPineconeInferenceEmbeddings as create,
  pineconeEmbeddingUsageTokens as usage,
  pineconeEmbeddingVectors as vectors,
  type PineconeInferenceClient,
} from "../src/inference";
type Response = Awaited<ReturnType<PineconeInferenceClient["embed"]>>;
const raw = () => ({ data: [{ values: [0, 1] }], usage: { totalTokens: 4 } });
const client = (value: unknown, requests: unknown[] = []) => ({
  embed: async (input: Parameters<PineconeInferenceClient["embed"]>[0]) => {
    requests.push(input);
    return value as Response;
  },
});
test("query/passage intent and truncation policy are explicit", async () => {
  const requests: unknown[] = [];
  const e = create({ client: client(raw(), requests), model: "m" });
  expect(await e.embed({ texts: ["query"], inputType: "query" })).toEqual({
    vectors: [[0, 1]],
    totalTokens: 4,
  });
  await e.request({
    texts: ["passage"],
    inputType: "passage",
    truncate: "END",
  });
  expect(requests).toEqual([
    {
      inputs: ["query"],
      model: "m",
      parameters: { inputType: "query", truncate: "NONE" },
    },
    {
      inputs: ["passage"],
      model: "m",
      parameters: { inputType: "passage", truncate: "END" },
    },
  ]);
});
test("retain usage before rejecting malformed vectors", async () => {
  const value = { data: [{ values: [NaN] }], usage: { totalTokens: 7 } };
  const retained: unknown[] = [];
  const e = create({
    client: client(value),
    model: "m",
    onResponse: async (r) => {
      retained.push(r);
    },
  });
  await expect(e.embed({ texts: ["x"], inputType: "passage" })).rejects.toThrow(
    "invalid embedding",
  );
  expect(retained).toEqual([value]);
  expect(usage(value)).toBe(7);
});
test("missing usage remains unknown, zero is valid, no coercion", async () => {
  const value = { data: [{ values: [1, 2] }] };
  const retained: unknown[] = [];
  const e = create({
    client: client(value),
    model: "m",
    onResponse: async (r) => {
      retained.push(r);
    },
  });
  await expect(e.embed({ texts: ["x"], inputType: "query" })).rejects.toThrow(
    "valid usage",
  );
  expect(retained).toEqual([value]);
  expect(usage({ usage: { total_tokens: 0 } })).toBe(0);
  for (const total of [-1, NaN, 1.5, "2"])
    expect(() => usage({ usage: { totalTokens: total } })).toThrow();
});
test("provider and retention failures are not retried", async () => {
  let calls = 0;
  const error = Error("unknown outcome");
  const e = create({
    model: "m",
    client: {
      embed: async () => {
        calls++;
        throw error;
      },
    },
  });
  await expect(e.request({ texts: ["x"], inputType: "query" })).rejects.toBe(
    error,
  );
  expect(calls).toBe(1);
  const requests: unknown[] = [];
  const other = create({
    model: "m",
    client: client(raw(), requests),
    onResponse: async () => {
      throw Error("retention failed");
    },
  });
  await expect(
    other.embed({ texts: ["x"], inputType: "query" }),
  ).rejects.toThrow("retention failed");
  expect(requests).toHaveLength(1);
});
test("invalid batches fail before provider; count/dimensions cannot silently drift", async () => {
  const requests: unknown[] = [];
  const e = create({
    model: "m",
    client: client(raw(), requests),
    maxBatchSize: 1,
  });
  for (const texts of [[], [""], ["x", "y"]])
    await expect(e.request({ texts, inputType: "query" })).rejects.toThrow();
  expect(requests).toHaveLength(0);
  expect(() =>
    vectors({ data: [{ values: [1] }, { values: [1, 2] }] }, 2),
  ).toThrow("dimensions");
  expect(() => vectors(raw(), 2)).toThrow("count");
});

test("validation errors retain complete provider response without requiring a callback", async () => {
  const value = { data: [{ values: [NaN] }], usage: { totalTokens: 7 } };
  const e = create({ client: client(value), model: "m" });
  try {
    await e.embed({ texts: ["x"], inputType: "passage" });
    throw Error("Expected validation failure");
  } catch (error) {
    expect(error).toBeInstanceOf(PineconeEmbeddingResponseError);
    if (error instanceof PineconeEmbeddingResponseError) {
      expect(error.response).toBe(value);
      expect(error.code).toBe("invalid_vectors");
    }
  }
});
