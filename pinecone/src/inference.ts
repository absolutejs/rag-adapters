import type { Pinecone } from "@pinecone-database/pinecone";
export type PineconeInferenceClient = Pick<Pinecone["inference"], "embed">;
export type PineconeEmbeddingInput = {
  texts: string[];
  inputType: "passage" | "query";
  truncate?: "NONE" | "END" | "START";
};
/** The complete returned payload remains recoverable even when validation or retention fails. */
export class PineconeEmbeddingResponseError extends Error {
  readonly name = "PineconeEmbeddingResponseError";
  constructor(
    message: string,
    readonly code: "invalid_usage" | "invalid_vectors" | "retention_failed",
    readonly response: unknown,
    options?: ErrorOptions,
  ) {
    super(message, options);
  }
}
const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
/** Missing usage is unknown, never an estimated debit or zero. */
export const pineconeEmbeddingUsageTokens = (response: unknown): number => {
  const usage = record(response) ? response.usage : undefined;
  const total = record(usage)
    ? (usage.totalTokens ?? usage.total_tokens)
    : undefined;
  if (typeof total !== "number" || !Number.isSafeInteger(total) || total < 0)
    throw new PineconeEmbeddingResponseError(
      "Embedding response omitted valid usage; reconciliation required",
      "invalid_usage",
      response,
    );
  return total;
};
export const pineconeEmbeddingVectors = (
  response: unknown,
  expected: number,
): number[][] => {
  if (!Number.isSafeInteger(expected) || expected < 1)
    throw Error("Expected embedding count must be positive");
  if (
    !record(response) ||
    !Array.isArray(response.data) ||
    response.data.length !== expected
  )
    throw new PineconeEmbeddingResponseError(
      "Pinecone inference returned an unexpected embedding count",
      "invalid_vectors",
      response,
    );
  let dimensions: number | undefined;
  return response.data.map((entry) => {
    const values = record(entry) ? entry.values : undefined;
    if (
      !Array.isArray(values) ||
      !values.length ||
      !values.every(
        (v): v is number => typeof v === "number" && Number.isFinite(v),
      )
    )
      throw new PineconeEmbeddingResponseError(
        "Pinecone inference returned an invalid embedding",
        "invalid_vectors",
        response,
      );
    if (dimensions !== undefined && dimensions !== values.length)
      throw new PineconeEmbeddingResponseError(
        "Pinecone inference returned inconsistent embedding dimensions",
        "invalid_vectors",
        response,
      );
    dimensions = values.length;
    return [...values];
  });
};
/** Single funded batch; no automatic retries, hidden batching, credentials or billing policy. */
export const createPineconeInferenceEmbeddings = (options: {
  client: PineconeInferenceClient;
  model: string;
  maxBatchSize?: number;
  /** Retain the complete response before validation, including usage on malformed vectors. */
  onResponse?: (
    response: Awaited<ReturnType<PineconeInferenceClient["embed"]>>,
    input: PineconeEmbeddingInput,
  ) => Promise<void>;
}) => {
  const limit = options.maxBatchSize ?? 90;
  if (!options.model.trim() || !Number.isSafeInteger(limit) || limit < 1)
    throw Error("Invalid Pinecone inference configuration");
  const request = async (input: PineconeEmbeddingInput) => {
    if (
      !Array.isArray(input.texts) ||
      !input.texts.length ||
      input.texts.length > limit ||
      input.texts.some((text) => typeof text !== "string" || !text.trim())
    )
      throw Error("Invalid Pinecone inference batch");
    if (input.inputType !== "query" && input.inputType !== "passage")
      throw Error("Pinecone inference requires query or passage input type");
    if (
      input.truncate !== undefined &&
      !["NONE", "END", "START"].includes(input.truncate)
    )
      throw Error("Invalid Pinecone inference truncation policy");
    const response = await options.client.embed({
      model: options.model,
      inputs: [...input.texts],
      parameters: {
        inputType: input.inputType,
        truncate: input.truncate ?? "NONE",
      },
    });
    try {
      await options.onResponse?.(response, input);
    } catch (cause) {
      throw new PineconeEmbeddingResponseError(
        "Pinecone embedding response retention failed",
        "retention_failed",
        response,
        { cause },
      );
    }
    return response;
  };
  return {
    request,
    embed: async (input: PineconeEmbeddingInput) => {
      const response = await request(input);
      return {
        vectors: pineconeEmbeddingVectors(response, input.texts.length),
        totalTokens: pineconeEmbeddingUsageTokens(response),
      };
    },
  };
};
