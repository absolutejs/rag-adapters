# @absolutejs/rag-pinecone

Pinecone vector-store adapter for [`@absolutejs/rag`](https://github.com/absolutejs/rag).
Treats Pinecone as the backend boundary: server-side filtering, native vector search,
and explicit opt-in index provisioning helpers.

## Install

```bash
bun add @absolutejs/rag @absolutejs/rag-pinecone @pinecone-database/pinecone
```

## Usage

```ts
import { createPineconeRAG } from '@absolutejs/rag-pinecone';

const rag = createPineconeRAG({
	apiKey: process.env.PINECONE_API_KEY,
	indexName: 'absolute-rag-demo',
	namespace: 'production',
	vector: {
		provider: 'pinecone',
		dimensions: 1536,
		distanceMetric: 'cosine'
	}
});

await rag.store.upsert({
	chunks: [
		{
			chunkId: 'doc-1#0',
			text: 'Pinecone stores vectors with attached metadata.',
			title: 'Pinecone overview',
			source: 'https://docs.pinecone.io',
			metadata: { tags: ['vector', 'managed'] }
		}
	]
});

const hits = await rag.collection.search({ query: 'vector database', topK: 4 });
```

### Index provisioning

The Pinecone index is **not** auto-provisioned at runtime. For explicit, opt-in
provisioning use the exported helpers:

```ts
import {
	describePineconeIndex,
	ensurePineconeIndex
} from '@absolutejs/rag-pinecone';

await ensurePineconeIndex({
	apiKey: process.env.PINECONE_API_KEY,
	indexName: 'absolute-rag-demo',
	dimensions: 1536,
	metric: 'cosine',
	waitUntilReady: true
});
```

## Health and limits

- Requests from the client this package builds time out after
  `requestTimeoutMs` (default 30 seconds). An injected `client` keeps its own
  settings.
- Pinecone's errors are labelled for `@absolutejs/rag/health`:
  - `PineconeAuthorizationError` reads as refused credentials;
  - an unavailable or failing service reads as unreachable;
  - a missing index reads as missing, so `rag_store` fails at once instead of
    reporting an unknown model.
- Only a missing namespace (nothing was ever written there) counts as an empty
  delete.
- `delete({ chunkIds })` returns how many of those records existed, counted
  before the delete, because Pinecone doesn't report it.
- Pinecone has no filtered count, so `count({ filter })` and
  `delete({ filter })` report at most 10,000.

## License

Apache License 2.0. See [LICENSE](./LICENSE).


## Pinecone Inference

`createPineconeInferenceEmbeddings({ client, model, maxBatchSize?, onResponse? })`
accepts a Pinecone SDK inference client. `embed({ texts, inputType, truncate? })`
returns vectors and actual token usage; `inputType` must be `query` or `passage`.
Truncation defaults to `NONE`; select a provider truncation policy explicitly when
appropriate. The adapter never slices text, retries a request, or silently splits
a funded batch into additional calls.

The optional `onResponse` hook runs before vector/usage validation so the host can
retain the complete provider result and account for a malformed response. The
`request` method returns that complete result for hosts which must durably
checkpoint and settle before interpreting it. Exported
`pineconeEmbeddingUsageTokens` and `pineconeEmbeddingVectors` perform the same
strict normalization. Missing usage stays unknown; it is never coerced to zero or
an estimated debit. Keep payer authorization, reservation limits, provider error
reconciliation and application pricing in the host.

Validation and retention failures throw `PineconeEmbeddingResponseError`, which retains the complete provider response and a stable error code. A failed retention callback also preserves its original cause; no retry runs automatically.
