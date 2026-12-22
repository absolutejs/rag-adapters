# @absolutejs/rag-sqlite

SQLite vector-store adapter for [`@absolutejs/rag`](https://github.com/absolutejs/rag),
with optional native `sqlite-vec` (vec0) acceleration. Falls back to the owned
JSON/sqlite-table path when no native platform binary is available.

## Install

```bash
bun add @absolutejs/rag @absolutejs/rag-sqlite
```

The native `vec0` accelerator ships as optional platform binaries (macOS arm64/x64,
Linux arm64/x64, Windows x64) that install automatically when supported.

## Usage

```ts
import { createSQLiteRAG, ragPlugin } from '@absolutejs/rag-sqlite';

const rag = createSQLiteRAG({
	storeOptions: {
		path: './rag.sqlite',
		native: { mode: 'vec0' }
	}
});

app.use(ragPlugin({ path: '/rag', collection: rag.collection }));

// Inspect what happened at runtime:
console.log(rag.getNativeSupport().actionableMessage);
```

## Health

- A database this package opens waits up to `busyTimeoutMs` (default 5000) for
  another writer's lock. Without that it fails at once with SQLITE_BUSY. A `db`
  you pass in keeps its own settings.
- With `native: { mode: "vec0" }`, falling back to scanning every row is
  recorded in `rag_store` under `sqlite:<table>_vec0:native`. That covers
  sqlite-vec failing to load, a failed native query, and a failed native
  upsert. Before, the store stayed silent while it got slower.

## License

Apache License 2.0. See [LICENSE](./LICENSE).

## Native storage in 0.0.15

Back up existing databases and stop older writers before upgrading. Open each
native store with its original table names and dimensions and verify counts
before admitting traffic. On first native open the adapter imports existing
vec0-only chunks into the regular SQLite table. If the same ID exists in both,
the regular row wins. Review conflicting or previously deleted IDs before
migration. Allow disk space for both copies. Reopening checks the index against
the regular table and rebuilds it if offline writes changed vector membership
or embeddings. Budget startup time proportional to the corpus. Do not mix live
writers in different modes or reuse the same index for different tables.

The adapter loads the optional platform package automatically. Set
`native.extensionPath` for an explicit binary. Use `native.requireAvailable`
to reject native failures. Nullable metadata, lexical search, counts and
filtered vector retrieval now use the regular table as their source of truth.
