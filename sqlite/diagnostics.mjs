// Static checks only. Never evaluate caller expressions or report option values.
const from = "@absolutejs/rag-sqlite";
const targets = [
  {
    from,
    name: "createSQLiteRAGStore",
    methods: [
      "query",
      "queryLexical",
      "embed",
      "count",
      "delete",
      "clear",
      "upsert",
      "analyze",
      "getStatus",
      "getCapabilities",
    ],
  },
  {
    from,
    name: "createSQLiteRAGCollection",
    methods: ["search", "searchWithTrace", "ingest", "removeSource", "clear"],
  },
  ...["createSQLiteRAG", "createSQLiteRAGBackend"].map((name) => ({
    from,
    name,
    methods: ["getStatus", "getCapabilities", "getNativeSupport"],
  })),
];
function inspectRagSqlite(r, { absent, unknown }) {
  const { call: c, get, errors, pending, warnings } = r;
  const m = c.method;
  const text = (v) => typeof v === "string" && !!v.trim();
  function check(v, key, test = text) {
    if (v === unknown) pending.add(key);
    else if (!test(v)) errors.add("Check " + key);
  }
  function choice(key, options) {
    if (get(key) !== absent) check(get(key), key, (v) => options.includes(v));
  }
  function list(key, optional = false) {
    if (optional && get(key) === absent) return;
    const rows = c.members(key, "list");
    if (!rows) {
      if (get(key) === unknown && !r.structured(key)) pending.add(key);
      else errors.add("Supply an array for " + key);
    }
    return rows;
  }
  function vector(items) {
    if (!items) return;
    const dimensions = c.receiverLiteral(
      c.name === "createSQLiteRAGStore"
        ? "dimensions"
        : "storeOptions.dimensions",
    );
    if (
      !items.length ||
      (typeof dimensions === "number" && items.length !== dimensions)
    )
      errors.add("Match vector length to the index dimensions");
    for (const v of items)
      check(v.literal("$self"), "vector entries", Number.isFinite);
  }
  if (m) {
    if (m === "embed") {
      r.text("text");
      choice("kind", ["query", "passage"]);
    }
    if (m === "query" || m === "queryLexical") {
      r.required("topK");
      r.limit("topK", 0);
      if (m === "queryLexical") {
        r.text("query");
      } else {
        vector(list("queryVector"));
        r.limit("queryMultiplier");
        r.limit("maxBackfills", 0);
        r.limit("minResults", 0);
        choice("fillPolicy", ["strict_topk", "satisfy_min_results"]);
        choice("plannerProfile", ["latency", "balanced", "recall"]);
      }
    }
    if (m === "search" || m === "searchWithTrace") {
      r.text("query");
      r.limit("topK");
      r.limit("candidateTopK");
    }
    if (m === "removeSource") {
      r.text("sourceId");
      r.limit("chunkCount", 0);
    }
    if (m === "upsert" || m === "ingest") {
      const ids = new Set();
      for (const row of list("chunks") ?? []) {
        const id = row.literal("chunkId");
        check(id, "chunkId");
        check(row.literal("text"), "text");
        if (text(id) && ids.has(id)) errors.add("Supply unique chunk IDs");
        ids.add(id);
        if (row.literal("embedding") !== absent) {
          const items = row.items("embedding");
          if (items) vector(items);
          else check(row.literal("embedding"), "embedding", () => false);
        }
      }
    }
    if (
      [
        "query",
        "queryLexical",
        "count",
        "delete",
        "search",
        "searchWithTrace",
      ].includes(m) &&
      get("filter") !== absent
    )
      r.object("filter");
    if (m === "count" || m === "delete") {
      const ids = list("chunkIds", true);
      for (const id of ids ?? []) check(id.literal("$self"), "chunkIds");
      if (ids?.length && get("filter") !== absent)
        warnings.add(
          "SQLite matches IDs or the filter. Either selector includes a row",
        );

      if (
        m === "delete" &&
        get("filter") === absent &&
        (get("chunkIds") === absent || ids?.length === 0)
      )
        warnings.add("No deletion selector supplied");
    }
    if (m === "clear" && r.prod)
      warnings.add(
        "Confirm the database and table before clearing all records",
      );
    return;
  }

  const nested = c.name !== "createSQLiteRAGStore";
  if (nested) {
    if (get("collection") !== absent && c.name !== "createSQLiteRAGCollection")
      r.methods("collection", "search", "ingest");
    if (get("store") !== absent) {
      r.methods("store", "query", "embed", "upsert");
      if (c.objectLiteral("storeOptions") && c.objectLiteral("store"))
        warnings.add("Injected store takes precedence over storeOptions");
      return;
    }
    if (get("storeOptions") !== absent && !r.object("storeOptions")) return;
  }
  const p = nested ? "storeOptions." : "";

  r.limit(p + "dimensions");
  r.limit(p + "busyTimeoutMs", 0);
  r.callback(p + "mockEmbedding", true);
  r.optionalText(p + "path");
  const db = get(p + "db"),
    path = get(p + "path");
  if (db !== absent) {
    r.methods(p + "db", "query", "exec", "transaction");
    if (
      typeof path === "string" ||
      typeof get(p + "busyTimeoutMs") === "number"
    )
      warnings.add("An injected db owns its path and busy timeout");
  } else if (r.prod && (path === absent || path === ":memory:"))
    warnings.add("Use persistent storage in production");
  if (r.prod && c.callback(p + "mockEmbedding") === true)
    warnings.add("Replace mockEmbedding in production");
  function identifier(key) {
    const v = get(key);
    if (v !== absent)
      check(
        v,
        key,
        (v) => typeof v === "string" && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(v),
      );
  }
  identifier(p + "tableName");
  if (get(p + "native") === absent || !r.object(p + "native")) return;
  const n = p + "native.";
  r.required(n + "mode");
  choice(n + "mode", ["vec0"]);
  r.limit(n + "queryMultiplier");
  choice(n + "distanceMetric", ["cosine", "l2"]);
  choice(n + "requireAvailable", [true, false]);
  choice(n + "resolveFromAbsolutePackages", [true, false]);
  identifier(n + "tableName");
  const base = get(p + "tableName"),
    index = get(n + "tableName");
  if (
    typeof index === "string" &&
    index.toLowerCase() ===
      (base === absent
        ? "rag_chunks"
        : typeof base === "string"
          ? base.toLowerCase()
          : null)
  )
    errors.add("Use distinct JSON and native table names");
  r.optionalText(n + "extensionPath");
  const key = n + "extensionInitSql",
    sql = get(key);
  if (sql !== absent) {
    if (c.isArray(key)) {
      for (const row of list(key) ?? []) check(row.literal("$self"), key);
    } else r.text(key);
    if (r.prod && (typeof sql === "string" || c.isArray(key)))
      warnings.add("Review extensionInitSql before loading native code");
  }
  if (
    get(n + "requireAvailable") === true &&
    get(n + "resolveFromAbsolutePackages") === false &&
    get(n + "extensionPath") === absent &&
    sql === absent &&
    db === absent
  )
    warnings.add(
      "Confirm vec0 is preloaded when automatic resolution is disabled",
    );
}
export default {
  contract: 1,
  check(context) {
    if (!context.reviewSource)
      return [
        {
          id: "source",
          label: "rag-sqlite diagnostics",
          status: "skip",
          detail: "Use Doctor 0.147.0 or later for package source checks.",
        },
      ];
    return context.reviewSource(targets, inspectRagSqlite);
  },
};
