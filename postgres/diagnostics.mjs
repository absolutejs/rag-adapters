// Static checks only. Never evaluate caller expressions or report option values.
const from = "@absolutejs/rag-postgres";
const targets = [
  {
    from,
    name: "createPostgresRAGStore",
    methods: [
      "query",
      "queryLexical",
      "embed",
      "count",
      "delete",
      "clear",
      "upsert",
      "analyze",
      "rebuildNativeIndex",
      "getStatus",
      "getCapabilities",
      "close",
    ],
  },
  {
    from,
    name: "createPostgresRAGCollection",
    methods: ["search", "searchWithTrace", "ingest", "removeSource", "clear"],
  },
  ...["createPostgresRAG", "createPostgreSQLRAG"].map((name) => ({
    from,
    name,
    methods: ["getStatus", "getCapabilities"],
  })),
];
function inspectRagPostgres(r, { absent, unknown }) {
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
      c.name === "createPostgresRAGStore"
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
    if (m === "rebuildNativeIndex" && c.receiverLiteral("indexType") === "none")
      errors.add("Enable a vector index before rebuilding");
    if (m === "query" || m === "queryLexical") {
      r.required("topK");
      r.limit("topK", 0);
      if (m === "queryLexical") {
        r.text("query");
        const mode = c.receiverLiteral("lexicalMode");
        if (
          typeof get("topK") === "number" &&
          get("topK") > 10000 &&
          mode !== "portable"
        ) {
          if (mode === unknown) pending.add("lexicalMode");
          else errors.add("Limit native lexical topK to 10000");
        }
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
          "PostgreSQL matches IDs or the filter. Either selector includes a row",
        );

      if (
        m === "delete" &&
        get("filter") === absent &&
        (get("chunkIds") === absent || ids?.length === 0)
      )
        warnings.add("No deletion selector supplied");
    }
    if (m === "clear" && r.prod)
      warnings.add("Confirm the schema and table before clearing all records");
    return;
  }

  const nested = c.name !== "createPostgresRAGStore";
  if (nested) {
    if (
      get("collection") !== absent &&
      c.name !== "createPostgresRAGCollection"
    )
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
  choice(p + "lexicalMode", ["native", "portable"]);
  choice(p + "distanceMetric", ["l2", "cosine", "inner_product"]);
  choice(p + "indexType", ["none", "hnsw", "ivfflat"]);
  for (const key of [
    "dimensions",
    "indexLists",
    "queryMultiplier",
    "hnswM",
    "hnswEfConstruction",
  ])
    r.limit(p + key);
  r.range(p + "dimensions", 16000);
  r.callback(p + "mockEmbedding", true);
  for (const key of ["schemaName", "tableName"]) {
    const v = get(p + key);
    if (v !== absent && !(key === "schemaName" && v === null))
      check(
        v,
        p + key,
        (v) => typeof v === "string" && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(v),
      );
  }
  const sql = get(p + "sql"),
    url = get(p + "connectionString");
  if (sql !== absent) {
    r.methods(p + "sql", "unsafe");
    if (typeof url === "string" && c.objectLiteral(p + "sql"))
      warnings.add("Injected sql takes precedence over connectionString");
  }
  if (url !== absent) {
    r.text(p + "connectionString");
    if (typeof url === "string") {
      try {
        const u = new URL(url);
        if (!["postgres:", "postgresql:"].includes(u.protocol)) throw Error();
        if (r.prod && u.password)
          warnings.add(
            "Load connectionString credentials from runtime configuration",
          );
      } catch {
        errors.add("Supply a PostgreSQL connectionString");
      }
    }
  }
  const index = get(p + "indexType");
  if (index !== unknown) {
    if (index !== "ivfflat" && get(p + "indexLists") !== absent)
      warnings.add("indexLists only affects ivfflat");
    if (
      ["none", "ivfflat"].includes(index) &&
      (get(p + "hnswM") !== absent || get(p + "hnswEfConstruction") !== absent)
    )
      warnings.add("HNSW tuning only affects hnsw");
  }
  if (r.prod && c.callback(p + "mockEmbedding") === true)
    warnings.add("Replace mockEmbedding in production");
}
export default {
  contract: 1,
  check(context) {
    if (!context.reviewSource)
      return [
        {
          id: "source",
          label: "rag-postgres diagnostics",
          status: "skip",
          detail: "Use Doctor 0.147.0 or later for package source checks.",
        },
      ];
    return context.reviewSource(targets, inspectRagPostgres);
  },
};
