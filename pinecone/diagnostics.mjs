// Static checks only. Never evaluate caller expressions or report option values.
const from = "@absolutejs/rag-pinecone";
const targets = [
  {
    from,
    name: "createPineconeStore",
    methods: ["query", "embed", "count", "delete", "clear", "upsert"],
  },
  {
    from,
    name: "createPineconeRAGCollection",
    methods: ["search", "searchWithTrace", "ingest", "removeSource", "clear"],
  },
  { from, name: "createPineconeRAG", methods: ["getCapabilities"] },
  {
    from,
    name: "createPineconeInferenceEmbeddings",
    methods: ["request", "embed"],
  },
  { from, name: "ensurePineconeIndex" },
  { from, name: "describePineconeIndex" },
];
function inspectRagPinecone(r, { absent, unknown }) {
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
    const dimensions = c.receiverLiteral("vector.dimensions");
    if (
      !items.length ||
      (typeof dimensions === "number" && items.length !== dimensions)
    )
      errors.add("Match vector length to the index dimensions");
    for (const v of items)
      check(v.literal("$self"), "vector entries", Number.isFinite);
  }
  if (c.name === "createPineconeInferenceEmbeddings") {
    if (!m) {
      r.text("model");
      r.methods("client", "embed");
      r.limit("maxBatchSize");
      r.callback("onResponse", true);
      return;
    }
    r.required("inputType");
    choice("inputType", ["query", "passage"]);
    choice("truncate", ["NONE", "START", "END"]);
    const texts = list("texts"),
      limit = c.receiverLiteral("maxBatchSize");
    if (texts) {
      if (
        !texts.length ||
        texts.length >
          (limit === absent ? 90 : typeof limit === "number" ? limit : Infinity)
      )
        errors.add("Supply a nonempty batch within maxBatchSize");
      if (limit === unknown) pending.add("maxBatchSize");
      for (const t of texts) check(t.literal("$self"), "texts");
    }
    return;
  }
  if (m) {
    if (m === "embed") {
      r.text("text");
      choice("kind", ["query", "passage"]);
    }
    if (m === "query") {
      vector(list("queryVector"));
      r.required("topK");
      r.limit("topK");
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
      ["query", "count", "delete", "search", "searchWithTrace"].includes(m) &&
      get("filter") !== absent
    )
      r.object("filter");
    if (m === "count" || m === "delete") {
      const ids = list("chunkIds", true);
      for (const id of ids ?? []) check(id.literal("$self"), "chunkIds");
      if (ids?.length && get("filter") !== absent)
        warnings.add("Pinecone uses IDs ahead of the filter");
      if (!ids?.length && get("filter") !== absent && m === "count")
        warnings.add("Filtered counts are capped at 10000 matches");
      if (
        m === "delete" &&
        get("filter") === absent &&
        (get("chunkIds") === absent || ids?.length === 0)
      )
        warnings.add("No deletion selector supplied");
    }
    if (m === "clear" && r.prod)
      warnings.add("Confirm namespace before clearing all records");
    return;
  }
  const metrics = ["cosine", "euclidean", "dotproduct"];
  r.optionalText("apiKey");
  if (r.prod && text(get("apiKey")))
    warnings.add("Load apiKey from runtime configuration");
  if (c.name === "describePineconeIndex" || c.name === "ensurePineconeIndex") {
    r.text("indexName");
    if (c.name === "describePineconeIndex") return;
    r.required("dimensions");
    r.limit("dimensions");
    choice("metric", metrics);
    choice("deletionProtection", ["enabled", "disabled"]);
    choice("waitUntilReady", [true, false]);
    r.limit("waitTimeoutMs");
    r.limit("pollIntervalMs");
    if (get("spec") !== absent && r.object("spec")) {
      const serverless = get("spec.serverless") !== absent,
        pod = get("spec.pod") !== absent;
      if (serverless === pod) errors.add("Choose one serverless or pod spec");
      if (serverless && r.object("spec.serverless")) {
        r.required("spec.serverless.cloud");
        choice("spec.serverless.cloud", ["aws", "gcp", "azure"]);
        r.text("spec.serverless.region");
      }
      if (pod && r.object("spec.pod")) {
        r.text("spec.pod.environment");
        r.text("spec.pod.podType");
        for (const key of ["pods", "replicas", "shards"])
          r.limit("spec.pod." + key);
      }
    }
    return;
  }
  if (get("client") === absent) r.text("indexName");
  else {
    r.optionalText("indexName");
    if (r.object("client")) {
      r.callback("client.query");
      r.callback("client.upsert");
      if (text(get("namespace"))) r.callback("client.namespace");
    }
  }
  r.optionalText("indexHost");
  r.limit("requestTimeoutMs");
  r.callback("embedding", true);
  if (get("namespace") !== absent)
    check(get("namespace"), "namespace", (v) => typeof v === "string");
  if (r.object("vector")) {
    check(get("vector.provider"), "vector.provider", (v) => v === "pinecone");
    r.required("vector.dimensions");
    r.limit("vector.dimensions");
    choice("vector.distanceMetric", metrics);
  }
}
export default {
  contract: 1,
  check(context) {
    if (!context.reviewSource)
      return [
        {
          id: "source",
          label: "rag-pinecone diagnostics",
          status: "skip",
          detail: "Use Doctor 0.147.0 or later for package source checks.",
        },
      ];
    return context.reviewSource(targets, inspectRagPinecone);
  },
};
