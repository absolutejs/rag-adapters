import { Database } from "bun:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test } from "bun:test";
import { clearRAGHealthLog, createRAGHealthChecks } from "@absolutejs/rag/health";
import { createSQLiteRAGStore } from "../src/createSQLiteRAGStore";

afterEach(() => clearRAGHealthLog());

test("a database the store opens waits for another writer's lock", async () => {
  const dir = mkdtempSync(join(tmpdir(), "rag-sqlite-"));
  const path = join(dir, "rag.db");
  const store = createSQLiteRAGStore({ path, dimensions: 3 });
  const holder = Bun.spawn(
    [
      process.execPath,
      "-e",
      `const { Database } = require("bun:sqlite");
       const db = new Database(${JSON.stringify(path)});
       db.exec("BEGIN IMMEDIATE");
       console.log("locked");
       setTimeout(() => { db.exec("COMMIT"); db.close(); }, 300);`,
    ],
    { stdout: "pipe" },
  );
  const reader = holder.stdout.getReader();
  await reader.read();
  await store.upsert({
    chunks: [{ chunkId: "a", embedding: [1, 0, 0], text: "x" }],
  });
  expect(await store.count?.()).toBe(1);
  await holder.exited;
  rmSync(dir, { force: true, recursive: true });
});

test("a given db is left as it is", () => {
  const db = new Database(":memory:");
  createSQLiteRAGStore({ db });
  const row = db.query("PRAGMA busy_timeout").get() as Record<string, number>;
  expect(Object.values(row)[0]).toBe(0);
});

test("sqlite-vec that can't be loaded is recorded, not silent", async () => {
  createSQLiteRAGStore({
    native: { extensionPath: "/nonexistent/vec0.so", mode: "vec0" },
  });
  const check = createRAGHealthChecks({ graceMs: 0 }).find(
    (entry) => entry.name === "rag_store",
  );
  const result = await check?.check();
  expect(result?.status).toBe("fail");
  expect(result?.message).toContain("tables, extension or index are missing");
});
