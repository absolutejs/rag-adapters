import { describe, expect, test } from "bun:test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const adapters = ["pinecone", "postgres", "sqlite"] as const;

type PackageContract = {
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
  peerDependencies?: Record<string, string>;
};

describe("RAG adapter package boundaries", () => {
  for (const adapter of adapters) {
    test(`${adapter} uses the host's current RAG domain runtime`, async () => {
      const packageJson: PackageContract = JSON.parse(
        await readFile(
          join(import.meta.dir, "..", adapter, "package.json"),
          "utf8",
        ),
      );

      expect(packageJson.dependencies?.["@absolutejs/rag"]).toBeUndefined();
      expect(packageJson.peerDependencies?.["@absolutejs/rag"]).toBe(
        ">=0.1.0 <1",
      );
      expect(Bun.semver.satisfies(packageJson.devDependencies?.["@absolutejs/rag"] ?? "", packageJson.peerDependencies?.["@absolutejs/rag"] ?? "")).toBe(true);
      expect(packageJson.dependencies?.["@absolutejs/manifest"]).toBe(adapter === "pinecone" ? "^0.7.2" : "^0.10.0");
    });
  }
});
