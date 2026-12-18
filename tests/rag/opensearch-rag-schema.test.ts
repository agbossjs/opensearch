import { describe, expect, it } from "vitest";
import {
  OpenSearchInvalidDimensionsError,
  OpenSearchRagSchemaError,
  RAG_MIGRATE_COMMAND,
} from "../../src/errors.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import {
  checkedRagIndex,
  checkedShape,
  chunkIdOf,
  indexBodyOf,
  pointerIdOf,
} from "../../src/rag/rag-schema.js";
import { SchemaSetup } from "@agboss/core/stores";
import { FakeCluster } from "../support/fake-cluster.js";

/** The index's shape, its creation, its check at start and its migration (agbossjs/opensearch#1, AC4). */
describe("the shape", () => {
  it("rejects Lucene above 4096 with OpenSearchInvalidDimensionsError naming faiss, and accepts faiss up to 16000", () => {
    expect(() => checkedShape({ dimensions: 5000 })).toThrow(OpenSearchInvalidDimensionsError);
    expect(() => checkedShape({ dimensions: 5000 })).toThrow(/faiss/u);
    expect(checkedShape({ dimensions: 5000, engine: "faiss" }).dimensions).toBe(5000);
    expect(checkedShape({ dimensions: 4096 }).dimensions).toBe(4096);
    expect(() => checkedShape({ dimensions: 16_001, engine: "faiss" })).toThrow(
      OpenSearchInvalidDimensionsError,
    );
    for (const bad of [0, -1, 1.5, Number.NaN])
      expect(() => checkedShape({ dimensions: bad })).toThrow(OpenSearchInvalidDimensionsError);
  });

  it("rejects an index name or analyzer that is no lowercase identifier", () => {
    expect(() => checkedShape({ dimensions: 3, indexName: "Bad Name" })).toThrow(TypeError);
    expect(() => checkedShape({ dimensions: 3, indexName: "_x" })).toThrow(TypeError);
    expect(() => checkedShape({ dimensions: 3, analyzer: "A;drop" })).toThrow(TypeError);
  });

  it("maps cosine, dot and l2 to the space types of the mapping", () => {
    const space = (similarity: "cosine" | "dot" | "l2") =>
      (
        indexBodyOf(checkedShape({ dimensions: 3, similarity })).mappings as {
          properties: { embedding: { method: { space_type: string } } };
        }
      ).properties.embedding.method.space_type;
    expect([space("cosine"), space("dot"), space("l2")]).toEqual([
      "cosinesimil",
      "innerproduct",
      "l2",
    ]);
  });

  it("makes the strict mapping of the spec with knn on", () => {
    const body = indexBodyOf(checkedShape({ dimensions: 3, analyzer: "english" })) as {
      settings: unknown;
      mappings: { dynamic: string; properties: Record<string, unknown> };
    };
    expect(body.settings).toEqual({ index: { knn: true } });
    expect(body.mappings.dynamic).toBe("strict");
    expect(Object.keys(body.mappings.properties)).toEqual([
      "record_kind",
      "corpus_name",
      "tenant_id",
      "scope_id",
      "scope_generation",
      "active_generation",
      "scope_digest",
      "source_id",
      "chunk_index",
      "content_sha256",
      "text",
      "title",
      "url",
      "metadata",
      "embedding",
    ]);
    expect(body.mappings.properties.text).toEqual({ type: "text", analyzer: "english" });
  });

  it("derives ids that differ per part (no concatenation collision) and are safe in a path", () => {
    expect(pointerIdOf("c", "ab", "c")).not.toBe(pointerIdOf("c", "a", "bc"));
    expect(chunkIdOf("c", "t", "s", 1, "a", 0)).not.toBe(chunkIdOf("c", "t", "s", 1, "a", 1));
    expect(chunkIdOf("c", "t", "s", 1, "a", 0)).toMatch(/^c-[0-9a-f]{64}$/u);
    expect(pointerIdOf("c", "ACME", "x")).not.toBe(pointerIdOf("c", "acme", "x"));
  });
});

describe("migrate and check", () => {
  it("creates the index, then a second run finds it ready and changes nothing", async () => {
    const cluster = new FakeCluster();
    expect((await migrateOnRequester(cluster, { dimensions: 4 })).result).toBe("created");
    const body = cluster.indices.get("agboss_rag_chunks")?.body;
    expect((await migrateOnRequester(cluster, { dimensions: 4 })).result).toBe("exists");
    expect(cluster.indices.get("agboss_rag_chunks")?.body).toBe(body);
    expect(cluster.log.filter((l) => l.method === "PUT")).toHaveLength(1);
  });

  it("a different dimension, similarity or engine fails naming both and never drops or changes the index", async () => {
    const cluster = new FakeCluster();
    await migrateOnRequester(cluster, { dimensions: 1536 });
    await expect(migrateOnRequester(cluster, { dimensions: 768 })).rejects.toThrow(/1536.*768/u);
    await expect(
      migrateOnRequester(cluster, { dimensions: 1536, similarity: "l2" }),
    ).rejects.toThrow(/cosinesimil/u);
    await expect(
      migrateOnRequester(cluster, { dimensions: 1536, engine: "faiss" }),
    ).rejects.toThrow(/lucene/u);
    expect(cluster.log.some((l) => l.method === "DELETE")).toBe(false);
    expect(cluster.indices.has("agboss_rag_chunks")).toBe(true);
  });

  it("two runs racing to create: the loser's 400 already-exists is a check, not a failure", async () => {
    const cluster = new FakeCluster();
    cluster.before = async (request) => {
      if (request.method === "PUT") {
        cluster.before = () => undefined;
        await migrateOnRequester(cluster, { dimensions: 4 });
      }
    };
    expect((await migrateOnRequester(cluster, { dimensions: 4 })).result).toBe("exists");
  });
});

describe("the source's start", () => {
  it("under SchemaSetup.Check a missing index or another shape is OpenSearchRagSchemaError naming the migrate command", async () => {
    const cluster = new FakeCluster();
    const source = new OpenSearchHybridRagSource(cluster, { dimensions: 3 });
    await expect(source.onInit()).rejects.toBeInstanceOf(OpenSearchRagSchemaError);
    await expect(source.onInit()).rejects.toThrow(RAG_MIGRATE_COMMAND);
    await migrateOnRequester(cluster, { dimensions: 4 });
    await expect(source.onInit()).rejects.toThrow(/4 dimensions, not 3/u);
    await migrateOnRequester(cluster, { dimensions: 3, indexName: "other" });
    await expect(
      checkedRagIndex(cluster, checkedShape({ dimensions: 3, indexName: "other" })),
    ).resolves.toBeUndefined();
  });

  it("under SchemaSetup.MigrateOnStart makes the index", async () => {
    const cluster = new FakeCluster();
    await new OpenSearchHybridRagSource(cluster, {
      dimensions: 3,
      indexSetup: SchemaSetup.MigrateOnStart,
    }).onInit();
    expect(cluster.indices.has("agboss_rag_chunks")).toBe(true);
  });
});
