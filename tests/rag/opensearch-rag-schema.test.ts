import { describe, expect, it } from "vitest";
import { OpenSearchResponseError } from "../../src/errors.js";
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
  migratedRagIndex,
  mismatchOf,
  pointerIdOf,
} from "../../src/rag/rag-schema.js";
import type {
  OpenSearchRequest,
  OpenSearchRequester,
  OpenSearchResponse,
} from "../../src/connection/requester.js";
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
    expect(pointerIdOf("c", "t", "s")).toMatch(/^p-[0-9a-f]{64}$/u);
    // the ids are stored in the index and its pointer swaps: their form must never change between releases
    expect(pointerIdOf("c", "t", "s")).toBe(
      "p-1f6a55218806449f530ce1b5c26dcc64b2b5132e52a73c401c435fee75e482a6",
    );
    expect(chunkIdOf("c", "t", "s", 1, "a", 0)).toBe(
      "c-77d9645730b2299014ae3ceceb84ea2531205ea7567054931c94de4ae2c79d7d",
    );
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

/** What `GET /<index>` answers for an index of this shape, with `over` laid on the embedding field. */
const described = (over: object = {}, settings: object = { index: { knn: true } }): unknown => ({
  idx: {
    settings,
    mappings: {
      properties: {
        embedding: {
          dimension: 3,
          method: { space_type: "cosinesimil", engine: "lucene" },
          ...over,
        },
      },
    },
  },
});
const shape = checkedShape({ dimensions: 3 });

describe("the index description is read strictly", () => {
  it("accepts the description of an index of the shape, its knn as a string or a boolean, its dimension as a string", () => {
    expect(mismatchOf(described(), shape)).toBeUndefined();
    expect(mismatchOf(described({}, { index: { knn: "true" } }), shape)).toBeUndefined();
    expect(mismatchOf(described({ dimension: "3" }), shape)).toBeUndefined();
  });

  it.each([
    ["nothing", undefined],
    ["a string", "idx"],
    ["no index", {}],
    ["an index that is no object", { idx: 5 }],
    ["no settings", { idx: { mappings: { properties: {} } } }],
    ["settings with no index", { idx: { settings: {}, mappings: { properties: {} } } }],
    [
      "a knn of another type",
      { idx: { settings: { index: { knn: 5 } }, mappings: { properties: {} } } },
    ],
    ["no mappings", { idx: { settings: { index: { knn: true } } } }],
    ["mappings with no properties", { idx: { settings: { index: { knn: true } }, mappings: {} } }],
    ["a dimension of another type", described({ dimension: true })],
    ["a space type of another type", described({ method: { space_type: 5 } })],
    ["an engine of another type", described({ method: { engine: 5 } })],
    ["a method that is no object", described({ method: "lucene" })],
  ])("refuses %s as no index description, naming the index", (_what, info) => {
    const failure = (() => {
      try {
        return mismatchOf(info, shape);
      } catch (error) {
        return error;
      }
    })();
    expect(failure).toBeInstanceOf(OpenSearchResponseError);
    expect((failure as Error).message).toContain(
      `the answer for index ${shape.indexName} is not an index description`,
    );
  });

  it("names each way the index differs", () => {
    expect(mismatchOf(described({}, { index: { knn: false } }), shape)).toBe(
      "the index has no index.knn: true",
    );
    expect(mismatchOf(described({}, { index: {} }), shape)).toBe(
      "the index has no index.knn: true",
    );
    expect(
      mismatchOf(
        { idx: { settings: { index: { knn: true } }, mappings: { properties: {} } } },
        shape,
      ),
    ).toBe("the index has no embedding field");
    expect(mismatchOf(described({ dimension: 4 }), shape)).toBe(
      "the index holds vectors of 4 dimensions, not 3",
    );
    expect(mismatchOf(described({ method: { space_type: "l2", engine: "lucene" } }), shape)).toBe(
      "the index compares by l2, not cosinesimil (cosine)",
    );
    expect(
      mismatchOf(described({ method: { space_type: "cosinesimil", engine: "faiss" } }), shape),
    ).toBe("the index's knn engine is faiss, not lucene");
  });

  it("names a method that is absent, or lacks the engine, as undefined", () => {
    expect(mismatchOf(described({ method: undefined }), shape)).toBe(
      "the index compares by undefined, not cosinesimil (cosine)",
    );
    expect(mismatchOf(described({ method: { space_type: "cosinesimil" } }), shape)).toBe(
      "the index's knn engine is undefined, not lucene",
    );
  });
});

/** A requester that answers by script and keeps what it was asked. */
function scripted(answer: (request: OpenSearchRequest) => OpenSearchResponse): {
  readonly requester: OpenSearchRequester;
  readonly seen: OpenSearchRequest[];
} {
  const seen: OpenSearchRequest[] = [];
  return {
    seen,
    requester: {
      request: (request) => {
        seen.push(request);
        return Promise.resolve(answer(request));
      },
    },
  };
}

describe("the index's requests", () => {
  it("passes the caller's signal to every request of the check and of the migration, and none when there is none", async () => {
    const stop = new AbortController();
    const checked = scripted(() => ({ status: 200, body: described() }));
    await checkedRagIndex(checked.requester, shape, stop.signal);
    await checkedRagIndex(checked.requester, shape);
    expect(checked.seen[0]?.signal).toBe(stop.signal);
    expect(checked.seen[1]).toStrictEqual({
      method: "GET",
      path: "/agboss_rag_chunks",
      accept: [404],
    });

    const migrated = scripted((request) =>
      request.method === "PUT"
        ? { status: 200, body: {} }
        : { status: migratedCalls++ === 0 ? 404 : 200, body: described() },
    );
    let migratedCalls = 0;
    await migratedRagIndex(migrated.requester, shape, stop.signal);
    expect(migrated.seen.map((r) => r.signal)).toEqual([stop.signal, stop.signal, stop.signal]);
    migratedCalls = 0;
    migrated.seen.length = 0;
    await migratedRagIndex(migrated.requester, shape);
    expect(migrated.seen[1]).toStrictEqual({
      method: "PUT",
      path: "/agboss_rag_chunks",
      body: indexBodyOf(shape),
      accept: [400],
    });
  });

  it("a missing index is named by the check", async () => {
    const { requester } = scripted(() => ({ status: 404, body: {} }));
    await expect(checkedRagIndex(requester, shape)).rejects.toThrow(
      `the index ${shape.indexName} does not exist`,
    );
  });

  it("a creation refused for any reason but 'already exists' fails with what the cluster said", async () => {
    const refusals: unknown[] = [{ error: "mapper_parsing_exception" }, undefined, null, ""];
    for (const body of refusals) {
      const { requester } = scripted((request) =>
        request.method === "PUT" ? { status: 400, body } : { status: 404, body: {} },
      );
      const failure = await migratedRagIndex(requester, shape).catch((e: unknown) => e);
      expect(failure).toBeInstanceOf(OpenSearchResponseError);
      expect((failure as Error).message).toContain(
        `creating index ${shape.indexName} was refused: ${JSON.stringify(body)}`,
      );
    }
  });

  it("a creation refused as already existing is a check of what exists", async () => {
    let made = false;
    const { requester } = scripted((request) => {
      if (request.method === "PUT") {
        made = true;
        return { status: 400, body: { error: { type: "resource_already_exists_exception" } } };
      }
      return made ? { status: 200, body: described() } : { status: 404, body: {} };
    });
    expect(await migratedRagIndex(requester, shape)).toBe("exists");
  });
});
