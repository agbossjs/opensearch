import { RagScope, type ResolvedRagRetrievalPolicy } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { OpenSearchConnection } from "../../src/connection/opensearch-connection.js";
import { OpenSearchRagSchemaError } from "../../src/errors.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import type { RagDocument } from "../../src/rag/rag-documents.js";
import { dropIndex, hasCluster, liveConnection, uniqueIndex } from "../support/live.js";

/**
 * AC1, AC3 and AC4 of agbossjs/agboss#701 on a real OpenSearch (`AGBOSS_OPENSEARCH_TEST_URL`; skipped when unset): the
 * index made and checked idempotently, a real BM25 + kNN `_msearch` finding a passage by its words and one by its
 * vector, an unchanged re-index with no embedding call, readers during a rebuild, erasure.
 */
const signal = new AbortController().signal;
const hybrid: ResolvedRagRetrievalPolicy = {
  mode: "hybrid",
  lexical: { language: "simple" },
  dense: { embeddingModel: "m", dimensions: 3, similarity: "cosine" },
  fusion: { strategy: "rrf", k: 60, weights: { lexical: 1, dense: 1 } },
  candidatesPerArm: 10,
};

class Probe extends OpenSearchHybridRagSource {
  documents: readonly RagDocument[] = [];
  run(query: string, tenantId: string, vector: number[]) {
    return this.retrieve(query, {
      tenantId,
      scopeId: tenantId,
      topK: 5,
      signal,
      retrieval: hybrid,
      queryVector: Float32Array.from(vector),
    });
  }
  build(tenantId: string, calls: string[][] = []) {
    return this.index({
      tenantId,
      scopeId: tenantId,
      signal,
      embedDocuments: (texts) => {
        calls.push([...texts]);
        return Promise.resolve({
          vectors: texts.map((t) =>
            Float32Array.from(t.includes("rubber") ? [1, 0, 0] : [0, 0, 1]),
          ),
          tokens: texts.length,
          costUsd: usd(0),
          usage: [],
        });
      },
    });
  }
  erase(tenantId: string) {
    return this.deleteScope({ tenantId, scope: RagScope.Tenant });
  }
  protected override documentsOf(): Promise<readonly RagDocument[]> {
    return Promise.resolve(this.documents);
  }
}

describe.skipIf(!hasCluster)("OpenSearch hybrid RAG (real cluster)", () => {
  const index = uniqueIndex("real");
  let connection: OpenSearchConnection;
  let source: Probe;

  beforeAll(async () => {
    connection = liveConnection();
    await migrateOnRequester(connection, { indexName: index, dimensions: 3 });
    source = new Probe(connection, { dimensions: 3, indexName: index, corpus: "real" });
  });
  afterAll(async () => {
    await dropIndex(connection, index);
    await connection.onDestroy();
  });

  it("M2: migrate is idempotent and a mismatched dimension fails without touching the index", async () => {
    expect((await migrateOnRequester(connection, { indexName: index, dimensions: 3 })).result).toBe(
      "exists",
    );
    await expect(
      migrateOnRequester(connection, { indexName: index, dimensions: 4 }),
    ).rejects.toBeInstanceOf(OpenSearchRagSchemaError);
    await expect(source.onInit()).resolves.toBeUndefined();
    const info = await connection.request({ method: "GET", path: `/${index}` });
    expect(JSON.stringify(info.body)).toContain('"dimension":3');
  });

  it("AC1/AC3: finds a passage by an exact keyword and one with no word overlap by its vector; an unchanged re-index embeds nothing", async () => {
    source.documents = [
      { source: "code.md", text: "error E-4711 means the vault is locked" },
      { source: "tyres.md", text: "rubber rings that go around wheels" },
    ];
    const first: string[][] = [];
    await source.build("acme", first);
    expect(first).toHaveLength(1);
    const found = await source.run("E-4711", "acme", [1, 0, 0]);
    expect(found.results.map((r) => r.source).sort()).toEqual(["code.md", "tyres.md"]);
    const second: string[][] = [];
    const report = await source.build("acme", second);
    expect(second).toHaveLength(0);
    expect(report).toMatchObject({ skipped: 2, costUsd: usd(0) });
  });

  it("AC4: readers hammering a scope during rebuilds always see one whole generation", async () => {
    const generationOf = (n: number): RagDocument[] =>
      Array.from({ length: 4 }, (_u, i) => ({
        source: `d${String(i)}.md`,
        text: `gen${String(n)} rubber doc ${String(i)}`,
      }));
    source.documents = generationOf(0);
    await source.build("race");
    const state = { building: true };
    const seen: string[][] = [];
    const reader = (async () => {
      while (state.building) {
        const got = await source.run("rubber", "race", [1, 0, 0]);
        seen.push(got.results.map((r) => r.text.slice(0, 4)));
      }
    })();
    for (let n = 1; n <= 3; n++) {
      source.documents = generationOf(n);
      await source.build("race");
    }
    state.building = false;
    await reader;
    expect(seen.length).toBeGreaterThan(0);
    for (const texts of seen) {
      expect(texts).toHaveLength(4);
      expect(new Set(texts).size).toBe(1);
    }
  });

  it("erases a tenant: its pointer and chunks, never another tenant's", async () => {
    source.documents = [{ source: "a.md", text: "rubber one" }];
    await source.build("gone");
    await source.build("kept");
    expect(await source.erase("gone")).toBeGreaterThan(0);
    expect((await source.run("rubber", "gone", [1, 0, 0])).results).toEqual([]);
    expect((await source.run("rubber", "kept", [1, 0, 0])).results).toHaveLength(1);
  });

  it("deleteScope erases EVERY generation of the scope: active, retained previous, an orphaned staging one and the pointer", async () => {
    const scopeCount = async (tenantId: string, kind: "chunk" | "pointer"): Promise<number> => {
      await connection.request({ method: "POST", path: `/${index}/_refresh` });
      const answer = await connection.request({
        method: "POST",
        path: `/${index}/_count`,
        body: {
          query: {
            bool: {
              filter: [
                { term: { record_kind: kind } },
                { term: { corpus_name: "real" } },
                { term: { tenant_id: tenantId } },
              ],
            },
          },
        },
      });
      return (answer.body as { count: number }).count;
    };
    for (const text of ["first rubber", "second rubber", "third rubber"]) {
      source.documents = [{ source: "g.md", text }];
      await source.build("every-gen");
    }
    source.documents = [{ source: "g.md", text: "other tenant rubber" }];
    await source.build("every-gen-neighbour");
    // a crashed build's chunk, staged above the active generation and never swapped in
    await connection.request({
      method: "PUT",
      path: `/${index}/_doc/orphan-staging-every-gen`,
      query: { refresh: true },
      body: {
        record_kind: "chunk",
        corpus_name: "real",
        tenant_id: "every-gen",
        scope_id: "every-gen",
        scope_generation: 2 ** 40,
        source_id: "g.md",
        chunk_index: 0,
        text: "orphan rubber",
        embedding: [1, 0, 0],
      },
    });
    // the active generation, the retained previous one and the orphan; one pointer
    expect(await scopeCount("every-gen", "chunk")).toBe(3);
    expect(await scopeCount("every-gen", "pointer")).toBe(1);

    expect(await source.erase("every-gen")).toBe(3);

    expect(await scopeCount("every-gen", "chunk")).toBe(0);
    expect(await scopeCount("every-gen", "pointer")).toBe(0);
    expect((await source.run("rubber", "every-gen", [1, 0, 0])).results).toEqual([]);
    expect((await source.run("rubber", "every-gen-neighbour", [1, 0, 0])).results).toHaveLength(1);
  });
});
