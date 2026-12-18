import { fuseRetrievals, RagScope, type ResolvedRagRetrievalPolicy } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { beforeEach, describe, expect, it } from "vitest";
import type { OpenSearchRequester } from "../../src/connection/requester.js";
import { knnBody, lexicalBody, metadataFiltersOf, scopeFilterOf } from "../../src/rag/rag-query.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import type { RagDocument } from "../../src/rag/rag-documents.js";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import { FakeCluster } from "../support/fake-cluster.js";

/**
 * Retrieval of `OpenSearchHybridRagSource` (agbossjs/opensearch#1) on the in-memory cluster: both arms in ONE
 * `_msearch`, the core's fusion of them, a scope's keys compared as given, the metadata filter, erasure of every generation. There is no server-side search pipeline.
 */
const signal = new AbortController().signal;
const lexical = { language: "simple" };
const dense = { embeddingModel: "m", dimensions: 3, similarity: "cosine" as const };
const policyOf = (
  fusion: ResolvedRagRetrievalPolicy extends infer P
    ? P extends { fusion: infer F }
      ? F
      : never
    : never,
): ResolvedRagRetrievalPolicy => ({ mode: "hybrid", lexical, dense, fusion, candidatesPerArm: 10 });
const RRF = policyOf({ strategy: "rrf", k: 60, weights: { lexical: 1, dense: 1 } });

class Probe extends OpenSearchHybridRagSource {
  documents: Record<string, readonly RagDocument[]> = {};
  run(
    query: string,
    options: Partial<Parameters<OpenSearchHybridRagSource["retrieve"]>[1]> & {
      retrieval?: ResolvedRagRetrievalPolicy;
    },
  ) {
    return this.retrieve(query, { topK: 5, signal, ...options });
  }
  arms(query: string, options: Partial<Parameters<OpenSearchHybridRagSource["retrieve"]>[1]>) {
    return this.retrieveArms(query, { topK: 5, signal, ...options });
  }
  erase(o: { tenantId: string; scopeId?: string }) {
    return this.deleteScope({ ...o, scope: RagScope.Tenant });
  }
  build(
    key: { tenantId?: string; scopeId?: string },
    vectorOf: (t: string) => number[] = () => [0, 0, 1],
  ) {
    return this.index({
      ...key,
      signal,
      embedDocuments: (texts) =>
        Promise.resolve({
          vectors: texts.map((t) => Float32Array.from(vectorOf(t))),
          tokens: 0,
          costUsd: usd(0),
          usage: [],
        }),
    });
  }
  protected override documentsOf(key: { tenantId?: string }): Promise<readonly RagDocument[]> {
    return Promise.resolve(this.documents[key.tenantId ?? ""] ?? []);
  }
}

let cluster: FakeCluster;
let s: Probe;
beforeEach(async () => {
  cluster = new FakeCluster();
  await migrateOnRequester(cluster, { dimensions: 3 });
  s = new Probe(cluster, { dimensions: 3 });
});

const vec = (text: string): number[] => (text.includes("semantic") ? [1, 0, 0] : [0, 0, 1]);

describe("hybrid retrieval", () => {
  beforeEach(async () => {
    s.documents = {
      acme: [
        { source: "code.md", text: "error E-4711 means the vault is locked" },
        { source: "tyres.md", text: "semantic neighbour about rubber rings" },
      ],
    };
    await s.build({ tenantId: "acme", scopeId: "acme" }, vec);
  });

  it("AC1: finds a passage by an exact keyword AND one with no lexical overlap by its vector, in one _msearch", async () => {
    const before = cluster.count("/_msearch");
    const found = await s.run("E-4711", {
      tenantId: "acme",
      scopeId: "acme",
      retrieval: RRF,
      queryVector: Float32Array.from([1, 0, 0]),
    });
    expect(found.results.map((r) => r.source).sort()).toEqual(["code.md", "tyres.md"]);
    expect(cluster.count("/_msearch") - before).toBe(1);
  });

  it("fuses exactly what fuseRetrievals makes of the two arms it reports (RRF and weighted)", async () => {
    const options = {
      tenantId: "acme",
      scopeId: "acme",
      queryVector: Float32Array.from([1, 0, 0]),
    };
    for (const policy of [
      RRF,
      policyOf({
        strategy: "weighted",
        normalization: "min-max",
        weights: { lexical: 1, dense: 2 },
      }),
      policyOf({ strategy: "weighted", normalization: "rank", weights: { lexical: 2, dense: 1 } }),
    ]) {
      const arms = await s.arms("E-4711 vault", { ...options, retrieval: policy });
      const fused = fuseRetrievals(
        { lexical: arms.lexical.results, dense: arms.dense.results },
        (policy as Extract<ResolvedRagRetrievalPolicy, { mode: "hybrid" }>).fusion,
        5,
      );
      const got = await s.run("E-4711 vault", { ...options, retrieval: policy });
      expect(got.results).toEqual(fused);
    }
  });

  it("a query with no alphanumeric word has an empty lexical arm and still answers by vector", async () => {
    const got = await s.run("???", {
      tenantId: "acme",
      scopeId: "acme",
      retrieval: RRF,
      queryVector: Float32Array.from([1, 0, 0]),
    });
    expect(got.results.length).toBeGreaterThan(0);
    const lexicalOnly = await s.run("???", {
      tenantId: "acme",
      scopeId: "acme",
      retrieval: { mode: "lexical", lexical },
    });
    expect(lexicalOnly.results).toEqual([]);
  });

  it("every result has id ${source}#${chunkIndex}, its source and a free cost", async () => {
    const got = await s.run("vault", { tenantId: "acme", scopeId: "acme" });
    expect(got.results[0]).toMatchObject({ id: "code.md#0", source: "code.md" });
    expect(got.costUsd).toEqual(usd(0));
  });

  it("sends ONE _msearch for both arms and never names a search pipeline (the fusion is the @Rag's own)", async () => {
    const before = cluster.log.length;
    await s.run("vault", {
      tenantId: "acme",
      scopeId: "acme",
      retrieval: RRF,
      queryVector: Float32Array.from([1, 0, 0]),
    });
    const sent = cluster.log.slice(before);
    expect(sent.filter((l) => l.path.endsWith("/_msearch"))).toHaveLength(1);
    expect(sent.some((l) => l.query?.search_pipeline !== undefined)).toBe(false);
    expect(JSON.stringify(sent.map((l) => l.body))).not.toContain('"hybrid"');
  });
});

describe("scope isolation", () => {
  it("compares tenant and scope id as given: ACME is not acme, and an unindexed scope answers nothing", async () => {
    s.documents = { acme: [{ source: "a.md", text: "secret vault" }] };
    await s.build({ tenantId: "acme", scopeId: "x" });
    const mixed = await s.run("vault", { tenantId: "ACME", scopeId: "x" });
    expect(mixed.results).toEqual([]);
    expect((await s.run("vault", { tenantId: "acme", scopeId: "X" })).results).toEqual([]);
    expect((await s.run("vault", { tenantId: "acme", scopeId: "x" })).results).toHaveLength(1);
  });

  it("another tenant holding 200 identical cosine-1.0 vectors never starves this tenant's kNN arm", async () => {
    s.documents = {
      noisy: Array.from({ length: 200 }, (_u, i) => ({
        source: `n${String(i)}.md`,
        text: `noise ${String(i)}`,
      })),
      quiet: [{ source: "mine.md", text: "my only passage" }],
    };
    await s.build({ tenantId: "noisy", scopeId: "noisy" }, () => [1, 0, 0]);
    await s.build({ tenantId: "quiet", scopeId: "quiet" }, () => [1, 0, 0]);
    const got = await s.run("zzz", {
      tenantId: "quiet",
      scopeId: "quiet",
      topK: 3,
      retrieval: { mode: "dense", dense },
      queryVector: Float32Array.from([1, 0, 0]),
    });
    expect(got.results.map((r) => r.source)).toEqual(["mine.md"]);
  });

  it("the kNN clause carries the scope pre-filter inside it", async () => {
    s.documents = { t: [{ source: "a.md", text: "x" }] };
    await s.build({ tenantId: "t", scopeId: "t" });
    cluster.log.length = 0;
    await s.run("x", {
      tenantId: "t",
      scopeId: "t",
      retrieval: { mode: "dense", dense },
      queryVector: Float32Array.from([0, 0, 1]),
    });
    const body = JSON.stringify(cluster.log.find((l) => l.path.endsWith("/_search"))?.body);
    expect(body).toContain(
      '"knn":{"embedding":{"vector":[0,0,1],"k":5,"filter":{"bool":{"filter":',
    );
    expect(body).toContain('{"term":{"tenant_id":"t"}}');
    expect(body).toContain('{"term":{"scope_id":"t"}}');
  });

  it("rejects half a scope key and an empty one, and maps Shared to the empty tenant", async () => {
    await expect(s.run("x", { tenantId: "t" })).rejects.toThrow(TypeError);
    await expect(s.run("x", { tenantId: "", scopeId: "" })).rejects.toThrow(TypeError);
    s.documents = { "": [{ source: "pub.md", text: "public vault" }] };
    await s.build({});
    expect((await s.run("vault", {})).results.map((r) => r.source)).toEqual(["pub.md"]);
  });
});

describe("metadata filter", () => {
  const docs: RagDocument[] = [
    { source: "a.md", text: "vault one", metadata: { team: "a/b:c", n: 1, ok: true, gone: null } },
    { source: "b.md", text: "vault two", metadata: { team: "other", n: 2, ok: false, gone: "x" } },
    { source: "c.md", text: "vault three", metadata: { team: "z" } },
  ];
  beforeEach(async () => {
    s.documents = { t: docs };
    await s.build({ tenantId: "t", scopeId: "t" });
  });
  const find = async (filter: unknown) =>
    (await s.run("vault", { tenantId: "t", scopeId: "t", filter: filter as never })).results.map(
      (r) => r.source,
    );

  it("matches a special-character string byte for byte, an integer, a boolean and null (absent)", async () => {
    expect(await find({ team: "a/b:c" })).toEqual(["a.md"]);
    expect(await find({ team: "a" })).toEqual([]);
    expect(await find({ n: 2 })).toEqual(["b.md"]);
    expect(await find({ ok: true })).toEqual(["a.md"]);
  });

  it("an explicit null matches a chunk whose key is null or absent: must_not exists", async () => {
    expect((await find({ gone: null })).sort()).toEqual(["a.md", "c.md"]);
    expect(await find({ team: "z", gone: null })).toEqual(["c.md"]);
    cluster.log.length = 0;
    await find({ gone: null });
    const sent = JSON.stringify(cluster.log.map((l) => l.lines ?? l.body));
    expect(sent).toContain('{"bool":{"must_not":[{"exists":{"field":"metadata.gone"}}]}}');
  });

  it("an undefined property gives no clause at all: it is left out, never a null or a term", async () => {
    expect((await find({ team: "a/b:c", region: undefined })).sort()).toEqual(["a.md"]);
    expect((await find({ region: undefined })).sort()).toEqual(["a.md", "b.md", "c.md"]);
    expect((await find({ gone: undefined })).sort()).toEqual(["a.md", "b.md", "c.md"]);
    cluster.log.length = 0;
    await find({ team: "other", region: undefined });
    const sent = JSON.stringify(cluster.log.map((l) => l.lines ?? l.body));
    expect(sent).toContain('{"term":{"metadata.team":"other"}}');
    expect(sent).not.toContain("metadata.region");
    expect(sent).not.toContain("must_not");
  });

  it("refuses a key or a value it cannot match exactly", async () => {
    await expect(find({ "a.b": 1 })).rejects.toThrow(TypeError);
    await expect(find({ k: { nested: 1 } })).rejects.toThrow(TypeError);
    await expect(find({ k: Number.NaN })).rejects.toThrow(TypeError);
    await expect(find("x")).rejects.toThrow(TypeError);
  });
});

describe("policy checks", () => {
  it("refuses a vector of another length, another similarity and another lexical language", async () => {
    s.documents = { t: [{ source: "a.md", text: "x" }] };
    await s.build({ tenantId: "t", scopeId: "t" });
    const at = { tenantId: "t", scopeId: "t" };
    await expect(
      s.run("x", {
        ...at,
        retrieval: { mode: "dense", dense },
        queryVector: Float32Array.from([1]),
      }),
    ).rejects.toThrow(/dimensions/u);
    await expect(
      s.run("x", {
        ...at,
        retrieval: { mode: "dense", dense: { ...dense, similarity: "l2" } },
        queryVector: Float32Array.from([1, 0, 0]),
      }),
    ).rejects.toThrow(/cosine/u);
    await expect(
      s.run("x", { ...at, retrieval: { mode: "lexical", lexical: { language: "english" } } }),
    ).rejects.toThrow(/english/u);
  });

  it("checks the signal before any request", async () => {
    const stop = new AbortController();
    stop.abort(new Error("stop"));
    cluster.log.length = 0;
    await expect(s.run("x", { tenantId: "t", scopeId: "t", signal: stop.signal })).rejects.toThrow(
      "stop",
    );
    expect(cluster.log).toHaveLength(0);
  });
});

describe("erasure and fingerprint", () => {
  beforeEach(async () => {
    s.documents = {
      a: [{ source: "x.md", text: "vault" }],
      b: [{ source: "y.md", text: "vault" }],
    };
    await s.build({ tenantId: "a", scopeId: "s1" });
    await s.build({ tenantId: "a", scopeId: "s2" });
    await s.build({ tenantId: "b", scopeId: "s1" });
    s.documents = { "": [{ source: "shared.md", text: "vault" }] };
    await s.build({});
  });
  const del = (o: { tenantId: string; scopeId?: string }) => s.erase(o);
  const read = async (tenantId: string, scopeId: string) =>
    (await s.run("vault", { tenantId, scopeId })).results.length;

  it("erases one scope only: its chunks and pointer, never a sibling scope, another tenant or the shared corpus", async () => {
    expect(await del({ tenantId: "a", scopeId: "s1" })).toBe(1);
    expect(await read("a", "s1")).toBe(0);
    expect(await read("a", "s2")).toBe(1);
    expect(await read("b", "s1")).toBe(1);
    expect((await s.run("vault", {})).results).toHaveLength(1);
  });

  it("erases a whole tenant without a scope id, and no tenant ever erases the shared corpus", async () => {
    expect(await del({ tenantId: "a" })).toBe(2);
    expect(await read("a", "s2")).toBe(0);
    expect(await read("b", "s1")).toBe(1);
    await expect(del({ tenantId: "" })).rejects.toThrow(TypeError);
    expect((await s.run("vault", {})).results).toHaveLength(1);
  });

  it("erases EVERY generation of the scope in one call: the active one, the retained previous one, an orphaned staging one and the pointer", async () => {
    // two builds leave generation N-1 retained beside the active one
    s.documents = { a: [{ source: "x.md", text: "vault first" }] };
    await s.build({ tenantId: "a", scopeId: "s1" });
    s.documents = { a: [{ source: "x.md", text: "vault second" }] };
    await s.build({ tenantId: "a", scopeId: "s1" });
    s.documents = { a: [{ source: "x.md", text: "vault third" }] };
    await s.build({ tenantId: "a", scopeId: "s1" });
    // a crashed build's staged chunk, above the active generation, never swapped in
    const scopeChunks = () =>
      cluster.docsOf("agboss_rag_chunks").filter((d) => d.tenant_id === "a" && d.scope_id === "s1");
    const generations = new Set(
      scopeChunks()
        .filter((d) => d.record_kind === "chunk")
        .map((d) => d.scope_generation),
    );
    const active = Math.max(...[...generations].map(Number));
    await cluster.request({
      method: "PUT",
      path: "/agboss_rag_chunks/_doc/orphan-staging",
      body: {
        record_kind: "chunk",
        corpus_name: "Probe",
        tenant_id: "a",
        scope_id: "s1",
        scope_generation: active + 12345,
        source_id: "x.md",
        chunk_index: 0,
        text: "vault orphan",
        embedding: [0, 0, 1],
      },
    });
    const kinds = () => scopeChunks().map((d) => d.record_kind);
    expect(kinds()).toContain("pointer");
    expect(generations.size).toBeGreaterThanOrEqual(2);
    expect(scopeChunks().filter((d) => d.record_kind === "chunk")).toHaveLength(
      generations.size + 1,
    );

    const deleted = await del({ tenantId: "a", scopeId: "s1" });

    expect(deleted).toBe(generations.size + 1);
    expect(scopeChunks()).toEqual([]);
    expect(await read("a", "s1")).toBe(0);
    // a sibling scope of the tenant and another tenant keep theirs
    expect(await read("a", "s2")).toBe(1);
    expect(await read("b", "s1")).toBe(1);
  });

  it("a tenant erasure (no scope id) likewise removes every generation of every scope of it", async () => {
    s.documents = { a: [{ source: "x.md", text: "vault changed" }] };
    await s.build({ tenantId: "a", scopeId: "s1" });
    await del({ tenantId: "a" });
    expect(cluster.docsOf("agboss_rag_chunks").filter((d) => d.tenant_id === "a")).toEqual([]);
    expect(await read("b", "s1")).toBe(1);
  });

  it("deletes the pointer before the chunks, so a reader finds an empty scope at once", async () => {
    cluster.log.length = 0;
    await del({ tenantId: "a", scopeId: "s1" });
    const kinds = cluster.log
      .filter((l) => l.path.endsWith("_delete_by_query"))
      .map((l) => /"record_kind":"(\w+)"/u.exec(JSON.stringify(l.body))?.[1]);
    expect(kinds).toEqual(["pointer", "chunk"]);
  });

  it("a fingerprint changes when a passage can and not otherwise", async () => {
    const one = await s.fingerprint();
    expect(await s.fingerprint()).toBe(one);
    s.documents = { a: [{ source: "x.md", text: "vault changed" }] };
    await s.build({ tenantId: "a", scopeId: "s1" });
    expect(await s.fingerprint()).not.toBe(one);
  });
});

describe("the queries", () => {
  const rows = { corpus: "c", tenantId: "t", scopeId: "s" };

  it("the scope's pre-filter names the kind, the corpus, the tenant, the scope and the generation, then the metadata", () => {
    expect(scopeFilterOf(rows, 7, { team: "a" })).toEqual([
      { term: { record_kind: "chunk" } },
      { term: { corpus_name: "c" } },
      { term: { tenant_id: "t" } },
      { term: { scope_id: "s" } },
      { term: { scope_generation: 7 } },
      { term: { "metadata.team": "a" } },
    ]);
  });

  it("the lexical arm is a BM25 match of the words, any of them, under the filter, ordered by score then place", () => {
    const filter = [{ term: { a: 1 } }];
    expect(lexicalBody("two words", filter, 4)).toEqual({
      size: 4,
      _source: ["source_id", "chunk_index", "text", "title", "url", "metadata"],
      query: {
        bool: { must: [{ match: { text: { query: "two words", operator: "or" } } }], filter },
      },
      sort: [{ _score: "desc" }, { source_id: "asc" }, { chunk_index: "asc" }],
    });
  });

  it("the dense arm is the k nearest inside the filter, ordered the same way", () => {
    const filter = [{ term: { a: 1 } }];
    expect(knnBody(Float32Array.from([0.5, 1]), filter, 3)).toEqual({
      size: 3,
      _source: ["source_id", "chunk_index", "text", "title", "url", "metadata"],
      query: { knn: { embedding: { vector: [0.5, 1], k: 3, filter: { bool: { filter } } } } },
      sort: [{ _score: "desc" }, { source_id: "asc" }, { chunk_index: "asc" }],
    });
  });

  it("a filter is none (undefined or null), or an object whose every entry says what it refuses", () => {
    expect(metadataFiltersOf(undefined)).toEqual([]);
    expect(metadataFiltersOf(null)).toEqual([]);
    expect(metadataFiltersOf({ ok: true, n: 0, big: Number.MAX_VALUE })).toHaveLength(3);
    expect(() => metadataFiltersOf("x")).toThrow(
      "OpenSearchHybridRagSource: a filter is an object of metadata keys and values",
    );
    expect(() => metadataFiltersOf(["x"])).toThrow(/an object of metadata keys/u);
    expect(() => metadataFiltersOf({ "a.b": 1 })).toThrow(
      'OpenSearchHybridRagSource: a filter key is 1 to 64 letters, digits, _ or -, not "a.b"',
    );
    expect(() => metadataFiltersOf({ ["k".repeat(65)]: 1 })).toThrow(TypeError);
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, { nested: 1 }, 1n, [1]])
      expect(() => metadataFiltersOf({ k: bad })).toThrow(
        'OpenSearchHybridRagSource: the filter value of "k" is a string, a finite number, a boolean or null',
      );
  });
});

describe("what a retrieval asks of the cluster", () => {
  beforeEach(async () => {
    s.documents = {
      acme: [
        { source: "a.md", text: "vault one" },
        { source: "b.md", text: "vault two" },
        { source: "c.md", text: "semantic vault three" },
      ],
    };
    await s.build({ tenantId: "acme", scopeId: "acme" }, vec);
  });
  const at = { tenantId: "acme", scopeId: "acme", queryVector: Float32Array.from([1, 0, 0]) };
  const english: ResolvedRagRetrievalPolicy = {
    mode: "hybrid",
    lexical: { language: "english" },
    dense,
    fusion: { strategy: "rrf", k: 60, weights: { lexical: 1, dense: 1 } },
    candidatesPerArm: 10,
  };
  const asked = (path: string) => cluster.log.filter((l) => l.path.endsWith(path));

  it("each arm of a hybrid retrieval asks for the larger of candidatesPerArm and topK, a dense or lexical one for topK", async () => {
    cluster.log.length = 0;
    await s.run("vault", { ...at, topK: 3, retrieval: RRF });
    await s.run("vault", { ...at, topK: 20, retrieval: RRF });
    const [few, many] = asked("/_msearch");
    const sizes = (l: typeof few) =>
      (l?.lines ?? []).filter((_x, i) => i % 2 === 1).map((b) => (b as { size: number }).size);
    expect(sizes(few)).toEqual([10, 10]);
    expect(sizes(many)).toEqual([20, 20]);
    cluster.log.length = 0;
    await s.run("vault", { ...at, topK: 3, retrieval: { mode: "dense", dense } });
    await s.run("vault", { ...at, topK: 4, retrieval: { mode: "lexical", lexical } });
    expect(asked("/_search").map((l) => (l.body as { size: number }).size)).toEqual([3, 4]);
  });

  it("posts every search and every multi-search", async () => {
    cluster.log.length = 0;
    await s.run("vault", { ...at, retrieval: RRF });
    await s.run("vault", { ...at, retrieval: { mode: "dense", dense } });
    expect(cluster.log.filter((l) => /_(m?search)$/u.test(l.path)).map((l) => l.method)).toEqual([
      "POST",
      "POST",
    ]);
  });

  it("a query of no words, or of blanks, has no lexical arm: one body in the multi-search, the dense results answer", async () => {
    for (const query of ["", "   \n\t"]) {
      cluster.log.length = 0;
      const got = await s.run(query, { ...at, retrieval: RRF });
      expect(got.results.length).toBeGreaterThan(0);
      expect(asked("/_msearch")[0]?.lines).toHaveLength(2);
      const arms = await s.arms(query, { ...at, retrieval: RRF });
      expect(arms.lexical.results).toEqual([]);
      expect(arms.dense.results.length).toBeGreaterThan(0);
      const lexicalOnly = await s.run(query, { ...at, retrieval: { mode: "lexical", lexical } });
      expect(lexicalOnly.results).toEqual([]);
    }
    expect(asked("/_search")).toHaveLength(0);
  });

  it("a query with words has both arms, lexical first", async () => {
    cluster.log.length = 0;
    const arms = await s.arms("vault", { ...at, retrieval: RRF });
    expect(asked("/_msearch")[0]?.lines).toHaveLength(4);
    expect(arms.lexical.results.length).toBeGreaterThan(0);
    expect(arms.dense.results.length).toBeGreaterThan(0);
  });

  it("retrieveArms is for a hybrid retrieval only, with the index's analyzer", async () => {
    const message = "OpenSearchHybridRagSource: retrieveArms is for a hybrid retrieval";
    await expect(s.arms("vault", { ...at })).rejects.toThrow(message);
    await expect(s.arms("vault", { ...at, retrieval: { mode: "dense", dense } })).rejects.toThrow(
      message,
    );
    await expect(
      s.arms("vault", { ...at, retrieval: { mode: "lexical", lexical } }),
    ).rejects.toThrow(message);
    await expect(s.arms("vault", { ...at, retrieval: english })).rejects.toThrow(/english/u);
  });

  /** The cluster, its multi-search answer changed by `change`. */
  const altered = (change: (body: { responses: unknown[] }) => unknown): OpenSearchRequester => ({
    request: async (request) => {
      const answer = await cluster.request(request);
      return request.path.endsWith("/_msearch")
        ? { ...answer, body: change(answer.body as { responses: unknown[] }) }
        : answer;
    },
  });

  it("refuses a multi-search that answers another number of arms", async () => {
    const odd = new Probe(
      altered((b) => ({ responses: b.responses.slice(1) })),
      { dimensions: 3 },
    );
    await expect(odd.run("vault", { ...at, retrieval: RRF })).rejects.toThrow(
      "_msearch answered a different number of arms than asked",
    );
  });

  it("refuses a multi-search in which an arm failed, saying what", async () => {
    const failing = new Probe(
      altered((b) => ({ responses: [b.responses[0], { error: { type: "boom" } }] })),
      { dimensions: 3 },
    );
    await expect(failing.run("vault", { ...at, retrieval: RRF })).rejects.toThrow(
      'an arm of _msearch failed: {"type":"boom"}',
    );
    await expect(failing.arms("vault", { ...at, retrieval: RRF })).rejects.toThrow(/boom/u);
  });

  it("a filter of null is no filter", async () => {
    const got = await s.run("vault", { ...at, filter: null as never });
    expect(got.results).toHaveLength(3);
  });
});
