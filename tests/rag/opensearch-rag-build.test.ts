import type { ResolvedRagRetrievalPolicy } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { beforeEach, describe, expect, it } from "vitest";
import type { OpenSearchRequester } from "../../src/connection/requester.js";
import {
  OpenSearchConcurrentIndexError,
  OpenSearchInvalidDimensionsError,
} from "../../src/errors.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import type { RagDocument, RagScopeKey } from "../../src/rag/rag-documents.js";
import { nextGenerationOf } from "../../src/rag/rag-stage.js";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import { FakeCluster } from "../support/fake-cluster.js";

/**
 * AC4 and AC3 of agbossjs/opensearch#1 on the in-memory cluster: a build embeds only changed chunks (an unchanged
 * re-index: no embedding call and no write), publishes a scope by one pointer swap (a reader mid-build sees the whole old
 * generation, never half the new one), and a build that loses the swap removes only its own chunks.
 */
const signal = new AbortController().signal;
const scope = { tenantId: "t", scopeId: "t" };
const hybrid: ResolvedRagRetrievalPolicy = {
  mode: "hybrid",
  lexical: { language: "simple" },
  dense: { embeddingModel: "m", dimensions: 3, similarity: "cosine" },
  fusion: { strategy: "rrf", k: 60, weights: { lexical: 1, dense: 1 } },
  candidatesPerArm: 10,
};

class Probe extends OpenSearchHybridRagSource {
  documents: readonly RagDocument[] = [];
  run(query: string, vector: number[]) {
    return this.retrieve(query, {
      ...scope,
      topK: 10,
      signal,
      retrieval: hybrid,
      queryVector: Float32Array.from(vector),
    });
  }
  build(embed = embedder().embedDocuments, abort: AbortSignal = signal) {
    return this.index({ ...scope, signal: abort, embedDocuments: embed });
  }
  /** A build of any scope key, a malformed one included. */
  buildFor(key: RagScopeKey, abort: AbortSignal = signal) {
    return this.index({ ...key, signal: abort, embedDocuments: embedder().embedDocuments });
  }
  /** The retrieval calls with any scope key and signal. */
  retrieveFor(key: RagScopeKey, abort: AbortSignal) {
    return this.retrieve("vault", { ...key, topK: 3, signal: abort });
  }
  armsFor(key: RagScopeKey, abort: AbortSignal) {
    return this.retrieveArms("vault", { ...key, topK: 3, signal: abort, retrieval: hybrid });
  }
  documentsRead = 0;
  protected override documentsOf(): Promise<readonly RagDocument[]> {
    this.documentsRead++;
    return Promise.resolve(this.documents);
  }
}

function embedder() {
  const calls: (readonly string[])[] = [];
  const embedDocuments = (texts: readonly string[]) => {
    calls.push(texts);
    return Promise.resolve({
      vectors: texts.map((t) => Float32Array.from(t.includes("vault") ? [1, 0, 0] : [0, 1, 0])),
      tokens: texts.length,
      costUsd: usd(0),
      usage: [],
    });
  };
  return { calls, embedDocuments };
}

let cluster: FakeCluster;
beforeEach(async () => {
  cluster = new FakeCluster();
  await migrateOnRequester(cluster, { dimensions: 3 });
});
const source = () => new Probe(cluster, { dimensions: 3 });
const writes = () => cluster.log.filter((l) => l.path === "/_bulk" || l.method === "PUT").length;

describe("an unchanged re-index (AC3)", () => {
  it("makes zero embedding calls and zero writes, and reports every document skipped", async () => {
    const s = source();
    s.documents = [
      { source: "a.md", text: "the vault door code is 4711" },
      { source: "b.md", text: "tyres soup" },
    ];
    const first = embedder();
    const one = await s.build(first.embedDocuments);
    expect(first.calls).toHaveLength(1);
    expect(one).toMatchObject({ documents: 2, chunks: 2, skipped: 0 });
    const before = writes();
    const second = embedder();
    const two = await s.build(second.embedDocuments);
    expect(second.calls).toHaveLength(0);
    expect(writes()).toBe(before);
    expect(two).toMatchObject({ documents: 2, skipped: 2, costUsd: usd(0) });
  });

  it("embeds only the chunk whose text changed and reuses the stored vector of the others", async () => {
    const s = source();
    s.documents = [
      { source: "a.md", text: "the vault door code is 4711" },
      { source: "b.md", text: "tyres soup" },
    ];
    await s.build();
    s.documents = [
      { source: "a.md", text: "the vault door code is 4711" },
      { source: "b.md", text: "tyres soup and bread" },
    ];
    const next = embedder();
    const report = await s.build(next.embedDocuments);
    expect(next.calls).toEqual([["tyres soup and bread"]]);
    expect(report.skipped).toBe(1);
    const chunks = cluster.docsOf("agboss_rag_chunks").filter((d) => d.record_kind === "chunk");
    const vault = chunks.find(
      (d) =>
        d.source_id === "a.md" &&
        d.scope_generation === Math.max(...chunks.map((c) => Number(c.scope_generation))),
    );
    expect(vault?.embedding).toEqual([1, 0, 0]);
  });
});

describe("reader atomicity (AC4)", () => {
  it("a reader during a build, between its _bulk and its pointer swap, sees the whole old generation and none of the new", async () => {
    const s = source();
    s.documents = [{ source: "old.md", text: "vault door code" }];
    await s.build();
    s.documents = [
      { source: "new1.md", text: "vault fresh one" },
      { source: "new2.md", text: "vault fresh two" },
    ];
    let during: Awaited<ReturnType<Probe["run"]>> | undefined;
    // hold the swap: the staged chunks exist, the pointer is the old one
    cluster.before = async (request) => {
      if (request.method === "PUT" && request.path.includes("/_doc/")) {
        cluster.before = () => undefined;
        during = await s.run("vault", [1, 0, 0]);
      }
    };
    await s.build();
    expect(during?.results.map((r) => r.source)).toEqual(["old.md"]);
    const after = await s.run("vault", [1, 0, 0]);
    expect(after.results.map((r) => r.source).sort()).toEqual(["new1.md", "new2.md"]);
  });

  it("keeps the previous generation one build and deletes older ones", async () => {
    const s = source();
    for (const text of ["vault one", "vault two", "vault three"]) {
      s.documents = [{ source: "a.md", text }];
      await s.build();
    }
    const chunks = cluster.docsOf("agboss_rag_chunks").filter((d) => d.record_kind === "chunk");
    expect(chunks).toHaveLength(2);
    expect(new Set(chunks.map((c) => c.text))).toEqual(new Set(["vault two", "vault three"]));
  });

  it("a second build that loses the swap throws OpenSearchConcurrentIndexError and removes only its own chunks", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault base" }];
    await s.build();
    const loser = source();
    loser.documents = [{ source: "a.md", text: "vault loser" }];
    const winner = source();
    winner.documents = [{ source: "a.md", text: "vault winner" }];
    let won = false;
    cluster.before = async (request) => {
      if (!won && request.method === "PUT" && request.path.includes("/_doc/")) {
        won = true;
        cluster.before = () => undefined;
        await winner.build();
      }
    };
    await expect(loser.build()).rejects.toBeInstanceOf(OpenSearchConcurrentIndexError);
    const texts = cluster
      .docsOf("agboss_rag_chunks")
      .filter((d) => d.record_kind === "chunk")
      .map((d) => d.text);
    expect(texts).not.toContain("vault loser");
    expect(texts).toContain("vault winner");
    expect((await s.run("vault", [1, 0, 0])).results.map((r) => r.text)).toEqual(["vault winner"]);
  });

  it("an aborted build leaves the previous generation active and stages nothing behind", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault old" }];
    await s.build();
    s.documents = [{ source: "a.md", text: "vault new" }];
    const abort = new AbortController();
    cluster.before = (request) => {
      if (request.path.endsWith("/_refresh")) abort.abort(new Error("stop"));
    };
    await expect(s.build(embedder().embedDocuments, abort.signal)).rejects.toThrow("stop");
    cluster.before = () => undefined;
    expect((await s.run("vault", [1, 0, 0])).results.map((r) => r.text)).toEqual(["vault old"]);
    const chunks = cluster.docsOf("agboss_rag_chunks").filter((d) => d.record_kind === "chunk");
    expect(chunks.map((c) => c.text)).toEqual(["vault old"]);
  });
});

describe("generations", () => {
  it("a new generation is above the active one and differs between builds that start from the same one", () => {
    const picks = new Set(Array.from({ length: 200 }, () => nextGenerationOf(7)));
    expect([...picks].every((g) => g > 7)).toBe(true);
    expect(picks.size).toBe(200);
  });
});

describe("visibility", () => {
  it("makes the staged chunks visible with one _refresh, and polls nothing (Serverless is unsupported)", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault door" }];
    await s.build();
    expect(cluster.count("/_refresh")).toBe(1);
    expect(cluster.count("/_count")).toBe(0);
    const deletes = cluster.log.filter((l) => l.path.endsWith("_delete_by_query"));
    expect(deletes.every((d) => d.query?.refresh === true)).toBe(true);
  });
});

describe("embedded vectors", () => {
  it("a vector of another length fails the build with OpenSearchInvalidDimensionsError and writes nothing", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault door" }];
    const wrong = () =>
      Promise.resolve({
        vectors: [Float32Array.from([1, 2])],
        tokens: 1,
        costUsd: usd(0),
        usage: [],
      });
    await expect(s.build(wrong)).rejects.toBeInstanceOf(OpenSearchInvalidDimensionsError);
    expect(cluster.docsOf("agboss_rag_chunks")).toHaveLength(0);
  });
});

/** The chunks of the newest generation of the scope, in source order. */
const newest = () => {
  const chunks = cluster.docsOf("agboss_rag_chunks").filter((d) => d.record_kind === "chunk");
  const top = Math.max(...chunks.map((c) => Number(c.scope_generation)));
  return chunks
    .filter((c) => c.scope_generation === top)
    .sort((a, b) =>
      `${String(a.source_id)}${String(a.chunk_index)}`.localeCompare(
        `${String(b.source_id)}${String(b.chunk_index)}`,
      ),
    );
};
const pointers = () =>
  cluster.docsOf("agboss_rag_chunks").filter((d) => d.record_kind === "pointer");
const deletes = () => cluster.log.filter((l) => l.path.endsWith("_delete_by_query")).length;

describe("a change that is not a new text", () => {
  const base: RagDocument = {
    source: "a.md",
    text: "the vault door code is 4711",
    title: "Vault",
    url: "https://x/vault",
    metadata: { team: "ops", level: 1 },
  };

  it.each([
    ["the title", { title: "Vault 2" }],
    ["the url", { url: "https://x/vault2" }],
    ["the metadata", { metadata: { team: "ops", level: 2 } }],
    ["a metadata key", { metadata: { team: "ops", level: 1, extra: true } }],
  ] as const)(
    "%s alone republishes the chunk with its stored vector and embeds nothing",
    async (_what, change) => {
      const s = source();
      s.documents = [base];
      await s.build();
      const before = writes();
      s.documents = [{ ...base, ...change }];
      const next = embedder();
      const report = await s.build(next.embedDocuments);
      expect(next.calls).toHaveLength(0);
      expect(writes()).toBeGreaterThan(before);
      expect(report).toMatchObject({ documents: 1, chunks: 1, skipped: 0 });
      const [chunk] = newest();
      expect(chunk).toMatchObject({ ...change, embedding: [1, 0, 0] });
    },
  );

  it("the same title, url and metadata, as another object, writes nothing", async () => {
    const s = source();
    s.documents = [base];
    await s.build();
    const before = writes();
    s.documents = [{ ...base, metadata: { team: "ops", level: 1 } }];
    const report = await s.build();
    expect(writes()).toBe(before);
    expect(report.skipped).toBe(1);
  });
});

describe("a scope that shrinks or grows", () => {
  const two = { source: "a.md", text: "# One\nvault one\n\n# Two\nvault two" };
  const one = { source: "a.md", text: "# One\nvault one" };
  const other = { source: "b.md", text: "tyres soup" };

  it("a document that lost a chunk is republished and not skipped, the rest is skipped, nothing is embedded", async () => {
    const s = source();
    s.documents = [two, other];
    await s.build();
    s.documents = [one, other];
    const next = embedder();
    const report = await s.build(next.embedDocuments);
    expect(next.calls).toHaveLength(0);
    expect(report).toMatchObject({ documents: 2, chunks: 2, skipped: 1 });
    expect(newest().map((c) => `${String(c.source_id)}#${String(c.chunk_index)}`)).toEqual([
      "a.md#0",
      "b.md#0",
    ]);
  });

  it("a document that is gone is gone from the new generation", async () => {
    const s = source();
    s.documents = [one, other];
    await s.build();
    s.documents = [one];
    await s.build();
    expect(newest().map((c) => c.source_id)).toEqual(["a.md"]);
  });

  it("a document that grew a chunk is republished and not skipped", async () => {
    const s = source();
    s.documents = [one, other];
    await s.build();
    s.documents = [two, other];
    const report = await s.build();
    expect(report.skipped).toBe(1);
    expect(newest()).toHaveLength(3);
  });

  it("the first build of an empty scope still makes its pointer, and a second one writes nothing", async () => {
    const s = source();
    s.documents = [];
    expect(await s.build()).toMatchObject({ documents: 0, chunks: 0, skipped: 0 });
    expect(pointers()).toHaveLength(1);
    expect(Number(pointers()[0]?.active_generation)).toBeGreaterThan(0);
    const before = writes();
    await s.build();
    expect(writes()).toBe(before);
  });

  it("deletes nothing on a scope's first build, and the generations before the previous on a later one", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault one" }];
    await s.build();
    expect(deletes()).toBe(0);
    s.documents = [{ source: "a.md", text: "vault two" }];
    await s.build();
    expect(deletes()).toBe(1);
  });
});

describe("an aborted call", () => {
  const aborted = (() => {
    const stop = new AbortController();
    stop.abort(new Error("stopped"));
    return stop.signal;
  })();
  const half = { tenantId: "only-a-tenant" };

  it("stops before it reads the scope, or its documents, or asks the cluster", async () => {
    const s = source();
    await expect(s.retrieveFor(half, aborted)).rejects.toThrow("stopped");
    await expect(s.armsFor(half, aborted)).rejects.toThrow("stopped");
    await expect(s.buildFor(half, aborted)).rejects.toThrow("stopped");
    expect(s.documentsRead).toBe(0);
    expect(cluster.log.filter((l) => l.path !== "/agboss_rag_chunks")).toHaveLength(0);
  });

  it("stops after reading the stored chunks, before it pays for an embedding", async () => {
    const seed = source();
    seed.documents = [{ source: "a.md", text: "vault one" }];
    await seed.build();
    const stop = new AbortController();
    const stopping: OpenSearchRequester = {
      request: async (request) => {
        const answer = await cluster.request(request);
        if (request.path.endsWith("/_search")) stop.abort(new Error("stopped"));
        return answer;
      },
    };
    const s = new Probe(stopping, { dimensions: 3 });
    s.documents = [{ source: "a.md", text: "vault two" }];
    const calls = embedder();
    await expect(s.build(calls.embedDocuments, stop.signal)).rejects.toThrow("stopped");
    expect(calls.calls).toHaveLength(0);
  });

  it("stops after the embedding, before it stages a thing or cleans up one", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault one" }];
    const stop = new AbortController();
    const calls = embedder();
    const embed = async (texts: readonly string[]) => {
      const answer = await calls.embedDocuments(texts);
      stop.abort(new Error("stopped"));
      return answer;
    };
    const before = cluster.log.length;
    const written = writes();
    await expect(s.build(embed, stop.signal)).rejects.toThrow("stopped");
    // the pointer was read, and nothing else was asked of the cluster
    expect(cluster.log.slice(before).map((l) => l.method)).toEqual(["GET"]);
    expect(writes()).toBe(written);
    expect(deletes()).toBe(0);
  });
});

describe("a scope's key", () => {
  it("is both a tenant and a scope id, or neither: any other is refused naming that", async () => {
    const s = source();
    for (const key of [
      { tenantId: "t" },
      { scopeId: "s" },
      { tenantId: "", scopeId: "s" },
      { tenantId: "t", scopeId: "" },
    ]) {
      const failure = await s.buildFor(key).catch((e: unknown) => e);
      expect(failure).toBeInstanceOf(TypeError);
      expect((failure as Error).message).toBe(
        "OpenSearchHybridRagSource: a scope names its tenant and its id (non-empty), or neither (shared)",
      );
    }
  });

  it("neither is the shared corpus: its rows have an empty tenant and an empty scope, under the class's corpus", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault one" }];
    await s.buildFor({});
    const [chunk] = newest();
    expect(chunk).toMatchObject({ corpus_name: "Probe", tenant_id: "", scope_id: "" });
    expect(pointers()[0]).toMatchObject({ corpus_name: "Probe", tenant_id: "", scope_id: "" });
  });

  it("a pair is that tenant's scope", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault one" }];
    await s.buildFor({ tenantId: "acme", scopeId: "docs" });
    expect(newest()[0]).toMatchObject({ tenant_id: "acme", scope_id: "docs" });
  });
});

describe("the source's own facts", () => {
  it("serves BM25 and full text, dense up to 16000 in three similarities, and a metadata filter", () => {
    expect(OpenSearchHybridRagSource.capabilities).toEqual({
      lexical: ["bm25", "full-text"],
      dense: { maxDimensions: 16_000, similarities: ["cosine", "dot", "l2"] },
      metadataFilter: true,
    });
  });

  it("reads a scope's documents from options.directory, and says so when there is none", async () => {
    class Bare extends OpenSearchHybridRagSource {
      build() {
        return this.index({ ...scope, signal, embedDocuments: embedder().embedDocuments });
      }
    }
    await expect(new Bare(cluster, { dimensions: 3 }).build()).rejects.toThrow(
      "OpenSearchHybridRagSource: index() reads a scope's documents from options.directory — give one, or override documentsOf",
    );
  });

  it("the fingerprint holds the chunk length: the default is 800, another length is another fingerprint", async () => {
    const s = source();
    s.documents = [{ source: "a.md", text: "vault one" }];
    await s.build();
    const byDefault = await s.fingerprint();
    const explicit = await new Probe(cluster, { dimensions: 3, maxChunkLength: 800 }).fingerprint();
    const shorter = await new Probe(cluster, { dimensions: 3, maxChunkLength: 400 }).fingerprint();
    expect(explicit).toBe(byDefault);
    expect(shorter).not.toBe(byDefault);
  });
});
