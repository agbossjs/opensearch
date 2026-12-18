import type { ResolvedRagRetrievalPolicy } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { beforeEach, describe, expect, it } from "vitest";
import {
  OpenSearchConcurrentIndexError,
  OpenSearchInvalidDimensionsError,
} from "../../src/errors.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import type { RagDocument } from "../../src/rag/rag-documents.js";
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
  protected override documentsOf(): Promise<readonly RagDocument[]> {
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

describe("Serverless", () => {
  it("polls the staged chunks' count in place of _refresh", async () => {
    cluster.isServerless = true;
    const s = source();
    s.documents = [{ source: "a.md", text: "vault door" }];
    await s.build();
    expect(cluster.count("/_refresh")).toBe(0);
    expect(cluster.count("/_count")).toBeGreaterThan(0);
    const deletes = cluster.log.filter((l) => l.path.endsWith("_delete_by_query"));
    expect(deletes.every((d) => d.query?.refresh === false)).toBe(true);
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
