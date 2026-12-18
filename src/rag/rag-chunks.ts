import { createHash } from "node:crypto";
import type { EmbeddedBatch } from "@agboss/core/rag";
import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { OpenSearchInvalidDimensionsError } from "../errors.js";
import { chunkMarkdown, sha256Of, type RagDocument } from "./rag-documents.js";
import type { ScopeRows } from "./rag-query.js";
import type { RagIndexShape } from "./rag-schema.js";

/**
 * The chunks of one scope's build (agbossjs/agboss#701): the documents cut, the stored chunks of the active generation read
 * back (their vectors too, so an unchanged chunk is never embedded again), the vectors checked.
 */

/** One chunk as the index keeps it. */
export interface Chunk {
  readonly source: string;
  readonly index: number;
  readonly text: string;
  readonly sha: string;
  readonly title: string | null;
  readonly url: string | null;
  readonly metadata: Readonly<Record<string, unknown>> | null;
}

const Stored = z.object({
  _source: z.object({
    source_id: z.string(),
    chunk_index: z.number(),
    content_sha256: z.string(),
    title: z.string().nullish(),
    url: z.string().nullish(),
    metadata: z.record(z.string(), z.unknown()).nullish(),
    embedding: z.array(z.number()),
  }),
  sort: z.array(z.unknown()).optional(),
});
const StoredPage = z.object({ hits: z.object({ hits: z.array(Stored) }) });

export interface StoredChunk {
  readonly sha: string;
  readonly title: string | null;
  readonly url: string | null;
  readonly metadata: unknown;
  readonly embedding: readonly number[];
}

export const keyOfChunk = (source: string, index: number): string =>
  JSON.stringify([source, index]);

/** Every document's chunks, numbered from 0 per document. */
export function chunksOf(documents: readonly RagDocument[], max: number): readonly Chunk[] {
  return documents.flatMap((document) =>
    chunkMarkdown(document.text, max).map((text, index) => ({
      source: document.source,
      index,
      text,
      sha: sha256Of(text),
      title: document.title ?? null,
      url: document.url ?? null,
      metadata: document.metadata ?? null,
    })),
  );
}

const PAGE = 500;

/** The active generation's chunks as stored, by (source, chunk): read page by page with `search_after`. */
export async function storedOf(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  generation: number,
  signal: AbortSignal,
): Promise<ReadonlyMap<string, StoredChunk>> {
  const found = new Map<string, StoredChunk>();
  let after: unknown[] | undefined;
  for (;;) {
    const response = await requester.request({
      method: "POST",
      path: pathOf(shape.indexName, "_search"),
      signal,
      body: {
        size: PAGE,
        _source: [
          "source_id",
          "chunk_index",
          "content_sha256",
          "title",
          "url",
          "metadata",
          "embedding",
        ],
        query: { bool: { filter: scopeTerms(rows, generation) } },
        sort: [{ source_id: "asc" }, { chunk_index: "asc" }],
        ...(after === undefined ? {} : { search_after: after }),
      },
    });
    const { hits } = StoredPage.parse(response.body).hits;
    for (const hit of hits) {
      const s = hit._source;
      found.set(keyOfChunk(s.source_id, s.chunk_index), {
        sha: s.content_sha256,
        title: s.title ?? null,
        url: s.url ?? null,
        metadata: s.metadata ?? null,
        embedding: s.embedding,
      });
    }
    const last = hits.at(-1)?.sort;
    if (hits.length < PAGE || last === undefined) return found;
    after = last;
  }
}

export const scopeTerms = (
  rows: ScopeRows,
  generation: number,
): readonly Record<string, unknown>[] => [
  { term: { record_kind: "chunk" } },
  { term: { corpus_name: rows.corpus } },
  { term: { tenant_id: rows.tenantId } },
  { term: { scope_id: rows.scopeId } },
  { term: { scope_generation: generation } },
];

/** The vectors of `texts`, each checked: one per text, of the index's length, finite. */
export async function vectorsOf(
  texts: readonly string[],
  dimensions: number,
  embed: ((texts: readonly string[]) => Promise<EmbeddedBatch>) | undefined,
): Promise<readonly Float32Array[]> {
  if (texts.length === 0) return [];
  if (embed === undefined)
    throw new TypeError(
      "OpenSearchHybridRagSource: the index holds vectors — give the @Rag an embeddingModel (or a dense or hybrid retrieval) so the pipeline embeds the chunks",
    );
  const { vectors } = await embed(texts);
  if (vectors.length !== texts.length)
    throw new TypeError(
      `OpenSearchHybridRagSource: ${String(texts.length)} chunks were embedded into ${String(vectors.length)} vectors`,
    );
  for (const vector of vectors)
    if (vector.length !== dimensions || !vector.every((value) => Number.isFinite(value)))
      throw new OpenSearchInvalidDimensionsError(
        vector.length,
        "an embedded vector's length",
        `the index holds ${String(dimensions)} finite values per vector`,
      );
  return vectors;
}

/** The scope's digest: what its chunks are, so a fingerprint changes exactly when a passage can. */
export const scopeDigestOf = (rows: ScopeRows, chunks: readonly Chunk[]): string =>
  hashOf([
    rows.corpus,
    rows.tenantId,
    rows.scopeId,
    chunks.map((c) => [c.source, c.index, c.sha, c.title, c.url, c.metadata]),
  ]);

const hashOf = (parts: readonly unknown[]): string =>
  createHash("sha256").update(JSON.stringify(parts)).digest("hex");
