import { randomInt } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import type { EmbeddedBatch } from "@agboss/core/rag";
import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import {
  OpenSearchConcurrentIndexError,
  OpenSearchInvalidDimensionsError,
  OpenSearchResponseError,
} from "../errors.js";
import { chunkMarkdown, sha256Of, type RagDocument } from "./rag-documents.js";
import { pointerOf, type ScopePointer } from "./rag-retrieve.js";
import type { ScopeRows } from "./rag-query.js";
import { chunkIdOf, hashOf, pointerIdOf, type RagIndexShape } from "./rag-schema.js";

/**
 * One scope's index build of `OpenSearchHybridRagSource` (agbossjs/opensearch#1), reader-atomic with no transaction:
 *
 * 1. the active generation's chunks are read; only a chunk whose text changed (its SHA-256) is embedded, through the
 *    pipeline's `embedDocuments` (charged once, by the core) — an unchanged scope makes no embedding call and no write;
 * 2. every chunk of the new scope is staged under a NEW `scope_generation`, `_bulk`-written and made visible;
 * 3. the scope's pointer document is swapped to the new generation with `if_seq_no` / `if_primary_term` (or created, for a
 *    scope's first build) — the one instant readers switch from the old snapshot to the whole new one;
 * 4. generations older than the previous one are deleted (the previous stays one build, for a reader that read the
 *    pointer just before the swap).
 *
 * A generation is `now() * 4096 + random(4096)`, unique per build: two builds never stage into one generation, so the one
 * that loses the swap removes only its own chunks. It is always above the active one.
 */

/** One chunk as the index keeps it. */
interface Chunk {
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

interface StoredChunk {
  readonly sha: string;
  readonly title: string | null;
  readonly url: string | null;
  readonly metadata: unknown;
  readonly embedding: readonly number[];
}

const keyOfChunk = (source: string, index: number): string => JSON.stringify([source, index]);

/** Every document's chunks, numbered from 0 per document. */
function chunksOf(documents: readonly RagDocument[], max: number): readonly Chunk[] {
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
async function storedOf(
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
        _source: ["source_id", "chunk_index", "content_sha256", "title", "url", "metadata", "embedding"],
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

const scopeTerms = (rows: ScopeRows, generation: number): readonly Record<string, unknown>[] => [
  { term: { record_kind: "chunk" } },
  { term: { corpus_name: rows.corpus } },
  { term: { tenant_id: rows.tenantId } },
  { term: { scope_id: rows.scopeId } },
  { term: { scope_generation: generation } },
];

/** The vectors of `texts`, each checked: one per text, of the index's length, finite. */
async function vectorsOf(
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

/** What a build is asked for. */
export interface IndexBuild {
  readonly documents: readonly RagDocument[];
  readonly maxChunkLength: number;
  readonly embed: ((texts: readonly string[]) => Promise<EmbeddedBatch>) | undefined;
  readonly signal: AbortSignal;
  /** The wall clock, in ms (a test's own). */
  readonly now?: () => number;
  /** A hook between staging and the swap (a test holds a build there). */
  readonly beforeSwap?: () => Promise<void>;
}

/** What a build did. */
export interface BuildReport {
  readonly documents: number;
  readonly chunks: number;
  readonly skipped: number;
}

/** A new generation: above `active`, unique to this build. */
export function nextGenerationOf(active: number, now: number): number {
  return Math.max(active + 1, Math.floor(now) * 4096 + randomInt(4096));
}

const BULK_BATCH = 200;
const VISIBLE_POLL_MS = 250;
const VISIBLE_BOUND_MS = 30_000;

/** The scope's digest: what its chunks are, so a fingerprint changes exactly when a passage can. */
export const scopeDigestOf = (rows: ScopeRows, chunks: readonly Chunk[]): string =>
  hashOf([
    rows.corpus,
    rows.tenantId,
    rows.scopeId,
    chunks.map((c) => [c.source, c.index, c.sha, c.title, c.url, c.metadata]),
  ]);

function chunkLines(
  shape: RagIndexShape,
  rows: ScopeRows,
  generation: number,
  chunks: readonly (Chunk & { readonly vector: readonly number[] })[],
): unknown[] {
  return chunks.flatMap((c) => [
    { index: { _index: shape.indexName, _id: chunkIdOf(rows.corpus, rows.tenantId, rows.scopeId, generation, c.source, c.index) } },
    {
      record_kind: "chunk",
      corpus_name: rows.corpus,
      tenant_id: rows.tenantId,
      scope_id: rows.scopeId,
      scope_generation: generation,
      source_id: c.source,
      chunk_index: c.index,
      content_sha256: c.sha,
      text: c.text,
      ...(c.title === null ? {} : { title: c.title }),
      ...(c.url === null ? {} : { url: c.url }),
      ...(c.metadata === null ? {} : { metadata: c.metadata }),
      embedding: c.vector,
    },
  ]);
}

const BulkAnswer = z.object({ errors: z.boolean(), items: z.array(z.unknown()).optional() });

/** The staged chunks written in batches; a refused item fails the build. */
async function staged(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  lines: readonly unknown[],
  signal: AbortSignal,
): Promise<void> {
  for (let at = 0; at < lines.length; at += BULK_BATCH * 2) {
    signal.throwIfAborted();
    const response = await requester.request({
      method: "POST",
      path: "/_bulk",
      lines: lines.slice(at, at + BULK_BATCH * 2),
      signal,
    });
    const answer = BulkAnswer.parse(response.body);
    if (answer.errors)
      throw new OpenSearchResponseError(
        `_bulk refused a chunk of ${shape.indexName}: ${JSON.stringify((answer.items ?? []).find((i) => JSON.stringify(i).includes('"error"'))).slice(0, 300)}`,
      );
  }
}

const delay = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(signal.reason as Error);
      },
      { once: true },
    );
  });

const Count = z.object({ count: z.number() });

/** The staged chunks made visible to search: a refresh, or (Serverless has none) a poll of their count. */
async function visible(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  generation: number,
  expected: number,
  signal: AbortSignal,
): Promise<void> {
  if (!requester.isServerless) {
    await requester.request({ method: "POST", path: pathOf(shape.indexName, "_refresh"), signal });
    return;
  }
  const deadline = Date.now() + VISIBLE_BOUND_MS;
  for (;;) {
    const response = await requester.request({
      method: "POST",
      path: pathOf(shape.indexName, "_count"),
      body: { query: { bool: { filter: scopeTerms(rows, generation) } } },
      signal,
    });
    if (Count.parse(response.body).count >= expected) return;
    if (Date.now() > deadline)
      throw new OpenSearchResponseError("the staged chunks did not become visible in time");
    await delay(VISIBLE_POLL_MS, signal);
  }
}

/** Deletes a scope's chunks of generations in `range` (`conflicts: proceed`). */
export async function deletedGenerations(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  range: Readonly<Record<string, number>>,
  signal?: AbortSignal,
): Promise<number> {
  const response = await requester.request({
    method: "POST",
    path: pathOf(shape.indexName, "_delete_by_query"),
    query: { conflicts: "proceed", refresh: !requester.isServerless },
    body: {
      query: {
        bool: {
          filter: [
            { term: { record_kind: "chunk" } },
            { term: { corpus_name: rows.corpus } },
            { term: { tenant_id: rows.tenantId } },
            { term: { scope_id: rows.scopeId } },
            { range: { scope_generation: range } },
          ],
        },
      },
    },
    ...(signal === undefined ? {} : { signal }),
  });
  return z.object({ deleted: z.number() }).parse(response.body).deleted;
}

/** One build: the documents and chunks it has, and the documents it left as they were. */
export async function builtScope(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  build: IndexBuild,
): Promise<BuildReport> {
  const { signal } = build;
  const chunks = chunksOf(build.documents, build.maxChunkLength);
  const pointer = await pointerOf(requester, shape, rows, signal);
  const stored =
    pointer === undefined
      ? new Map<string, StoredChunk>()
      : await storedOf(requester, shape, rows, pointer.generation, signal);
  const rowOf = (c: Chunk): StoredChunk | undefined => stored.get(keyOfChunk(c.source, c.index));
  const toEmbed = chunks.filter((c) => rowOf(c)?.sha !== c.sha);
  const touched = chunks.filter((c) => {
    const row = rowOf(c);
    return (
      row?.sha === c.sha &&
      (row.title !== c.title || row.url !== c.url || !isDeepStrictEqual(row.metadata, c.metadata))
    );
  });
  const unchanged = toEmbed.length === 0 && touched.length === 0 && stored.size === chunks.length;
  const report = skippedOf(build.documents, chunks, stored, [...toEmbed, ...touched]);
  // nothing changed (and no chunk has gone): not one embedding call, not one write
  if (unchanged && pointer !== undefined) return report;
  signal.throwIfAborted();
  const vectors = await vectorsOf(
    toEmbed.map((c) => c.text),
    shape.dimensions,
    build.embed,
  );
  signal.throwIfAborted();
  const fresh = new Map(toEmbed.map((c, at) => [keyOfChunk(c.source, c.index), vectors[at]] as const));
  const withVectors = chunks.map((c) => ({
    ...c,
    vector: Array.from(fresh.get(keyOfChunk(c.source, c.index)) ?? rowOf(c)?.embedding ?? []),
  }));
  const active = pointer?.generation ?? 0;
  const generation = nextGenerationOf(active, (build.now ?? Date.now)());
  try {
    await staged(requester, shape, chunkLines(shape, rows, generation, withVectors), signal);
    await visible(requester, shape, rows, generation, chunks.length, signal);
    await build.beforeSwap?.();
    signal.throwIfAborted();
    await swapped(requester, shape, rows, pointer, generation, scopeDigestOf(rows, chunks), signal);
  } catch (error) {
    // this build's chunks only (its generation is its own): no reader ever saw them
    await deletedGenerations(requester, shape, rows, { gte: generation, lte: generation }).catch(
      () => undefined,
    );
    throw error;
  }
  // the previous generation stays one build: a reader that read the pointer just before the swap still finds it whole
  if (active > 0) await deletedGenerations(requester, shape, rows, { lt: active }, signal);
  return report;
}

/** The documents a build left as they were: none changed, and the chunk count the same. */
function skippedOf(
  documents: readonly RagDocument[],
  chunks: readonly Chunk[],
  stored: ReadonlyMap<string, StoredChunk>,
  changedChunks: readonly Chunk[],
): BuildReport {
  const kept = new Map<string, number>();
  for (const key of stored.keys()) {
    const source = (JSON.parse(key) as [string, number])[0];
    kept.set(source, (kept.get(source) ?? 0) + 1);
  }
  const counted = new Map<string, number>();
  for (const c of chunks) counted.set(c.source, (counted.get(c.source) ?? 0) + 1);
  const changed = new Set(changedChunks.map((c) => c.source));
  const skipped = documents.filter(
    (d) => !changed.has(d.source) && kept.get(d.source) === counted.get(d.source),
  ).length;
  return { documents: documents.length, chunks: chunks.length, skipped };
}

/** The pointer swapped to `generation` by compare-and-set; another build's win removes nothing here and throws. */
async function swapped(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  pointer: ScopePointer | undefined,
  generation: number,
  digest: string,
  signal: AbortSignal,
): Promise<void> {
  const response = await requester.request({
    method: "PUT",
    path: pathOf(shape.indexName, "_doc", pointerIdOf(rows.corpus, rows.tenantId, rows.scopeId)),
    query:
      pointer === undefined
        ? { op_type: "create" }
        : { if_seq_no: pointer.seqNo, if_primary_term: pointer.primaryTerm },
    body: {
      record_kind: "pointer",
      corpus_name: rows.corpus,
      tenant_id: rows.tenantId,
      scope_id: rows.scopeId,
      active_generation: generation,
      scope_digest: digest,
    },
    accept: [409],
    signal,
  });
  if (response.status === 409) throw new OpenSearchConcurrentIndexError();
}
