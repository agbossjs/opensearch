import { isDeepStrictEqual } from "node:util";
import type { EmbeddedBatch } from "@agboss/core/rag";
import type { OpenSearchRequester } from "../connection/requester.js";
import {
  chunksOf,
  keyOfChunk,
  scopeDigestOf,
  storedOf,
  vectorsOf,
  type Chunk,
  type StoredChunk,
} from "./rag-chunks.js";
import type { RagDocument } from "./rag-documents.js";
import { pointerOf, type ScopePointer } from "./rag-pointer.js";
import type { ScopeRows } from "./rag-query.js";
import type { RagIndexShape } from "./rag-schema.js";
import {
  chunkLines,
  deletedGenerations,
  nextGenerationOf,
  staged,
  swapped,
  visible,
} from "./rag-stage.js";

/**
 * One scope's index build of `OpenSearchHybridRagSource` (agbossjs/agboss#701), reader-atomic with no transaction:
 *
 * 1. the active generation's chunks are read; only a chunk whose text changed (its SHA-256) is embedded, through the
 *    pipeline's `embedDocuments` (charged once, by the core) — an unchanged scope makes no embedding call and no write;
 * 2. every chunk of the new scope is staged under a NEW `scope_generation`, `_bulk`-written and made visible;
 * 3. the scope's pointer document is swapped to the new generation with `if_seq_no` / `if_primary_term` (or created, for a
 *    scope's first build) — the one instant readers switch from the old snapshot to the whole new one;
 * 4. generations older than the previous one are deleted (the previous stays one build, for a reader that read the
 *    pointer just before the swap).
 *
 * A generation is the active one plus 1 plus a random number below 2^30, unique per build: two builds never stage into one
 * generation, so the one that loses the swap removes only its own chunks.
 */

/** What a build is asked for. */
export interface IndexBuild {
  readonly documents: readonly RagDocument[];
  readonly maxChunkLength: number;
  readonly embed: ((texts: readonly string[]) => Promise<EmbeddedBatch>) | undefined;
  readonly signal: AbortSignal;
}

/** What a build did. */
export interface BuildReport {
  readonly documents: number;
  readonly chunks: number;
  readonly skipped: number;
}

/** A chunk and the vector of its stored row when its text is unchanged (`undefined`: it is to be embedded). */
interface Planned {
  readonly chunk: Chunk;
  readonly reused: readonly number[] | undefined;
}

/** What of the documents differs from the stored chunks: new text (to embed), or the same text with another title, url or metadata. */
function changesOf(chunks: readonly Chunk[], stored: ReadonlyMap<string, StoredChunk>) {
  const plan: Planned[] = [];
  const touched: Chunk[] = [];
  for (const chunk of chunks) {
    const row = stored.get(keyOfChunk(chunk.source, chunk.index));
    if (row?.sha !== chunk.sha) {
      plan.push({ chunk, reused: undefined });
      continue;
    }
    plan.push({ chunk, reused: row.embedding });
    if (
      row.title !== chunk.title ||
      row.url !== chunk.url ||
      !isDeepStrictEqual(row.metadata, chunk.metadata)
    )
      touched.push(chunk);
  }
  const toEmbed = plan.filter((p) => p.reused === undefined).map((p) => p.chunk);
  return { toEmbed, touched, plan };
}

/** Every chunk with its vector: freshly embedded (in order), or the stored one of an unchanged chunk. */
function withVectorsOf(plan: readonly Planned[], vectors: readonly Float32Array[]) {
  const fresh = vectors.values();
  return plan.map(({ chunk, reused }) => {
    if (reused !== undefined) return { ...chunk, vector: [...reused] };
    // Stryker disable next-line ArrayDeclaration: `vectorsOf` checked one vector per chunk to embed, so the iterator is never spent here
    return { ...chunk, vector: Array.from(fresh.next().value ?? []) };
  });
}

/** What a build publishes: its staged lines, its generation and the pointer it replaces. */
interface Publication {
  readonly shape: RagIndexShape;
  readonly rows: ScopeRows;
  readonly pointer: ScopePointer | undefined;
  readonly generation: number;
  readonly chunks: readonly Chunk[];
  readonly lines: readonly unknown[];
}

/** Stages, shows and swaps in a generation; a failure removes this build's chunks only (no reader ever saw them). */
async function published(
  requester: OpenSearchRequester,
  p: Publication,
  signal: AbortSignal,
): Promise<void> {
  const { shape, rows, generation } = p;
  try {
    await staged(requester, shape, p.lines, signal);
    await visible(requester, shape, signal);
    await swapped(
      requester,
      shape,
      rows,
      p.pointer,
      generation,
      scopeDigestOf(rows, p.chunks),
      signal,
    );
  } catch (error) {
    await deletedGenerations(requester, shape, rows, { gte: generation, lte: generation }).catch(
      () => undefined,
    );
    throw error;
  }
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
  const { toEmbed, touched, plan } = changesOf(chunks, stored);
  const report = skippedOf(build.documents, chunks, stored, [...toEmbed, ...touched]);
  // nothing changed (and no chunk has gone): not one embedding call, not one write
  const unchanged = toEmbed.length === 0 && touched.length === 0 && stored.size === chunks.length;
  if (unchanged && pointer !== undefined) return report;
  signal.throwIfAborted();
  const texts = toEmbed.map((c) => c.text);
  const vectors = await vectorsOf(texts, shape.dimensions, build.embed);
  signal.throwIfAborted();
  const active = pointer?.generation ?? 0;
  const generation = nextGenerationOf(active);
  const lines = chunkLines(shape, rows, generation, withVectorsOf(plan, vectors));
  await published(requester, { shape, rows, pointer, generation, chunks, lines }, signal);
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
