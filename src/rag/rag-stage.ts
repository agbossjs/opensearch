import { randomInt } from "node:crypto";
import { seconds } from "@agboss/core/units";
import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { OpenSearchConcurrentIndexError, OpenSearchResponseError } from "../errors.js";
import { scopeTerms, type Chunk } from "./rag-chunks.js";
import type { ScopeRows } from "./rag-query.js";
import type { ScopePointer } from "./rag-pointer.js";
import { chunkIdOf, pointerIdOf, type RagIndexShape } from "./rag-schema.js";

/**
 * The writes of a build (agbossjs/agboss#701): the new generation staged by `_bulk`, made visible, published by the
 * pointer's compare-and-set, and the superseded generations deleted.
 */

/** The most a generation jumps above the active one: 2^30, so a scope takes millions of builds before 2^53. */
const GENERATION_JUMP = 2 ** 30;

/**
 * A new generation: above `active`, unique to this build (two concurrent builds pick one number with a chance of 2^-30).
 * No clock: a skewed or stalled one could never make two builds share it.
 */
export function nextGenerationOf(active: number): number {
  return active + 1 + randomInt(GENERATION_JUMP);
}

const BULK_BATCH = 200;
const VISIBLE_POLL_MS = 250;
const VISIBLE_BOUND_MS = 30_000;

export function chunkLines(
  shape: RagIndexShape,
  rows: ScopeRows,
  generation: number,
  chunks: readonly (Chunk & { readonly vector: readonly number[] })[],
): unknown[] {
  return chunks.flatMap((c) => [
    {
      index: {
        _index: shape.indexName,
        _id: chunkIdOf(rows.corpus, rows.tenantId, rows.scopeId, generation, c.source, c.index),
      },
    },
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
export async function staged(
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

const Count = z.object({ count: z.number() });

/** The staged chunks made visible to search: a refresh, or (Serverless has none) a poll of their count. */
export async function visible(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  staged: { readonly generation: number; readonly expected: number },
  signal: AbortSignal,
): Promise<void> {
  if (!requester.isServerless) {
    await requester.request({ method: "POST", path: pathOf(shape.indexName, "_refresh"), signal });
    return;
  }
  const { clock } = requester;
  if (clock === undefined)
    throw new OpenSearchResponseError(
      "Serverless has no _refresh: the connection needs the application's Clock (deps: [Clock]) to wait for the staged chunks",
    );
  const deadline = clock.monotonicNow() + VISIBLE_BOUND_MS;
  for (;;) {
    const response = await requester.request({
      method: "POST",
      path: pathOf(shape.indexName, "_count"),
      body: { query: { bool: { filter: scopeTerms(rows, staged.generation) } } },
      signal,
    });
    if (Count.parse(response.body).count >= staged.expected) return;
    if (clock.monotonicNow() > deadline)
      throw new OpenSearchResponseError("the staged chunks did not become visible in time");
    await clock.sleep(seconds(VISIBLE_POLL_MS / 1000), signal);
    signal.throwIfAborted();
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

/** The pointer swapped to `generation` by compare-and-set; another build's win removes nothing here and throws. */
export async function swapped(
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
