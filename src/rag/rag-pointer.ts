import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { OpenSearchResponseError } from "../errors.js";
import type { ScopeRows } from "./rag-query.js";
import { pointerIdOf, type RagIndexShape } from "./rag-schema.js";

/**
 * A scope's pointer document (agbossjs/agboss#701): its active generation, and the version a swap compares. A reader reads
 * the generation the pointer names, so it sees all of a build or none of it.
 */

const Pointer = z.object({
  _source: z.object({ active_generation: z.number() }).loose(),
  _seq_no: z.number(),
  _primary_term: z.number(),
});

/** A scope's pointer: its active generation and the version a swap compares. */
export interface ScopePointer {
  readonly generation: number;
  readonly seqNo: number;
  readonly primaryTerm: number;
}

/** The scope's pointer, or `undefined` when the scope was never indexed (or was erased). */
export async function pointerOf(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  rows: ScopeRows,
  signal?: AbortSignal,
): Promise<ScopePointer | undefined> {
  const response = await requester.request({
    method: "GET",
    path: pathOf(shape.indexName, "_doc", pointerIdOf(rows.corpus, rows.tenantId, rows.scopeId)),
    accept: [404],
    ...(signal === undefined ? {} : { signal }),
  });
  if (response.status === 404) return undefined;
  const parsed = Pointer.safeParse(response.body);
  if (!parsed.success)
    throw new OpenSearchResponseError("a pointer document has an unexpected shape");
  return {
    generation: parsed.data._source.active_generation,
    seqNo: parsed.data._seq_no,
    primaryTerm: parsed.data._primary_term,
  };
}
