import { createHash } from "node:crypto";
import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import type { ScopeRows } from "./rag-query.js";
import type { RagIndexShape } from "./rag-schema.js";

/** What a source does to a whole scope or corpus (agbossjs/agboss#701): erase it, and name what it holds. */

const Deleted = z.object({ deleted: z.number() });

/**
 * Erases one scope of a tenant, or (no `scopeId`) every scope of it: the pointer documents first, so a reader finds an
 * empty scope at once, then the chunks, vectors included; how many chunks went. Never the shared corpus: the tenant is
 * never `""`.
 */
export async function erasedScope(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  tenant: ScopeRows,
  scopeId: string | undefined,
): Promise<number> {
  const scope = scopeId === undefined ? [] : [{ term: { scope_id: scopeId } }];
  const erase = async (kind: "pointer" | "chunk"): Promise<number> => {
    const response = await requester.request({
      method: "POST",
      path: pathOf(shape.indexName, "_delete_by_query"),
      query: { conflicts: "proceed", refresh: !requester.isServerless },
      body: {
        query: {
          bool: {
            filter: [
              { term: { record_kind: kind } },
              { term: { corpus_name: tenant.corpus } },
              { term: { tenant_id: tenant.tenantId } },
              ...scope,
            ],
          },
        },
      },
    });
    return Deleted.parse(response.body).deleted;
  };
  await erase("pointer");
  return erase("chunk");
}

const Digests = z.object({
  hits: z.object({
    hits: z.array(
      z.object({
        _source: z.object({
          scope_digest: z.string(),
          tenant_id: z.string(),
          scope_id: z.string(),
        }),
        sort: z.array(z.unknown()),
      }),
    ),
  }),
});

const PAGE = 500;

/** Every scope's digest of the corpus, in key order, read page by page. */
async function digestsOf(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  corpus: string,
): Promise<readonly string[]> {
  const digests: string[] = [];
  let after: unknown[] | undefined;
  for (;;) {
    const response = await requester.request({
      method: "POST",
      path: pathOf(shape.indexName, "_search"),
      body: {
        size: PAGE,
        _source: ["scope_digest", "tenant_id", "scope_id"],
        query: {
          bool: {
            filter: [{ term: { record_kind: "pointer" } }, { term: { corpus_name: corpus } }],
          },
        },
        sort: [{ tenant_id: "asc" }, { scope_id: "asc" }],
        ...(after === undefined ? {} : { search_after: after }),
      },
    });
    const { hits } = Digests.parse(response.body).hits;
    for (const { _source: s } of hits)
      digests.push(`${s.tenant_id}\u001f${s.scope_id}\u001f${s.scope_digest}`);
    const last = hits.at(-1)?.sort;
    if (hits.length < PAGE || last === undefined) return digests;
    after = last;
  }
}

/** The identity of what a corpus serves: every scope's digest, the index's shape and the chunk length. */
export async function fingerprintOf(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  corpus: string,
  maxChunkLength: number,
): Promise<string> {
  const digests = await digestsOf(requester, shape, corpus);
  const identity = JSON.stringify([
    [...digests].sort(),
    shape.dimensions,
    shape.similarity,
    shape.analyzer,
    maxChunkLength,
  ]);
  return createHash("sha256").update(identity).digest("hex");
}
