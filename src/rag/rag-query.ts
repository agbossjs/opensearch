/**
 * The queries of `OpenSearchHybridRagSource` (agbossjs/opensearch#1): each arm is keyed on the exact `keyword` fields
 * (corpus, tenant, scope id, generation) and filters INSIDE the kNN clause, so a scope's filter never starves the HNSW
 * candidates of another tenant's vectors. Each arm's order is the score, then (source, chunk) byte-wise.
 */

export type MetadataValue = string | number | boolean | null;

/** A scope's rows: (corpus, tenant, scope id); `""` and `""` are the shared corpus. */
export interface ScopeRows {
  readonly corpus: string;
  readonly tenantId: string;
  readonly scopeId: string;
}

const METADATA_KEY = /^[A-Za-z0-9_-]{1,64}$/u;

/** One filter entry as a clause: a string, number or boolean is an exact `term`; `null` means the key is absent. */
function clauseOf(key: string, value: unknown): Record<string, unknown> {
  if (!METADATA_KEY.test(key))
    throw new TypeError(
      `OpenSearchHybridRagSource: a filter key is 1 to 64 letters, digits, _ or -, not "${key}"`,
    );
  const field = `metadata.${key}`;
  if (value === null) return { bool: { must_not: [{ exists: { field } }] } };
  if (
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  )
    return { term: { [field]: value } };
  throw new TypeError(
    `OpenSearchHybridRagSource: the filter value of "${key}" is a string, a finite number, a boolean or null`,
  );
}

/** The filter's clauses. */
export function metadataFiltersOf(filter: unknown): readonly Record<string, unknown>[] {
  if (filter === undefined || filter === null) return [];
  if (typeof filter !== "object" || Array.isArray(filter))
    throw new TypeError(
      "OpenSearchHybridRagSource: a filter is an object of metadata keys and values",
    );
  return Object.entries(filter).map(([key, value]) => clauseOf(key, value));
}

/** The scope's pre-filter of one generation, with the metadata filter. */
export function scopeFilterOf(
  rows: ScopeRows,
  generation: number,
  filter: unknown,
): readonly Record<string, unknown>[] {
  return [
    { term: { record_kind: "chunk" } },
    { term: { corpus_name: rows.corpus } },
    { term: { tenant_id: rows.tenantId } },
    { term: { scope_id: rows.scopeId } },
    { term: { scope_generation: generation } },
    ...metadataFiltersOf(filter),
  ];
}

const ARM_SORT = [{ _score: "desc" }, { source_id: "asc" }, { chunk_index: "asc" }] as const;
const SOURCE = ["source_id", "chunk_index", "text", "title", "url", "metadata"] as const;

/** The lexical arm: BM25 `match` of the query's words (OR), best `size` first. */
export function lexicalBody(
  query: string,
  filter: readonly Record<string, unknown>[],
  size: number,
): Record<string, unknown> {
  return {
    size,
    _source: SOURCE,
    query: { bool: { must: [{ match: { text: { query, operator: "or" } } }], filter } },
    sort: ARM_SORT,
  };
}

/** The dense arm: the `k` nearest vectors among the scope's, filtered inside the HNSW search. */
export function knnBody(
  vector: Float32Array,
  filter: readonly Record<string, unknown>[],
  size: number,
): Record<string, unknown> {
  return {
    size,
    _source: SOURCE,
    query: {
      knn: { embedding: { vector: Array.from(vector), k: size, filter: { bool: { filter } } } },
    },
    sort: ARM_SORT,
  };
}

/** A custom server-side pipeline's query: both arms under one `hybrid` query. */
export function hybridBody(
  lexical: Record<string, unknown>,
  dense: Record<string, unknown>,
  size: number,
): Record<string, unknown> {
  return {
    size,
    _source: SOURCE,
    query: { hybrid: { queries: [lexical.query, dense.query] } },
  };
}
