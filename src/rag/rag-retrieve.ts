import type {
  RagArmRetrievals,
  RagRetrieval,
  RagRetrieveOptions,
  RagSearchResultDto,
  ResolvedRagDense,
  ResolvedRagRetrievalPolicy,
} from "@agboss/core/rag";
import { fuseRetrievals } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { z } from "zod";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { OpenSearchResponseError } from "../errors.js";
import {
  hybridBody,
  knnBody,
  lexicalBody,
  scopeFilterOf,
  type ScopeRows,
} from "./rag-query.js";
import { pointerIdOf, type RagIndexShape } from "./rag-schema.js";

/**
 * One retrieval of `OpenSearchHybridRagSource`: the scope's pointer document names the generation to read (none: an
 * empty scope), and each arm reads that generation only — a complete snapshot of a build, before or after it, never half.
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
  if (!parsed.success) throw new OpenSearchResponseError("a pointer document has an unexpected shape");
  return {
    generation: parsed.data._source.active_generation,
    seqNo: parsed.data._seq_no,
    primaryTerm: parsed.data._primary_term,
  };
}

const Hit = z.object({
  _score: z.number().nullable().optional(),
  _source: z.object({
    source_id: z.string(),
    chunk_index: z.number(),
    text: z.string(),
    title: z.string().nullish(),
    url: z.string().nullish(),
    metadata: z
      .record(z.string(), z.union([z.string(), z.number(), z.boolean(), z.null()]))
      .nullish(),
  }),
});
const Hits = z.object({ hits: z.object({ hits: z.array(z.unknown()) }) });

/** A hit as a result: its id `${source}#${chunkIndex}`, the source it cites, its text and score. */
export function resultOf(raw: unknown): RagSearchResultDto {
  const hit = Hit.parse(raw);
  const s = hit._source;
  return {
    id: `${s.source_id}#${String(s.chunk_index)}`,
    source: s.source_id,
    text: s.text,
    score: hit._score ?? 0,
    ...(s.title == null ? {} : { title: s.title }),
    ...(s.url == null ? {} : { url: s.url }),
    ...(s.metadata == null || Object.keys(s.metadata).length === 0 ? {} : { metadata: s.metadata }),
  };
}

const resultsOf = (body: unknown): readonly RagSearchResultDto[] =>
  Hits.parse(body).hits.hits.map(resultOf);

const EXPECTED_LANGUAGES = new Set(["simple"]);

/** The lexical language a policy asks: the index's analyzer only (`"simple"` is the core's default and means it). */
function assertLanguage(policy: ResolvedRagRetrievalPolicy, shape: RagIndexShape): void {
  if (policy.mode === "dense") return;
  const { language } = policy.lexical;
  if (language === shape.analyzer || EXPECTED_LANGUAGES.has(language)) return;
  throw new TypeError(
    `OpenSearchHybridRagSource: the @Rag asks the lexical language "${language}", the index is searched with the analyzer "${shape.analyzer}"`,
  );
}

/** The query's vector checked against the index: present, of its length, compared as the index does. */
function vectorOf(
  dense: ResolvedRagDense,
  shape: RagIndexShape,
  vector: Float32Array | undefined,
): Float32Array {
  if (dense.similarity !== shape.similarity)
    throw new TypeError(
      `OpenSearchHybridRagSource: the index compares vectors by ${shape.similarity}, the @Rag asks ${dense.similarity}`,
    );
  if (
    vector?.length !== shape.dimensions ||
    (dense.dimensions ?? shape.dimensions) !== shape.dimensions
  )
    throw new TypeError(
      `OpenSearchHybridRagSource: the query's vector has ${String(vector?.length ?? 0)} dimensions, the index holds ${String(shape.dimensions)}`,
    );
  return vector;
}

/** What a retrieval needs besides the query. */
export interface Retrieval {
  readonly requester: OpenSearchRequester;
  readonly shape: RagIndexShape;
  readonly rows: ScopeRows;
  readonly searchPipeline: string | undefined;
}

type Options = RagRetrieveOptions<unknown> & { readonly policy: ResolvedRagRetrievalPolicy };

const sizeOf = (options: Options): number =>
  options.policy.mode === "hybrid"
    ? Math.max(options.policy.candidatesPerArm, options.topK)
    : options.topK;

/** The lexical arm's query, or `undefined` when no word of the query can match. */
function lexicalOf(query: string, filter: readonly Record<string, unknown>[], size: number) {
  return query.trim() === "" ? undefined : lexicalBody(query, filter, size);
}

/** One search; the results best first. */
async function searched(
  r: Retrieval,
  body: Record<string, unknown>,
  signal: AbortSignal,
  query?: Readonly<Record<string, string>>,
): Promise<readonly RagSearchResultDto[]> {
  const response = await r.requester.request({
    method: "POST",
    path: pathOf(r.shape.indexName, "_search"),
    body,
    signal,
    ...(query === undefined ? {} : { query }),
  });
  return resultsOf(response.body);
}

/** A retrieval under a lexical, dense or hybrid policy; hybrid is the source's own pipeline or the core's fusion of two arms. */
export async function retrieved(
  r: Retrieval,
  query: string,
  options: Options,
): Promise<readonly RagSearchResultDto[]> {
  const { policy } = options;
  assertLanguage(policy, r.shape);
  const pointer = await pointerOf(r.requester, r.shape, r.rows, options.signal);
  if (pointer === undefined) return [];
  const filter = scopeFilterOf(r.rows, pointer.generation, options.filter);
  const size = sizeOf(options);
  if (policy.mode === "lexical") {
    const body = lexicalOf(query, filter, size);
    return body === undefined ? [] : searched(r, body, options.signal);
  }
  const vector = vectorOf(policy.dense, r.shape, options.queryVector);
  const dense = knnBody(vector, filter, size);
  if (policy.mode === "dense") return searched(r, dense, options.signal);
  const lexical = lexicalOf(query, filter, size);
  if (r.searchPipeline !== undefined)
    return searched(
      r,
      hybridBody(lexical ?? lexicalBody(" ", filter, size), dense, options.topK),
      options.signal,
      { search_pipeline: r.searchPipeline },
    );
  const arms = await armsOf(r, lexical, dense, options.signal);
  return fuseRetrievals(arms, policy.fusion, options.topK);
}

const MultiSearch = z.object({
  responses: z.array(z.object({ error: z.unknown().optional() }).loose()),
});

/** Both arms in ONE `_msearch` round trip: a missing lexical arm is an empty one. */
async function armsOf(
  r: Retrieval,
  lexical: Record<string, unknown> | undefined,
  dense: Record<string, unknown>,
  signal: AbortSignal,
): Promise<{ readonly lexical: readonly RagSearchResultDto[]; readonly dense: readonly RagSearchResultDto[] }> {
  const bodies = lexical === undefined ? [dense] : [lexical, dense];
  const response = await r.requester.request({
    method: "POST",
    path: pathOf(r.shape.indexName, "_msearch"),
    lines: bodies.flatMap((body) => [{}, body]),
    signal,
  });
  const { responses } = MultiSearch.parse(response.body);
  if (responses.length !== bodies.length)
    throw new OpenSearchResponseError("_msearch answered a different number of arms than asked");
  for (const one of responses)
    if (one.error !== undefined)
      throw new OpenSearchResponseError(`an arm of _msearch failed: ${JSON.stringify(one.error)}`);
  const parsed = responses.map(resultsOf);
  return lexical === undefined
    ? { lexical: [], dense: parsed[0] ?? [] }
    : { lexical: parsed[0] ?? [], dense: parsed[1] ?? [] };
}

/** The two arms for the core to fuse (`retrieveArms`): each `options.topK` of the scope's passages, best first. */
export async function retrievedArms(
  r: Retrieval,
  query: string,
  options: RagRetrieveOptions<unknown>,
): Promise<RagArmRetrievals> {
  const policy = options.retrieval;
  if (policy?.mode !== "hybrid")
    throw new TypeError("OpenSearchHybridRagSource: retrieveArms is for a hybrid retrieval");
  assertLanguage(policy, r.shape);
  const vector = vectorOf(policy.dense, r.shape, options.queryVector);
  const pointer = await pointerOf(r.requester, r.shape, r.rows, options.signal);
  const free = { results: [], costUsd: usd(0) };
  if (pointer === undefined) return { lexical: free, dense: free };
  const filter = scopeFilterOf(r.rows, pointer.generation, options.filter);
  const arms = await armsOf(
    r,
    lexicalOf(query, filter, options.topK),
    knnBody(vector, filter, options.topK),
    options.signal,
  );
  return {
    lexical: { results: arms.lexical, costUsd: usd(0) },
    dense: { results: arms.dense, costUsd: usd(0) },
  };
}

export type { RagRetrieval };
