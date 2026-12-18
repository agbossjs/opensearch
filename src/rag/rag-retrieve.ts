import type {
  RagArmRetrievals,
  RagRetrieveOptions,
  RagSearchResultDto,
  ResolvedRagRetrievalPolicy,
} from "@agboss/core/rag";
import { fuseRetrievals } from "@agboss/core/rag";
import { usd } from "@agboss/core/units";
import { z } from "zod";
import { resultsOf } from "./rag-hits.js";
import { pointerOf } from "./rag-pointer.js";
import { assertLanguage, vectorOf } from "./rag-policy.js";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { OpenSearchResponseError } from "../errors.js";
import { knnBody, lexicalBody, scopeFilterOf, type ScopeRows } from "./rag-query.js";
import type { RagIndexShape } from "./rag-schema.js";

/**
 * One retrieval of `OpenSearchHybridRagSource`: the scope's pointer document names the generation to read (none: an
 * empty scope), and each arm reads that generation only — a complete snapshot of a build, before or after it, never half.
 */

/** What a retrieval needs besides the query. */
export interface Retrieval {
  readonly requester: OpenSearchRequester;
  readonly shape: RagIndexShape;
  readonly rows: ScopeRows;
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
): Promise<readonly RagSearchResultDto[]> {
  const response = await r.requester.request({
    method: "POST",
    path: pathOf(r.shape.indexName, "_search"),
    body,
    signal,
  });
  return resultsOf(response.body);
}

/** A retrieval under a lexical, dense or hybrid policy; hybrid is the core's fusion of two arms. */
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
  const arms = await armsOf(r, lexical, dense, options.signal);
  return fuseRetrievals(arms, policy.fusion, options.topK);
}

const MultiSearch = z.object({ responses: z.array(z.record(z.string(), z.unknown())) });

/** Both arms in ONE `_msearch` round trip: a missing lexical arm is an empty one. */
async function armsOf(
  r: Retrieval,
  lexical: Record<string, unknown> | undefined,
  dense: Record<string, unknown>,
  signal: AbortSignal,
): Promise<{
  readonly lexical: readonly RagSearchResultDto[];
  readonly dense: readonly RagSearchResultDto[];
}> {
  const asked =
    lexical === undefined
      ? ([["dense", dense]] as const)
      : ([
          ["lexical", lexical],
          ["dense", dense],
        ] as const);
  const response = await r.requester.request({
    method: "POST",
    path: pathOf(r.shape.indexName, "_msearch"),
    lines: asked.flatMap(([, body]) => [{}, body]),
    signal,
  });
  const { responses } = MultiSearch.parse(response.body);
  if (responses.length !== asked.length)
    throw new OpenSearchResponseError("_msearch answered a different number of arms than asked");
  for (const one of responses)
    if (one.error !== undefined)
      throw new OpenSearchResponseError(`an arm of _msearch failed: ${JSON.stringify(one.error)}`);
  const found = Object.fromEntries(
    asked.map(([arm], at) => [arm, resultsOf(responses[at])] as const),
  ) as {
    readonly lexical?: readonly RagSearchResultDto[];
    readonly dense: readonly RagSearchResultDto[];
  };
  return { lexical: [], ...found };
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
