import { createHash } from "node:crypto";
import { z } from "zod";
import {
  OpenSearchInvalidDimensionsError,
  OpenSearchRagSchemaError,
  OpenSearchResponseError,
} from "../errors.js";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";

/**
 * The index of `OpenSearchHybridRagSource` (agbossjs/opensearch#1): one `knn_vector` HNSW index of chunk documents and
 * pointer documents (the active generation of each scope), the mapping made idempotently by `agboss-opensearch migrate` or
 * at start under `SchemaSetup.MigrateOnStart`, and checked at start under `SchemaSetup.Check`.
 */

export type OpenSearchKnnEngine = "lucene" | "faiss";
export type OpenSearchSimilarity = "cosine" | "dot" | "l2";

export const DEFAULT_INDEX = "agboss_rag_chunks";
export const DEFAULT_ANALYZER = "standard";
export const MAX_DIMENSIONS = 16_000;
export const MAX_LUCENE_DIMENSIONS = 4_096;

/** What the index is made for. */
export interface RagIndexShape {
  readonly indexName: string;
  readonly dimensions: number;
  readonly similarity: OpenSearchSimilarity;
  readonly engine: OpenSearchKnnEngine;
  readonly analyzer: string;
}

const SPACE_TYPES: Readonly<Record<OpenSearchSimilarity, string>> = {
  cosine: "cosinesimil",
  dot: "innerproduct",
  l2: "l2",
};

export const spaceTypeOf = (similarity: OpenSearchSimilarity): string => SPACE_TYPES[similarity];

const INDEX_NAME = /^[a-z0-9][a-z0-9_-]{0,254}$/u;
const ANALYZER = /^[a-z][a-z0-9_]{0,63}$/u;

/** The shape of the options, or the error that names what is wrong. */
export function checkedShape(input: {
  readonly indexName?: string | undefined;
  readonly dimensions: number;
  readonly similarity?: OpenSearchSimilarity | undefined;
  readonly engine?: OpenSearchKnnEngine | undefined;
  readonly analyzer?: string | undefined;
}): RagIndexShape {
  const shape: RagIndexShape = {
    indexName: input.indexName ?? DEFAULT_INDEX,
    dimensions: input.dimensions,
    similarity: input.similarity ?? "cosine",
    engine: input.engine ?? "lucene",
    analyzer: input.analyzer ?? DEFAULT_ANALYZER,
  };
  if (!INDEX_NAME.test(shape.indexName))
    throw new TypeError(
      `OpenSearchHybridRagSource: the index name is a lowercase identifier (a-z, 0-9, _ and -, at most 255), not "${shape.indexName}"`,
    );
  if (!ANALYZER.test(shape.analyzer))
    throw new TypeError("OpenSearchHybridRagSource: the analyzer is a lowercase identifier");
  if (!(shape.similarity in SPACE_TYPES))
    throw new TypeError("OpenSearchHybridRagSource: similarity is cosine, dot or l2");
  if (shape.engine !== "lucene" && shape.engine !== "faiss")
    throw new TypeError('OpenSearchHybridRagSource: engine is "lucene" or "faiss"');
  const { dimensions } = shape;
  if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > MAX_DIMENSIONS)
    throw new OpenSearchInvalidDimensionsError(
      dimensions,
      "dimensions",
      `not a whole number from 1 to ${String(MAX_DIMENSIONS)}`,
    );
  if (shape.engine === "lucene" && dimensions > MAX_LUCENE_DIMENSIONS)
    throw new OpenSearchInvalidDimensionsError(
      dimensions,
      "dimensions",
      `the Lucene engine's HNSW serves up to ${String(MAX_LUCENE_DIMENSIONS)} — set engine: "faiss" (up to ${String(MAX_DIMENSIONS)}) or dimensions <= ${String(MAX_LUCENE_DIMENSIONS)}`,
    );
  return shape;
}

/** The body that creates the index. */
export function indexBodyOf(shape: RagIndexShape): Record<string, unknown> {
  return {
    settings: { index: { knn: true } },
    mappings: {
      dynamic: "strict",
      // a metadata string is one exact keyword: a filter matches it byte for byte, never tokenized
      dynamic_templates: [
        {
          metadata_strings: {
            path_match: "metadata.*",
            match_mapping_type: "string",
            mapping: { type: "keyword" },
          },
        },
      ],
      properties: {
        record_kind: { type: "keyword" },
        corpus_name: { type: "keyword" },
        tenant_id: { type: "keyword" },
        scope_id: { type: "keyword" },
        scope_generation: { type: "long" },
        active_generation: { type: "long" },
        scope_digest: { type: "keyword" },
        source_id: { type: "keyword" },
        chunk_index: { type: "integer" },
        content_sha256: { type: "keyword" },
        text: { type: "text", analyzer: shape.analyzer },
        title: { type: "text", fields: { raw: { type: "keyword" } } },
        url: { type: "keyword" },
        metadata: { type: "object", dynamic: true },
        embedding: {
          type: "knn_vector",
          dimension: shape.dimensions,
          method: {
            name: "hnsw",
            engine: shape.engine,
            space_type: spaceTypeOf(shape.similarity),
            parameters: { ef_construction: 128, m: 16 },
          },
        },
      },
    },
  };
}

/** The index's mapping and settings as `GET /<index>` answers (only what the check reads). */
const IndexInfo = z.record(
  z.string(),
  z.object({
    settings: z.object({ index: z.object({ knn: z.union([z.string(), z.boolean()]).optional() }).loose() }).loose(),
    mappings: z.object({
      properties: z.object({
        embedding: z
          .object({
            dimension: z.union([z.number(), z.string()]).optional(),
            method: z
              .object({ space_type: z.string().optional(), engine: z.string().optional() })
              .loose()
              .optional(),
          })
          .loose()
          .optional(),
      }).loose(),
    }).loose(),
  }).loose(),
);

/** What of the index differs from the shape (a sentence), or `undefined` when it is the same. */
export function mismatchOf(info: unknown, shape: RagIndexShape): string | undefined {
  const parsed = IndexInfo.safeParse(info);
  const index = parsed.success ? Object.values(parsed.data)[0] : undefined;
  if (index === undefined)
    throw new OpenSearchResponseError(`the answer for index ${shape.indexName} is not an index description`);
  if (String(index.settings.index.knn) !== "true") return "the index has no index.knn: true";
  const embedding = index.mappings.properties.embedding;
  if (embedding === undefined) return "the index has no embedding field";
  if (Number(embedding.dimension) !== shape.dimensions)
    return `the index holds vectors of ${String(embedding.dimension)} dimensions, not ${String(shape.dimensions)}`;
  const space = embedding.method?.space_type;
  if (space !== spaceTypeOf(shape.similarity))
    return `the index compares by ${String(space)}, not ${spaceTypeOf(shape.similarity)} (${shape.similarity})`;
  const engine = embedding.method?.engine;
  if (engine !== shape.engine) return `the index's knn engine is ${String(engine)}, not ${shape.engine}`;
  return undefined;
}

/** The index's description, `undefined` when it does not exist. */
async function describedIndex(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  signal?: AbortSignal,
): Promise<unknown> {
  const response = await requester.request({
    method: "GET",
    path: pathOf(shape.indexName),
    accept: [404],
    ...(signal === undefined ? {} : { signal }),
  });
  return response.status === 404 ? undefined : response.body;
}

/** The index checked against the shape: missing or different → `OpenSearchRagSchemaError`. */
export async function checkedRagIndex(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  signal?: AbortSignal,
): Promise<void> {
  const info = await describedIndex(requester, shape, signal);
  if (info === undefined) throw new OpenSearchRagSchemaError(`the index ${shape.indexName} does not exist`);
  const problem = mismatchOf(info, shape);
  if (problem !== undefined) throw new OpenSearchRagSchemaError(`index ${shape.indexName}: ${problem}`);
}

/** What `migratedRagIndex` did. */
export type MigrationResult = "created" | "exists";

/**
 * Makes the index when it is absent, and checks it either way: an existing index of another shape is an error, never
 * changed or dropped. Two runs at once: the loser's creation is refused as existing, and it checks what the winner made.
 */
export async function migratedRagIndex(
  requester: OpenSearchRequester,
  shape: RagIndexShape,
  signal?: AbortSignal,
): Promise<MigrationResult> {
  const info = await describedIndex(requester, shape, signal);
  let result: MigrationResult = "exists";
  if (info === undefined) {
    const made = await requester.request({
      method: "PUT",
      path: pathOf(shape.indexName),
      body: indexBodyOf(shape),
      // 400 resource_already_exists_exception: another run made it between the read and now
      accept: [400],
      ...(signal === undefined ? {} : { signal }),
    });
    if (made.status === 400 && !isAlreadyExists(made.body))
      throw new OpenSearchResponseError(`creating index ${shape.indexName} was refused: ${JSON.stringify(made.body)}`);
    result = made.status === 400 ? "exists" : "created";
  }
  await checkedRagIndex(requester, shape, signal);
  return result;
}

function isAlreadyExists(body: unknown): boolean {
  return JSON.stringify(body ?? "").includes("resource_already_exists_exception");
}

const hashOf = (parts: readonly unknown[]): string =>
  createHash("sha256").update(JSON.stringify(parts)).digest("hex");

/** The pointer document's id of a scope: the same on every build, safe in a path. */
export const pointerIdOf = (corpus: string, tenantId: string, scopeId: string): string =>
  `p-${hashOf(["pointer", corpus, tenantId, scopeId])}`;

/** A chunk document's id: its scope, generation and place; a build's re-run overwrites its own chunks. */
export const chunkIdOf = (
  corpus: string,
  tenantId: string,
  scopeId: string,
  generation: number,
  source: string,
  index: number,
): string => `c-${hashOf(["chunk", corpus, tenantId, scopeId, generation, source, index])}`;

export { hashOf };
