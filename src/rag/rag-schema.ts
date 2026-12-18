import { createHash } from "node:crypto";
import { z } from "zod";
import { OpenSearchRagSchemaError, OpenSearchResponseError } from "../errors.js";
import { pathOf, type OpenSearchRequester } from "../connection/requester.js";
import { indexBodyOf, spaceTypeOf, type RagIndexShape } from "./rag-mapping.js";

/**
 * The index of `OpenSearchHybridRagSource` (agbossjs/agboss#701): its check at start (`SchemaSetup.Check`), its migration
 * (`agboss-opensearch migrate`, `SchemaSetup.MigrateOnStart`) and the ids of its documents. Its mapping is `rag-mapping.ts`.
 */

/** The index's mapping and settings as `GET /<index>` answers (only what the check reads). */
const IndexInfo = z.record(
  z.string(),
  z
    .object({
      settings: z
        .object({ index: z.object({ knn: z.union([z.string(), z.boolean()]).optional() }).loose() })
        .loose(),
      mappings: z
        .object({
          properties: z
            .object({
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
            })
            .loose(),
        })
        .loose(),
    })
    .loose(),
);

/** The method of an embedding field that has none. */
const NO_METHOD: { readonly space_type?: string; readonly engine?: string } = {};

/** What of the index differs from the shape (a sentence), or `undefined` when it is the same. */
export function mismatchOf(info: unknown, shape: RagIndexShape): string | undefined {
  const parsed = IndexInfo.safeParse(info);
  const index = parsed.success ? Object.values(parsed.data)[0] : undefined;
  if (index === undefined)
    throw new OpenSearchResponseError(
      `the answer for index ${shape.indexName} is not an index description`,
    );
  if (String(index.settings.index.knn) !== "true") return "the index has no index.knn: true";
  const embedding = index.mappings.properties.embedding;
  if (embedding === undefined) return "the index has no embedding field";
  if (Number(embedding.dimension) !== shape.dimensions)
    return `the index holds vectors of ${String(embedding.dimension)} dimensions, not ${String(shape.dimensions)}`;
  const { space_type: space, engine } = embedding.method ?? NO_METHOD;
  if (space !== spaceTypeOf(shape.similarity))
    return `the index compares by ${String(space)}, not ${spaceTypeOf(shape.similarity)} (${shape.similarity})`;
  if (engine !== shape.engine)
    return `the index's knn engine is ${String(engine)}, not ${shape.engine}`;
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
  if (info === undefined)
    throw new OpenSearchRagSchemaError(`the index ${shape.indexName} does not exist`);
  const problem = mismatchOf(info, shape);
  if (problem !== undefined)
    throw new OpenSearchRagSchemaError(`index ${shape.indexName}: ${problem}`);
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
      throw new OpenSearchResponseError(
        `creating index ${shape.indexName} was refused: ${JSON.stringify(made.body)}`,
      );
    result = made.status === 400 ? "exists" : "created";
  }
  await checkedRagIndex(requester, shape, signal);
  return result;
}

function isAlreadyExists(body: unknown): boolean {
  const text = JSON.stringify(body) as string | undefined;
  return text?.includes("resource_already_exists_exception") === true;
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

export { checkedShape, type ShapeOptions } from "./rag-shape.js";
export {
  DEFAULT_ANALYZER,
  DEFAULT_INDEX,
  MAX_DIMENSIONS,
  MAX_LUCENE_DIMENSIONS,
  indexBodyOf,
  spaceTypeOf,
  type OpenSearchKnnEngine,
  type OpenSearchSimilarity,
  type RagIndexShape,
} from "./rag-mapping.js";
