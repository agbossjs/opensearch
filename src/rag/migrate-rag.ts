import { OpenSearchConnection } from "../connection/opensearch-connection.js";
import { resolvedSettings, type OpenSearchConnectionOptions } from "../connection/settings.js";
import type { OpenSearchRequester } from "../connection/requester.js";
import {
  checkedShape,
  migratedRagIndex,
  type MigrationResult,
  type OpenSearchKnnEngine,
  type OpenSearchSimilarity,
} from "./rag-schema.js";

/** What `migrateOpenSearchRag` makes: the cluster, the index's shape. */
export interface MigrateOpenSearchRagOptions {
  readonly connection: OpenSearchConnectionOptions;
  /** The index (default `agboss_rag_chunks`). */
  readonly indexName?: string;
  readonly dimensions: number;
  readonly similarity?: OpenSearchSimilarity;
  readonly engine?: OpenSearchKnnEngine;
  readonly analyzer?: string;
}

/** What a run did: the index it made or found, as described. */
export interface MigrateOpenSearchRagReport {
  readonly result: MigrationResult;
  readonly indexName: string;
  readonly dimensions: number;
  readonly similarity: OpenSearchSimilarity;
  readonly engine: OpenSearchKnnEngine;
}

/** The migration on a connection already open. */
export async function migrateOnRequester(
  requester: OpenSearchRequester,
  options: Omit<MigrateOpenSearchRagOptions, "connection">,
): Promise<MigrateOpenSearchRagReport> {
  const shape = checkedShape(options);
  const result = await migratedRagIndex(requester, shape);
  return {
    result,
    indexName: shape.indexName,
    dimensions: shape.dimensions,
    similarity: shape.similarity,
    engine: shape.engine,
  };
}

/**
 * Makes the index of `OpenSearchHybridRagSource`, idempotently (agbossjs/opensearch#1): created when absent, checked when
 * present — an index of another vector length, similarity or engine is `OpenSearchRagSchemaError`, never changed or
 * dropped. What a Kubernetes init Job runs (`agboss-opensearch migrate`).
 */
export async function migrateOpenSearchRag(
  options: MigrateOpenSearchRagOptions,
): Promise<MigrateOpenSearchRagReport> {
  // the shape first: a wrong option fails before a connection opens
  checkedShape(options);
  const connection = new OpenSearchConnection(resolvedSettings(options.connection));
  try {
    return await migrateOnRequester(connection, options);
  } finally {
    // a script has no clock to bound a close with: every request is done, the sockets are destroyed
    connection.onAbandon();
  }
}
