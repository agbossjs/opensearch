/**
 * `@agboss/opensearch` (agbossjs/opensearch#1): a hybrid-search knowledge base on OpenSearch — BM25 and kNN, fused by the
 * core — with a connection that signs for AWS (managed `es` domains; Serverless is unsupported) with no SDK.
 */
export { OPENSEARCH_SETTINGS, OpenSearchConnection } from "./connection/opensearch-connection.js";
export type {
  OpenSearchAuth,
  OpenSearchConnectionOptions,
  ResolvedOpenSearchSettings,
  SecretText,
} from "./connection/settings.js";
export type { AwsCredentials, AwsCredentialsProvider } from "./connection/aws-sigv4.js";
export type {
  OpenSearchRequest,
  OpenSearchRequester,
  OpenSearchResponse,
} from "./connection/requester.js";
export {
  OpenSearchConcurrentIndexError,
  OpenSearchInvalidDimensionsError,
  OpenSearchRagSchemaError,
  OpenSearchResponseError,
  OpenSearchSettingsError,
  RAG_MIGRATE_COMMAND,
} from "./errors.js";
export {
  OpenSearchHybridRagSource,
  type OpenSearchHybridRagOptions,
  type OpenSearchRagConnection,
} from "./rag/opensearch-hybrid-rag-source.js";
export {
  migrateOpenSearchRag,
  type MigrateOpenSearchRagOptions,
  type MigrateOpenSearchRagReport,
} from "./rag/migrate-rag.js";
export { OPENSEARCH_RAG_DATA_MAP } from "./rag/rag-data-map.js";
export type {
  MigrationResult,
  OpenSearchKnnEngine,
  OpenSearchSimilarity,
  RagIndexShape,
} from "./rag/rag-schema.js";
export type {
  RagDirectory,
  RagDirectoryKey,
  RagDocument,
  RagScopeKey,
} from "./rag/rag-documents.js";
