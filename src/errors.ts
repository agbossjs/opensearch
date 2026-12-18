import { AGBossError } from "@agboss/core";

/** The errors of `@agboss/opensearch`: each an `AGBossError` with a stable `code`. */

/** The command that makes the index, as the errors name it (a Kubernetes init Job). */
export const RAG_MIGRATE_COMMAND =
  "npx agboss-opensearch migrate --index <name> --dimensions <n>";

/** The connection's settings are unusable: the message names the setting, never a secret. */
export class OpenSearchSettingsError extends AGBossError {
  static override readonly code = "opensearch.settings" as const;
  declare readonly code: typeof OpenSearchSettingsError.code;
  override name = "OpenSearchSettingsError";

  constructor(problem: string) {
    super(`OpenSearchConnection: ${problem}`);
  }
}

/**
 * The vectors' length is no whole number from 1 to 16 000, or more than the Lucene engine's HNSW serves (4 096): set
 * `engine: "faiss"` or `dimensions <= 4096`.
 */
export class OpenSearchInvalidDimensionsError extends AGBossError {
  static override readonly code = "opensearch.invalid-dimensions" as const;
  declare readonly code: typeof OpenSearchInvalidDimensionsError.code;
  override name = "OpenSearchInvalidDimensionsError";
  readonly dimensions: number;

  constructor(dimensions: number, what: string, hint: string) {
    super(`OpenSearchHybridRagSource: ${what} is ${String(dimensions)}: ${hint}`);
    this.dimensions = dimensions;
  }
}

/**
 * The index is missing, or was made for another vector length, similarity or engine, and the source's setup is
 * `SchemaSetup.Check`: migrate it (`RAG_MIGRATE_COMMAND`) or give the source `indexSetup: SchemaSetup.MigrateOnStart`.
 */
export class OpenSearchRagSchemaError extends AGBossError {
  static override readonly code = "opensearch.rag-schema" as const;
  declare readonly code: typeof OpenSearchRagSchemaError.code;
  override name = "OpenSearchRagSchemaError";

  constructor(problem: string) {
    super(
      `OpenSearchHybridRagSource: ${problem} — run \`${RAG_MIGRATE_COMMAND}\`, or give the source indexSetup: SchemaSetup.MigrateOnStart`,
    );
  }
}

/** Another `index()` of the same scope moved the generation pointer first: this build's staged chunks were removed. */
export class OpenSearchConcurrentIndexError extends AGBossError {
  static override readonly code = "opensearch.concurrent-index" as const;
  declare readonly code: typeof OpenSearchConcurrentIndexError.code;
  override name = "OpenSearchConcurrentIndexError";

  constructor() {
    super(
      "OpenSearchHybridRagSource: another index() of this scope published its generation first; this build's staged chunks were removed — run it again",
    );
  }
}

/** The cluster answered a request with an unexpected body or status. */
export class OpenSearchResponseError extends AGBossError {
  static override readonly code = "opensearch.response" as const;
  declare readonly code: typeof OpenSearchResponseError.code;
  override name = "OpenSearchResponseError";

  constructor(problem: string, options?: { readonly cause?: unknown }) {
    super(`OpenSearch: ${problem}`, options);
  }
}
