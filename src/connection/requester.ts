import type { Clock } from "@agboss/core";

/**
 * What the RAG source needs of a connection (agbossjs/opensearch#1): one HTTP request to the cluster. A narrow port, so
 * the source never touches the client's internals and a test's fake is a dozen lines.
 */

/** One request: a JSON body, or newline-delimited JSON lines (`_bulk`, `_msearch`). */
export interface OpenSearchRequest {
  readonly method: "GET" | "PUT" | "POST" | "DELETE" | "HEAD";
  /** The path with its leading slash; segments already URL-encoded. */
  readonly path: string;
  readonly query?: Readonly<Record<string, string | number | boolean>>;
  /** A JSON document. */
  readonly body?: unknown;
  /** Lines to send as `application/x-ndjson` (each a JSON document). */
  readonly lines?: readonly unknown[];
  readonly signal?: AbortSignal;
  /** Statuses that are an answer, not a failure (default none: a status >= 400 rejects). */
  readonly accept?: readonly number[];
}

/** The cluster's answer: its status and parsed JSON body (`undefined` when it has none). */
export interface OpenSearchResponse {
  readonly status: number;
  readonly body: unknown;
}

/** The port. */
export interface OpenSearchRequester {
  /** The application's clock, when the connection has one (a script has none): what a wait and a timestamp read. */
  readonly clock?: Clock | undefined;
  /** `true` for Amazon OpenSearch Serverless: no `_refresh`, no `wait_for`, no index settings. */
  readonly isServerless: boolean;
  request(request: OpenSearchRequest): Promise<OpenSearchResponse>;
}

/** The path of an index (`/<index>`) with a suffix. */
export const pathOf = (index: string, ...rest: readonly string[]): string =>
  `/${[encodeURIComponent(index), ...rest.map((part) => encodeURIComponent(part))].join("/")}`;
