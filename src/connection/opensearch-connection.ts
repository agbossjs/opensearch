import { AllowInProcessState, Injectable, InjectionToken, provide, type OnDestroy, type OnInit } from "@agboss/core";
import type { Provider } from "@agboss/core";
import type { OnAbandon } from "@agboss/core/stores";
import { Client } from "@opensearch-project/opensearch";
import { OpenSearchResponseError } from "../errors.js";
import { environmentCredentials, type AwsCredentials } from "./aws-sigv4.js";
import {
  type OpenSearchRequest,
  type OpenSearchRequester,
  type OpenSearchResponse,
} from "./requester.js";
import {
  resolvedSettings,
  type OpenSearchConnectionOptions,
  type ResolvedOpenSearchSettings,
} from "./settings.js";
import { sigV4ConnectionClass, type SigV4State } from "./sigv4-connection.js";

/** The settings a connection is built from, as `OpenSearchConnection.provide` registers them. */
export const OPENSEARCH_SETTINGS = new InjectionToken<ResolvedOpenSearchSettings>("OPENSEARCH_SETTINGS");

/** Sockets of the pool, destroyed at once (`onAbandon`, and `onDestroy` after its bound). */
interface Pooled {
  readonly connectionPool: { readonly connections: readonly { readonly agent?: { destroy(): void } }[] };
}

/**
 * One process's connection to OpenSearch (agbossjs/opensearch#1): the official client over a pool of sockets — Basic,
 * API-key or Bearer auth, a custom CA, or AWS SigV4 for a managed domain (`es`) or Serverless (`aoss`) with no AWS SDK.
 * Every request is bounded by `requestTimeout` and by the caller's `AbortSignal`. `onDestroy` closes the client within
 * `closeTimeout`, then destroys what is still open; `onAbandon` (a stop that gave this owner up) destroys the sockets
 * at once, synchronously (agbossjs/agboss#954).
 */
@AllowInProcessState({
  reason:
    "holds one process-local @opensearch-project/opensearch Client pool; closed on destroy/abandon",
})
@Injectable({ deps: [OPENSEARCH_SETTINGS], effect: "writes-db" })
export class OpenSearchConnection implements OpenSearchRequester, OnInit, OnDestroy, OnAbandon {
  /** The providers of a connection made of `options`: put them in a module's `providers`. */
  static provide(options: OpenSearchConnectionOptions): readonly Provider[] {
    return [provide(OPENSEARCH_SETTINGS, resolvedSettings(options)), OpenSearchConnection];
  }

  /** The official client: for what this package does not wrap. */
  readonly client: Client;
  readonly isServerless: boolean;
  readonly #settings: ResolvedOpenSearchSettings;
  readonly #sigv4: SigV4State | undefined;
  #closed = false;

  constructor(settings: ResolvedOpenSearchSettings, now: () => Date = () => new Date()) {
    this.#settings = settings;
    this.isServerless = settings.isServerless;
    const { auth } = settings;
    let sigv4: SigV4State | undefined;
    if (auth.kind === "aws-sigv4")
      sigv4 = { region: auth.region, service: auth.service, credentials: undefined, now };
    this.#sigv4 = sigv4;
    const url = new URL(settings.url);
    const headers: Record<string, string> = {};
    if (auth.kind === "api-key") headers["authorization"] = `ApiKey ${auth.apiKey}`;
    if (auth.kind === "bearer") headers["authorization"] = `Bearer ${auth.token}`;
    this.client = new Client({
      node: auth.kind === "basic" ? withBasic(url, auth.username, auth.password) : url.href,
      requestTimeout: settings.requestTimeout,
      maxRetries: 1,
      headers,
      ...(settings.caCert === undefined ? {} : { ssl: { ca: settings.caCert } }),
      ...(sigv4 === undefined ? {} : { Connection: sigV4ConnectionClass(sigv4) }),
    });
  }

  /** One request, bounded by the timeout and `signal`; a status of `accept` is an answer, any other >= 400 an error. */
  async request(request: OpenSearchRequest): Promise<OpenSearchResponse> {
    if (this.#closed) throw new OpenSearchResponseError("the connection is closed");
    request.signal?.throwIfAborted();
    const first = await this.#send(request, false);
    if (first.status === 401 || first.status === 403) {
      if (this.#sigv4 !== undefined && !request.accept?.includes(first.status)) {
        // expired or rotated credentials: fetch fresh ones, once
        const again = await this.#send(request, true);
        return this.#checked(request, again);
      }
    }
    return this.#checked(request, first);
  }

  #checked(request: OpenSearchRequest, response: OpenSearchResponse): OpenSearchResponse {
    if (response.status >= 400 && !(request.accept ?? []).includes(response.status))
      throw new OpenSearchResponseError(
        `${request.method} ${request.path} answered ${String(response.status)}: ${bodyText(response.body)}`,
      );
    return response;
  }

  async #send(request: OpenSearchRequest, forceRefresh: boolean): Promise<OpenSearchResponse> {
    const sigv4 = this.#sigv4;
    const { auth } = this.#settings;
    if (sigv4 !== undefined && auth.kind === "aws-sigv4") {
      const provider =
        typeof auth.credentials === "function"
          ? auth.credentials
          : auth.credentials === undefined
            ? environmentCredentials()
            : () => Promise.resolve(auth.credentials as AwsCredentials);
      sigv4.credentials = await provider({ signal: request.signal, forceRefresh });
    }
    // the status is read for any answer: >= 400 is ours to judge (`accept`), the client is told to ignore them all
    const call = this.client.transport.request(
      {
        method: request.method,
        path: request.path,
        ...(request.body === undefined ? {} : { body: request.body as Record<string, unknown> }),
        ...(request.lines === undefined ? {} : { bulkBody: request.lines as Record<string, unknown>[] }),
        ...(request.query === undefined ? {} : { querystring: { ...request.query } }),
      },
      { ignore: ALL_ERRORS, requestTimeout: this.#settings.requestTimeout },
    );
    const abort = (): void => call.abort();
    request.signal?.addEventListener("abort", abort, { once: true });
    try {
      const answer = await call;
      return { status: answer.statusCode ?? 0, body: answer.body };
    } catch (error) {
      if (request.signal?.aborted === true) throw request.signal.reason ?? error;
      throw new OpenSearchResponseError(
        `${request.method} ${request.path} failed: ${error instanceof Error ? error.message : "unknown error"}`,
        { cause: error },
      );
    } finally {
      request.signal?.removeEventListener("abort", abort);
    }
  }

  /** One round trip to the cluster: the connection works. */
  async ping(): Promise<void> {
    await this.request({ method: "GET", path: "/" });
  }

  async onInit(): Promise<void> {
    await this.ping();
  }

  async onDestroy(): Promise<void> {
    this.#closed = true;
    const bound = this.#settings.closeTimeout;
    let timer: NodeJS.Timeout | undefined;
    await Promise.race([
      this.client.close().catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, bound);
      }),
    ]);
    clearTimeout(timer);
    this.#destroySockets();
  }

  onAbandon(): void {
    this.#closed = true;
    this.#destroySockets();
  }

  #destroySockets(): void {
    const pool = (this.client as unknown as Pooled).connectionPool;
    for (const connection of pool.connections) connection.agent?.destroy();
  }
}

const ALL_ERRORS = Array.from({ length: 200 }, (_unused, at) => 400 + at);

function withBasic(url: URL, username: string, password: string): string {
  const copy = new URL(url.href);
  copy.username = username;
  copy.password = password;
  return copy.href;
}

/** A body as a short text for an error: never more than 300 characters. */
function bodyText(body: unknown): string {
  const text = typeof body === "string" ? body : JSON.stringify(body ?? "");
  return text.length > 300 ? `${text.slice(0, 300)}…` : text;
}

