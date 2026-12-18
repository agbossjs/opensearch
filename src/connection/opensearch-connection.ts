import {
  AllowInProcessState,
  Clock,
  Injectable,
  InjectionToken,
  provide,
  type OnDestroy,
  type OnInit,
  type Provider,
} from "@agboss/core";
import type { OnAbandon } from "@agboss/core/stores";
import { seconds } from "@agboss/core/units";
import { Client } from "@opensearch-project/opensearch";
import { OpenSearchResponseError } from "../errors.js";
import { environmentCredentials, type AwsCredentials } from "./aws-sigv4.js";
import type { OpenSearchRequest, OpenSearchRequester, OpenSearchResponse } from "./requester.js";
import {
  resolvedSettings,
  type OpenSearchConnectionOptions,
  type ResolvedOpenSearchSettings,
} from "./settings.js";
import { hostNow } from "./host-time.js";
import { sigV4ConnectionClass, type SigV4State } from "./sigv4-connection.js";

/** The settings a connection is built from, as `OpenSearchConnection.provide` registers them. */
export const OPENSEARCH_SETTINGS = new InjectionToken<ResolvedOpenSearchSettings>(
  "OPENSEARCH_SETTINGS",
);

/** Sockets of the pool, destroyed at once (`onAbandon`, and `onDestroy` after its bound). */
interface Pooled {
  readonly connectionPool: {
    readonly connections: readonly { readonly agent?: { destroy(): void } }[];
  };
}

/** Every status of 4xx and 5xx: the client returns them, `request` judges them (`accept`). */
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

/** The `Authorization` header an auth kind sends, when it sends one. */
function headersOf(auth: ResolvedOpenSearchSettings["auth"]): Record<string, string> {
  if (auth.kind === "api-key") return { authorization: `ApiKey ${auth.apiKey}` };
  if (auth.kind === "bearer") return { authorization: `Bearer ${auth.token}` };
  return {};
}

/** The client of settings: auth, TLS, bounds, and the signing connection of a SigV4 setup. */
function clientOf(settings: ResolvedOpenSearchSettings, sigv4: SigV4State | undefined): Client {
  const { auth } = settings;
  const url = new URL(settings.url);
  return new Client({
    node: auth.kind === "basic" ? withBasic(url, auth.username, auth.password) : url.href,
    requestTimeout: settings.requestTimeout,
    maxRetries: 1,
    headers: headersOf(auth),
    ...(settings.caCert === undefined ? {} : { ssl: { ca: settings.caCert } }),
    ...(sigv4 === undefined ? {} : { Connection: sigV4ConnectionClass(sigv4) }),
  });
}

/**
 * One process's connection to OpenSearch (agbossjs/agboss#701): the official client over a pool of sockets — Basic,
 * API-key or Bearer auth, a custom CA, or AWS SigV4 for a managed domain (`es`) or Serverless (`aoss`) with no AWS SDK.
 * Every request is bounded by `requestTimeout` and by the caller's `AbortSignal`. `onDestroy` closes the client within
 * `closeTimeout`, then ends what is still in flight and destroys the sockets; `onAbandon` (a stop that gave this owner
 * up) does that at once, synchronously (agbossjs/agboss#954).
 */
@AllowInProcessState({
  reason:
    "holds one process-local @opensearch-project/opensearch Client pool; closed on destroy/abandon",
})
@Injectable({ deps: [OPENSEARCH_SETTINGS, Clock], effect: "writes-db" })
export class OpenSearchConnection implements OpenSearchRequester, OnInit, OnDestroy, OnAbandon {
  /** The providers of a connection made of `options`: put them in a module's `providers`. */
  static provide(options: OpenSearchConnectionOptions): readonly Provider[] {
    return [provide(OPENSEARCH_SETTINGS, resolvedSettings(options)), OpenSearchConnection];
  }

  /** The official client: for what this package does not wrap. */
  readonly client: Client;
  readonly isServerless: boolean;
  /** The application's clock (none for a script): `onDestroy`'s bound, and the date a SigV4 request is signed with. */
  readonly clock: Clock | undefined;
  readonly #settings: ResolvedOpenSearchSettings;
  readonly #sigv4: SigV4State | undefined;
  readonly #inFlight = new Set<{ abort(): void }>();
  #closed = false;

  constructor(settings: ResolvedOpenSearchSettings, clock?: Clock) {
    this.#settings = settings;
    this.clock = clock;
    this.isServerless = settings.isServerless;
    const { auth } = settings;
    this.#sigv4 =
      auth.kind === "aws-sigv4"
        ? {
            region: auth.region,
            service: auth.service,
            credentials: undefined,
            now: () => (clock ?? { now: hostNow }).now(),
          }
        : undefined;
    this.client = clientOf(settings, this.#sigv4);
  }

  /** One request, bounded by the timeout and `signal`; a status of `accept` is an answer, any other >= 400 an error. */
  async request(request: OpenSearchRequest): Promise<OpenSearchResponse> {
    if (this.#closed) throw new OpenSearchResponseError("the connection is closed");
    request.signal?.throwIfAborted();
    const first = await this.#send(request, false);
    const refused = first.status === 401 || first.status === 403;
    // expired or rotated credentials: fetch fresh ones, once
    const answer =
      refused && this.#sigv4 !== undefined && !request.accept?.includes(first.status)
        ? await this.#send(request, true)
        : first;
    return checked(request, answer);
  }

  /** The credentials of the next signed request, fetched before it is built. */
  async #signedWith(request: OpenSearchRequest, forceRefresh: boolean): Promise<void> {
    const { auth } = this.#settings;
    if (this.#sigv4 === undefined || auth.kind !== "aws-sigv4") return;
    const { credentials } = auth;
    const provider =
      typeof credentials === "function"
        ? credentials
        : credentials === undefined
          ? environmentCredentials()
          : () => Promise.resolve<AwsCredentials>(credentials);
    this.#sigv4.credentials = await provider({ signal: request.signal, forceRefresh });
  }

  async #send(request: OpenSearchRequest, forceRefresh: boolean): Promise<OpenSearchResponse> {
    await this.#signedWith(request, forceRefresh);
    // the status is read for any answer: >= 400 is ours to judge (`accept`), the client is told to ignore them all
    const call = this.client.transport.request(
      {
        method: request.method,
        path: request.path,
        ...(request.body === undefined ? {} : { body: request.body as Record<string, unknown> }),
        ...(request.lines === undefined
          ? {}
          : { bulkBody: request.lines as Record<string, unknown>[] }),
        ...(request.query === undefined ? {} : { querystring: { ...request.query } }),
      },
      { ignore: ALL_ERRORS, requestTimeout: this.#settings.requestTimeout },
    );
    const abort = (): void => {
      call.abort();
    };
    request.signal?.addEventListener("abort", abort, { once: true });
    this.#inFlight.add(call);
    try {
      const answer = await call;
      return { status: answer.statusCode ?? 0, body: answer.body };
    } catch (error) {
      throw failureOf(request, error);
    } finally {
      this.#inFlight.delete(call);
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
    const stop = new AbortController();
    const closing = this.client.close().catch(() => undefined);
    // a script has no clock to bound the wait with: it waits for the client, and the sockets are destroyed after
    await (this.clock === undefined
      ? closing
      : Promise.race([
          closing,
          this.clock.sleep(seconds(this.#settings.closeTimeout / 1000), stop.signal),
        ]));
    stop.abort();
    this.#destroySockets();
  }

  onAbandon(): void {
    this.#closed = true;
    this.#destroySockets();
  }

  /** What is still in flight ends now (no retry on a destroyed socket), then every socket is destroyed. */
  #destroySockets(): void {
    for (const call of [...this.#inFlight]) call.abort();
    const pool = (this.client as unknown as Pooled).connectionPool;
    for (const connection of pool.connections) connection.agent?.destroy();
  }
}

/** The answer, or the error a status of 400 or more that nobody accepted is. */
function checked(request: OpenSearchRequest, response: OpenSearchResponse): OpenSearchResponse {
  if (response.status >= 400 && !(request.accept ?? []).includes(response.status))
    throw new OpenSearchResponseError(
      `${request.method} ${request.path} answered ${String(response.status)}: ${bodyText(response.body)}`,
    );
  return response;
}

/** The error of a failed call: the caller's abort reason as it is, else a response error that names the request. */
function failureOf(request: OpenSearchRequest, error: unknown): unknown {
  if (request.signal?.aborted === true) return request.signal.reason ?? error;
  return new OpenSearchResponseError(
    `${request.method} ${request.path} failed: ${error instanceof Error ? error.message : "unknown error"}`,
    { cause: error },
  );
}
