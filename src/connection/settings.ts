import { OpenSearchSettingsError } from "../errors.js";
import type { AwsCredentials, AwsCredentialsProvider } from "./aws-sigv4.js";

/**
 * What a connection is made of (agbossjs/opensearch#1). A secret is a plain string or the core's `secret("VAR")`
 * (anything with `reveal()`); it is read when the connection is made and never printed.
 */
export type SecretText = string | { reveal(): string };

export type OpenSearchAuth =
  | { readonly kind: "none" }
  | { readonly kind: "basic"; readonly username: string; readonly password: SecretText }
  | { readonly kind: "api-key"; readonly apiKey: SecretText }
  | { readonly kind: "bearer"; readonly token: SecretText }
  | {
      readonly kind: "aws-sigv4";
      readonly region: string;
      /**
       * `"es"`: Amazon OpenSearch Service managed domains (the default and the only one). Amazon OpenSearch Serverless
       * (`"aoss"`) is unsupported in 0.1.4: its collections restrict document ids and the `if_seq_no` compare-and-set the
       * pointer swap rests on, so `"aoss"` (or an `*.aoss.amazonaws.com` host) fails closed with an `OpenSearchSettingsError`.
       */
      readonly service?: "es";
      /**
       * Static credentials, or a provider asked before every request (so rotated IAM credentials are picked up).
       * Default: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` of the environment.
       */
      readonly credentials?: AwsCredentials | AwsCredentialsProvider;
    };

export interface OpenSearchConnectionOptions {
  readonly url: SecretText;
  readonly auth?: OpenSearchAuth;
  /** PEM text of the certificate authority the cluster's TLS certificate is checked against. */
  readonly caCert?: SecretText;
  /** Per-request timeout in ms (100 to 60 000; default 10 000). */
  readonly requestTimeout?: number;
  /** How long `onDestroy` waits for the client to close before it destroys the sockets, in ms (default 5 000). */
  readonly closeTimeout?: number;
}

/** The options after their secrets were read and checked. */
export interface ResolvedOpenSearchSettings {
  readonly url: string;
  readonly auth:
    | { readonly kind: "none" }
    | { readonly kind: "basic"; readonly username: string; readonly password: string }
    | { readonly kind: "api-key"; readonly apiKey: string }
    | { readonly kind: "bearer"; readonly token: string }
    | {
        readonly kind: "aws-sigv4";
        readonly region: string;
        readonly service: "es";
        readonly credentials: AwsCredentials | AwsCredentialsProvider | undefined;
      };
  readonly caCert: string | undefined;
  readonly requestTimeout: number;
  readonly closeTimeout: number;
}

export const DEFAULT_REQUEST_TIMEOUT = 10_000;
export const MIN_REQUEST_TIMEOUT = 100;
export const MAX_REQUEST_TIMEOUT = 60_000;
export const DEFAULT_CLOSE_TIMEOUT = 5_000;

const reveal = (text: SecretText): string => (typeof text === "string" ? text : text.reveal());

function nonEmpty(value: string, what: string): string {
  if (value === "") throw new OpenSearchSettingsError(`${what} is empty`);
  return value;
}

function checkedUrl(text: string): { readonly url: string; readonly host: string } {
  const url = nonEmpty(text, "url");
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") throw new Error("protocol");
    return { url, host: parsed.hostname };
  } catch {
    throw new OpenSearchSettingsError("url is not an http(s) URL");
  }
}

function checkedTimeout(value: number, name: string, min: number, max: number): number {
  if (!Number.isInteger(value) || value < min || value > max)
    throw new OpenSearchSettingsError(
      `${name} is ${String(value)} ms, not a whole number from ${String(min)} to ${String(max)}`,
    );
  return value;
}

const SERVERLESS_UNSUPPORTED =
  'Amazon OpenSearch Serverless (aoss) is unsupported in 0.1.4: self-hosted OpenSearch 2.11+ / 3.x and Amazon OpenSearch Service managed domains (service "es") only';

/** The SigV4 service: `es`, the only one; anything else (`aoss` of a JS caller) fails closed. */
function checkedService(service: unknown): "es" {
  if (service === undefined || service === "es") return "es";
  throw new OpenSearchSettingsError(
    service === "aoss"
      ? `auth.service is "aoss": ${SERVERLESS_UNSUPPORTED}`
      : 'auth.service is "es" (the only supported service)',
  );
}

type ResolvedAuth = ResolvedOpenSearchSettings["auth"];

/** Each auth kind's resolver: its secrets read and its fields checked. */
const AUTH: {
  readonly [K in OpenSearchAuth["kind"]]: (
    auth: Extract<OpenSearchAuth, { kind: K }>,
  ) => ResolvedAuth;
} = {
  none: (auth) => auth,
  basic: (auth) => ({
    kind: "basic",
    username: nonEmpty(auth.username, "auth.username"),
    password: nonEmpty(reveal(auth.password), "auth.password"),
  }),
  "api-key": (auth) => ({ kind: "api-key", apiKey: nonEmpty(reveal(auth.apiKey), "auth.apiKey") }),
  bearer: (auth) => ({ kind: "bearer", token: nonEmpty(reveal(auth.token), "auth.token") }),
  "aws-sigv4": (auth) => ({
    kind: "aws-sigv4",
    region: nonEmpty(auth.region, "auth.region"),
    service: checkedService(auth.service),
    credentials: auth.credentials,
  }),
};

function resolvedAuth(auth: OpenSearchAuth): ResolvedAuth {
  const resolve = (AUTH as Record<string, ((a: OpenSearchAuth) => ResolvedAuth) | undefined>)[
    auth.kind
  ];
  if (resolve === undefined)
    throw new OpenSearchSettingsError("auth.kind is none, basic, api-key, bearer or aws-sigv4");
  return resolve(auth);
}

/** The settings of the options: every secret read, every bound checked; an error names the setting, never a value. */
export function resolvedSettings(options: OpenSearchConnectionOptions): ResolvedOpenSearchSettings {
  const { url, host } = checkedUrl(reveal(options.url));
  if (host.endsWith(".aoss.amazonaws.com"))
    throw new OpenSearchSettingsError(
      `the url is an Amazon OpenSearch Serverless host: ${SERVERLESS_UNSUPPORTED}`,
    );
  const auth = resolvedAuth(options.auth ?? { kind: "none" });
  return {
    url,
    auth,
    caCert: options.caCert === undefined ? undefined : nonEmpty(reveal(options.caCert), "caCert"),
    requestTimeout: checkedTimeout(
      options.requestTimeout ?? DEFAULT_REQUEST_TIMEOUT,
      "requestTimeout",
      MIN_REQUEST_TIMEOUT,
      MAX_REQUEST_TIMEOUT,
    ),
    closeTimeout: checkedTimeout(
      options.closeTimeout ?? DEFAULT_CLOSE_TIMEOUT,
      "closeTimeout",
      1,
      MAX_REQUEST_TIMEOUT,
    ),
  };
}
