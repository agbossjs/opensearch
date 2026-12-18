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
      /** `"es"` for managed domains (default); `"aoss"` for Amazon OpenSearch Serverless. */
      readonly service?: "es" | "aoss";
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
        readonly service: "es" | "aoss";
        readonly credentials: AwsCredentials | AwsCredentialsProvider | undefined;
      };
  readonly caCert: string | undefined;
  readonly requestTimeout: number;
  readonly closeTimeout: number;
  readonly isServerless: boolean;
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

/** The settings of the options: every secret read, every bound checked; an error names the setting, never a value. */
export function resolvedSettings(options: OpenSearchConnectionOptions): ResolvedOpenSearchSettings {
  const url = nonEmpty(reveal(options.url), "url");
  let host: string;
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:")
      throw new Error("protocol");
    host = parsed.hostname;
  } catch {
    throw new OpenSearchSettingsError("url is not an http(s) URL");
  }
  const requestTimeout = options.requestTimeout ?? DEFAULT_REQUEST_TIMEOUT;
  if (
    !Number.isInteger(requestTimeout) ||
    requestTimeout < MIN_REQUEST_TIMEOUT ||
    requestTimeout > MAX_REQUEST_TIMEOUT
  )
    throw new OpenSearchSettingsError(
      `requestTimeout is ${String(requestTimeout)} ms, not a whole number from ${String(MIN_REQUEST_TIMEOUT)} to ${String(MAX_REQUEST_TIMEOUT)}`,
    );
  const closeTimeout = options.closeTimeout ?? DEFAULT_CLOSE_TIMEOUT;
  if (!Number.isInteger(closeTimeout) || closeTimeout < 1 || closeTimeout > MAX_REQUEST_TIMEOUT)
    throw new OpenSearchSettingsError("closeTimeout is not a whole number of ms from 1 to 60000");
  const auth = options.auth ?? { kind: "none" as const };
  let resolved: ResolvedOpenSearchSettings["auth"];
  switch (auth.kind) {
    case "none":
      resolved = auth;
      break;
    case "basic":
      resolved = {
        kind: "basic",
        username: nonEmpty(auth.username, "auth.username"),
        password: nonEmpty(reveal(auth.password), "auth.password"),
      };
      break;
    case "api-key":
      resolved = { kind: "api-key", apiKey: nonEmpty(reveal(auth.apiKey), "auth.apiKey") };
      break;
    case "bearer":
      resolved = { kind: "bearer", token: nonEmpty(reveal(auth.token), "auth.token") };
      break;
    case "aws-sigv4":
      resolved = {
        kind: "aws-sigv4",
        region: nonEmpty(auth.region, "auth.region"),
        service: auth.service ?? "es",
        credentials: auth.credentials,
      };
      break;
    default:
      throw new OpenSearchSettingsError("auth.kind is none, basic, api-key, bearer or aws-sigv4");
  }
  const isServerless =
    (resolved.kind === "aws-sigv4" && resolved.service === "aoss") ||
    host.endsWith(".aoss.amazonaws.com");
  return {
    url,
    auth: resolved,
    caCert: options.caCert === undefined ? undefined : nonEmpty(reveal(options.caCert), "caCert"),
    requestTimeout,
    closeTimeout,
    isServerless,
  };
}
