import { createHash, createHmac } from "node:crypto";

/**
 * AWS Signature Version 4 with no SDK (agbossjs/opensearch#1): the `Authorization` header of one request to
 * OpenSearch Service (`es`; Serverless `aoss` is unsupported by the connection in 0.1.4). `x-amz-content-sha256` is always
 * signed and `x-amz-security-token` whenever the credentials carry a session token.
 */

/** The credentials one request is signed with. */
export interface AwsCredentials {
  readonly accessKeyId: string;
  readonly secretAccessKey: string;
  readonly sessionToken?: string | undefined;
}

/** Where credentials come from, asked for each request (so rotated IAM credentials are picked up). */
export type AwsCredentialsProvider = (options: {
  readonly signal?: AbortSignal | undefined;
  /** Set after the service refused the last credentials (401/403): fetch fresh ones, not a cached copy. */
  readonly forceRefresh?: boolean | undefined;
}) => Promise<AwsCredentials>;

/** What to sign. */
export interface SignRequest {
  readonly method: string;
  readonly url: URL;
  /** Lowercase header names; `host`, `x-amz-*` and `authorization` are set by the signer. */
  readonly headers: Readonly<Record<string, string>>;
  readonly body: string | Uint8Array | undefined;
  readonly region: string;
  /** The signing name of the service: `es`. */
  readonly service: string;
  readonly credentials: AwsCredentials;
  /** Whether `x-amz-content-sha256` is sent and signed (default true). */
  readonly signPayloadHash?: boolean;
  readonly now: Date;
}

const sha256Hex = (data: string | Uint8Array): string =>
  createHash("sha256").update(data).digest("hex");
const hmac = (key: string | Uint8Array, data: string): Buffer =>
  createHmac("sha256", key).update(data).digest();

/** RFC 3986 encoding of one path or query component, as SigV4 canonicalizes it. */
const encoded = (text: string): string =>
  encodeURIComponent(text).replace(
    /[!'()*]/gu,
    (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`,
  );

/** `YYYYMMDD'T'HHMMSS'Z'`. */
export const amzDateOf = (now: Date): string => now.toISOString().replace(/[:-]|\.\d{3}/gu, "");

/** The order of two strings by code unit. */
const order = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/** The canonical query: each name and value encoded, sorted by name then value. */
export function canonicalQueryOf(url: URL): string {
  const pairs = [...url.searchParams.entries()].map(([k, v]) => [encoded(k), encoded(v)] as const);
  pairs.sort(([a, av], [b, bv]) => order(a, b) || order(av, bv));
  return pairs.map(([k, v]) => `${k}=${v}`).join("&");
}

/** The canonical path: each segment encoded once (the service is not S3: no double encoding of `%`). */
export function canonicalPathOf(url: URL): string {
  return url.pathname
    .split("/")
    .map((segment) => encoded(decodeURIComponent(segment)))
    .join("/");
}

/** The headers to send: the request's own plus `host`, `x-amz-date`, `x-amz-content-sha256`, token and `authorization`. */
export function signAwsRequest(request: SignRequest): Record<string, string> {
  const { url, credentials, region, service } = request;
  const amzDate = amzDateOf(request.now);
  const day = amzDate.slice(0, 8);
  const payloadHash = sha256Hex(request.body ?? "");
  const headers: Record<string, string> = {
    ...request.headers,
    host: url.host,
    "x-amz-date": amzDate,
    ...(request.signPayloadHash === false ? {} : { "x-amz-content-sha256": payloadHash }),
    ...(credentials.sessionToken === undefined
      ? {}
      : { "x-amz-security-token": credentials.sessionToken }),
  };
  const sorted = Object.entries(headers).sort(([a], [b]) => order(a, b));
  const canonicalHeaders = sorted
    .map(([name, value]) => `${name}:${value.trim().replace(/\s+/gu, " ")}\n`)
    .join("");
  const signedHeaders = sorted.map(([name]) => name).join(";");
  const canonical = [
    request.method.toUpperCase(),
    canonicalPathOf(url),
    canonicalQueryOf(url),
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join("\n");
  const scope = `${day}/${region}/${service}/aws4_request`;
  const toSign = ["AWS4-HMAC-SHA256", amzDate, scope, sha256Hex(canonical)].join("\n");
  const key = hmac(
    hmac(hmac(hmac(`AWS4${credentials.secretAccessKey}`, day), region), service),
    "aws4_request",
  );
  const signature = hmac(key, toSign).toString("hex");
  return {
    ...headers,
    authorization: `AWS4-HMAC-SHA256 Credential=${credentials.accessKeyId}/${scope}, SignedHeaders=${signedHeaders}, Signature=${signature}`,
  };
}

/** Credentials from the standard environment variables; refuses when absent. */
export function environmentCredentials(
  env: Readonly<Record<string, string | undefined>> = process.env,
): AwsCredentialsProvider {
  return () => {
    const accessKeyId = env.AWS_ACCESS_KEY_ID;
    const secretAccessKey = env.AWS_SECRET_ACCESS_KEY;
    if (!accessKeyId || !secretAccessKey)
      return Promise.reject(
        new Error(
          "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are not set: no credentials to sign with",
        ),
      );
    return Promise.resolve({
      accessKeyId,
      secretAccessKey,
      ...(env.AWS_SESSION_TOKEN ? { sessionToken: env.AWS_SESSION_TOKEN } : {}),
    });
  };
}
