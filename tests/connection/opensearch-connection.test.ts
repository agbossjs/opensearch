import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import { OpenSearchConnection } from "../../src/connection/opensearch-connection.js";
import {
  resolvedSettings,
  type OpenSearchConnectionOptions,
} from "../../src/connection/settings.js";
import { OpenSearchResponseError, OpenSearchSettingsError } from "../../src/errors.js";
import { RealClock } from "../support/real-clock.js";

/**
 * `OpenSearchConnection` over a local HTTP server standing in for the cluster (agbossjs/opensearch#1): each auth kind's
 * headers, SigV4 for `es` (Serverless `aoss` refused) with a credential refresh on 403, the bounded timeout, the caller's signal, and the
 * bounded stop (`onAbandon` ends a hung request at once, #954).
 */
interface Seen {
  readonly headers: IncomingMessage["headers"];
  readonly method: string;
  readonly url: string;
  readonly body: string;
}

/** Options as a JavaScript caller writes them, outside the compiler's check (a service the types refuse). */
const fromJs = (options: object): OpenSearchConnectionOptions =>
  Object.assign({ url: "" }, options);

let server: Server | undefined;
const open: OpenSearchConnection[] = [];
const sockets = new Set<import("node:net").Socket>();

async function listening(
  handler: (seen: Seen, res: ServerResponse) => void,
): Promise<{ readonly url: string; readonly seen: Seen[] }> {
  const seen: Seen[] = [];
  server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const one = {
        headers: req.headers,
        method: req.method ?? "",
        url: req.url ?? "",
        body: Buffer.concat(chunks).toString(),
      };
      seen.push(one);
      handler(one, res);
    });
  });
  server.on("connection", (s) => {
    sockets.add(s);
    s.on("close", () => sockets.delete(s));
  });
  await new Promise<void>((resolve) => server?.listen(0, "127.0.0.1", resolve));
  return { url: `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`, seen };
}

const json = (res: ServerResponse, status: number, body: unknown): void => {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
};

function connect(options: OpenSearchConnectionOptions): OpenSearchConnection {
  const connection = new OpenSearchConnection(
    resolvedSettings(options),
    new RealClock(new Date("2026-01-02T03:04:05Z")),
  );
  open.push(connection);
  return connection;
}

afterEach(async () => {
  for (const c of open.splice(0)) c.onAbandon();
  for (const s of sockets) s.destroy();
  const closing = server;
  if (closing !== undefined)
    await new Promise<void>((resolve) => {
      closing.close(() => {
        resolve();
      });
    });
  server = undefined;
});

describe("auth", () => {
  it("Basic sends the user and password, API key and Bearer their Authorization header, none sends none", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, { ok: true });
    });
    await connect({ url, auth: { kind: "basic", username: "u", password: "p:w" } }).request({
      method: "GET",
      path: "/",
    });
    await connect({ url, auth: { kind: "api-key", apiKey: "KEY" } }).request({
      method: "GET",
      path: "/",
    });
    await connect({ url, auth: { kind: "bearer", token: { reveal: () => "TOK" } } }).request({
      method: "GET",
      path: "/",
    });
    await connect({ url }).request({ method: "GET", path: "/" });
    expect(seen.map((s) => s.headers.authorization)).toEqual([
      `Basic ${Buffer.from("u:p:w").toString("base64")}`,
      "ApiKey KEY",
      "Bearer TOK",
      undefined,
    ]);
  });

  it("AC4: AWS SigV4 signs es requests, with x-amz-content-sha256 and the session token", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const credentials = { accessKeyId: "AK", secretAccessKey: "SK", sessionToken: "ST" };
    await connect({ url, auth: { kind: "aws-sigv4", region: "eu-west-1", credentials } }).request({
      method: "POST",
      path: "/idx/_search",
      body: { query: { match_all: {} } },
    });
    await connect({
      url,
      auth: { kind: "aws-sigv4", region: "us-east-1", service: "es", credentials },
    }).request({
      method: "GET",
      path: "/idx/_doc/p-1",
    });
    const [es, es2] = seen;
    expect(es?.headers.authorization).toMatch(
      /^AWS4-HMAC-SHA256 Credential=AK\/20260102\/eu-west-1\/es\/aws4_request, SignedHeaders=.*x-amz-content-sha256.*x-amz-security-token.*, Signature=[0-9a-f]{64}$/u,
    );
    expect(es?.headers["x-amz-security-token"]).toBe("ST");
    expect(es?.headers["x-amz-date"]).toBe("20260102T030405Z");
    expect(es?.headers["x-amz-content-sha256"]).toMatch(/^[0-9a-f]{64}$/u);
    expect(es2?.headers.authorization).toContain("/us-east-1/es/aws4_request");
    // an empty body's hash, signed too
    expect(es2?.headers["x-amz-content-sha256"]).toBe(
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
  });

  it("AC4: a 403 asks the provider again, forced, and the retried request carries the fresh credentials", async () => {
    const { url, seen } = await listening((s, res) => {
      if (s.headers["x-amz-security-token"] === "FRESH") json(res, 200, { ok: 1 });
      else json(res, 403, { message: "expired" });
    });
    const asked: (boolean | undefined)[] = [];
    const connection = connect({
      url,
      auth: {
        kind: "aws-sigv4",
        region: "r",
        credentials: ({ forceRefresh }) => {
          asked.push(forceRefresh);
          return Promise.resolve({
            accessKeyId: "A",
            secretAccessKey: "S",
            sessionToken: forceRefresh === true ? "FRESH" : "OLD",
          });
        },
      },
    });
    const response = await connection.request({ method: "GET", path: "/" });
    expect(response.status).toBe(200);
    expect(asked).toEqual([false, true]);
    expect(seen).toHaveLength(2);
  });

  it("a 403 that stays is an OpenSearchResponseError after exactly one refresh", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 403, { message: "denied" });
    });
    const connection = connect({
      url,
      auth: {
        kind: "aws-sigv4",
        region: "r",
        credentials: { accessKeyId: "A", secretAccessKey: "S" },
      },
    });
    await expect(connection.request({ method: "GET", path: "/" })).rejects.toBeInstanceOf(
      OpenSearchResponseError,
    );
    expect(seen).toHaveLength(2);
  });

  it("Serverless is unsupported: service aoss and an aoss host fail closed with a clear error", () => {
    const aoss = fromJs({
      url: "https://x",
      auth: { kind: "aws-sigv4", region: "r", service: "aoss" },
    });
    expect(() => resolvedSettings(aoss)).toThrow(OpenSearchSettingsError);
    expect(() => resolvedSettings(aoss)).toThrow(/Serverless.*unsupported in 0\.1\.4/u);
    expect(() => resolvedSettings({ url: "https://abc.us-east-1.aoss.amazonaws.com" })).toThrow(
      /Serverless host/u,
    );
    expect(() =>
      resolvedSettings({
        url: "https://abc.us-east-1.aoss.amazonaws.com",
        auth: { kind: "aws-sigv4", region: "us-east-1" },
      }),
    ).toThrow(OpenSearchSettingsError);
    const other = fromJs({
      url: "https://x",
      auth: { kind: "aws-sigv4", region: "r", service: "execute-api" },
    });
    expect(() => resolvedSettings(other)).toThrow(/"es"/u);
    // a managed domain is fine, with or without the explicit service
    for (const service of [undefined, "es" as const])
      expect(
        resolvedSettings({
          url: "https://search-abc.eu-west-1.es.amazonaws.com",
          auth: { kind: "aws-sigv4", region: "eu-west-1", ...(service ? { service } : {}) },
        }).auth,
      ).toMatchObject({ kind: "aws-sigv4", service: "es" });
  });

  it("the class has no static named provide: the core's container would read it as a value provider and refuse it", () => {
    expect("provide" in OpenSearchConnection).toBe(false);
  });

  it("OpenSearchConnection.providers refuses aoss before the application starts", () => {
    expect(() =>
      OpenSearchConnection.providers({
        url: "https://abc.us-east-1.aoss.amazonaws.com",
        auth: { kind: "aws-sigv4", region: "us-east-1" },
      }),
    ).toThrow(/unsupported/u);
  });
});

describe("answers", () => {
  it("returns an accepted status as an answer and rejects any other >= 400 without the credentials in the message", async () => {
    const { url } = await listening((s, res) => {
      if (s.url === "/missing") json(res, 404, { found: false });
      else json(res, 500, { error: "boom" });
    });
    const connection = connect({
      url,
      auth: { kind: "basic", username: "user", password: "hunter2" },
    });
    expect(await connection.request({ method: "GET", path: "/missing", accept: [404] })).toEqual({
      status: 404,
      body: { found: false },
    });
    const failure = await connection
      .request({ method: "GET", path: "/other" })
      .catch((e: unknown) => e);
    expect(failure).toBeInstanceOf(OpenSearchResponseError);
    expect((failure as Error).message).toContain("500");
    expect((failure as Error).message).not.toContain("hunter2");
  });

  it("sends ndjson lines and the query string", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, { errors: false });
    });
    await connect({ url }).request({
      method: "POST",
      path: "/_bulk",
      lines: [{ index: { _id: "1" } }, { a: 1 }],
      query: { refresh: false, op_type: "create" },
    });
    expect(seen[0]?.body).toBe('{"index":{"_id":"1"}}\n{"a":1}\n');
    expect(seen[0]?.headers["content-type"]).toContain("ndjson");
    expect(seen[0]?.url).toBe("/_bulk?refresh=false&op_type=create");
  });
});

describe("bounds", () => {
  it("a request that is not answered ends at the requestTimeout", async () => {
    const { url } = await listening(() => undefined);
    const started = Date.now();
    await expect(
      connect({ url, requestTimeout: 100 }).request({ method: "GET", path: "/" }),
    ).rejects.toBeInstanceOf(OpenSearchResponseError);
    expect(Date.now() - started).toBeLessThan(3000);
  });

  it("the caller's AbortSignal ends a request in flight with its reason", async () => {
    const { url } = await listening(() => undefined);
    const stop = new AbortController();
    const pending = connect({ url }).request({ method: "GET", path: "/", signal: stop.signal });
    setTimeout(() => {
      stop.abort(new Error("stop"));
    }, 50);
    await expect(pending).rejects.toThrow("stop");
  });

  it("a signal aborted before the request sends nothing", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const stop = new AbortController();
    stop.abort(new Error("early"));
    await expect(
      connect({ url }).request({ method: "GET", path: "/", signal: stop.signal }),
    ).rejects.toThrow("early");
    expect(seen).toHaveLength(0);
  });

  it("#954: onAbandon destroys the sockets of a hung request synchronously", async () => {
    const { url } = await listening(() => undefined);
    const connection = connect({ url, requestTimeout: 60_000 });
    const pending = connection.request({ method: "GET", path: "/" }).catch((e: unknown) => e);
    await new Promise((r) => setTimeout(r, 100));
    expect(sockets.size).toBe(1);
    connection.onAbandon();
    const outcome = await pending;
    expect(outcome).toBeInstanceOf(Error);
    await new Promise((r) => setTimeout(r, 50));
    expect(sockets.size).toBe(0);
  });

  it("onDestroy closes within closeTimeout even with a hung request, and the connection then refuses requests", async () => {
    const { url } = await listening(() => undefined);
    const connection = connect({ url, requestTimeout: 60_000, closeTimeout: 200 });
    const pending = connection.request({ method: "GET", path: "/" }).catch((e: unknown) => e);
    await new Promise((r) => setTimeout(r, 50));
    const started = Date.now();
    await connection.onDestroy();
    expect(Date.now() - started).toBeLessThan(3000);
    await pending;
    await expect(connection.request({ method: "GET", path: "/" })).rejects.toThrow(/closed/u);
  });

  it("onInit pings the cluster", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    await connect({ url }).onInit();
    expect(seen.map((s) => `${s.method} ${s.url}`)).toEqual(["GET /"]);
  });
});
