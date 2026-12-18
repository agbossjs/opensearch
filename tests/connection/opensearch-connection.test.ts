import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { getEventListeners } from "node:events";
import { afterEach, describe, expect, it, vi, type MockInstance } from "vitest";
import {
  OPENSEARCH_SETTINGS,
  OpenSearchConnection,
} from "../../src/connection/opensearch-connection.js";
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

const get = { method: "GET", path: "/" } as const;

/** An error's message without the class prefix (`OpenSearch: `) the error type puts first. */
const reason = (error: unknown): string => (error as Error).message.replace(/^OpenSearch: /u, "");

/** The `abort` of each call the connection's client transport makes, spied. */
function spyAborts(connection: OpenSearchConnection): MockInstance[] {
  const aborts: MockInstance[] = [];
  const real = connection.client.transport.request.bind(connection.client.transport) as (
    ...args: unknown[]
  ) => { abort(): void };
  vi.spyOn(connection.client.transport, "request").mockImplementation((...args: unknown[]) => {
    const call = real(...args);
    aborts.push(vi.spyOn(call, "abort"));
    return call;
  });
  return aborts;
}

/** A call that fails with `failure` (any value, as a client's callback may). */
function failingWith(connection: OpenSearchConnection, failure: unknown): void {
  vi.spyOn(connection.client.transport, "request").mockImplementation(() => ({
    then: (_resolve: unknown, reject: (reason: unknown) => void) => {
      reject(failure);
    },
    abort: () => undefined,
  }));
}

describe("the setting's token", () => {
  it("is named", () => {
    expect(OPENSEARCH_SETTINGS.description).toBe("OPENSEARCH_SETTINGS");
  });
});

describe("what is sent", () => {
  it("sends the JSON body of a request that has one and none for a request that has none", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = connect({ url });
    await connection.request({ method: "POST", path: "/i/_search", body: { size: 3 } });
    await connection.request({ method: "GET", path: "/i/_count" });
    expect(seen.map((s) => s.body)).toEqual(['{"size":3}', ""]);
    expect(seen[1]?.headers["content-length"]).toBeUndefined();
    expect(seen[0]?.headers["content-type"]).toContain("application/json");
  });

  it("sends the query of a request that has one only", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = connect({ url });
    await connection.request({ ...get, path: "/a", query: { size: 2 } });
    await connection.request({ ...get, path: "/b" });
    expect(seen.map((s) => s.url)).toEqual(["/a?size=2", "/b"]);
  });

  it("ping is a GET of the root", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = connect({ url });
    const spy = vi.spyOn(connection, "request");
    await connection.ping();
    expect(spy).toHaveBeenCalledExactlyOnceWith({ method: "GET", path: "/" });
  });

  it("hands the client the custom CA, and none when there is none", () => {
    const withCa = new OpenSearchConnection(
      resolvedSettings({ url: "https://h:9200", caCert: "PEM" }),
    );
    const without = new OpenSearchConnection(resolvedSettings({ url: "https://h:9200" }));
    open.push(withCa, without);
    expect(withCa.client.connectionPool.connections[0]?.ssl).toEqual({ ca: "PEM" });
    expect(without.client.connectionPool.connections[0]?.ssl).toBeNull();
  });
});

describe("a status the cluster answers", () => {
  it("rejects a 400 and quotes a text body, an object body and an empty one", async () => {
    const { url } = await listening((s, res) => {
      if (s.url === "/text") {
        res.writeHead(400, { "content-type": "text/plain" });
        res.end("plain words");
      } else if (s.url === "/object") json(res, 400, { error: "bad" });
      else if (s.url === "/null") {
        res.writeHead(400, { "content-type": "application/json" });
        res.end("null");
      } else json(res, 400, "x".repeat(301));
    });
    const connection = connect({ url });
    const message = async (path: string): Promise<string> =>
      reason(await connection.request({ ...get, path }).catch((e: unknown) => e));
    expect(await message("/text")).toBe("GET /text answered 400: plain words");
    expect(await message("/object")).toBe('GET /object answered 400: {"error":"bad"}');
    expect(await message("/null")).toBe('GET /null answered 400: ""');
    // 301 characters: cut at 300 with an ellipsis
    expect(await message("/long")).toBe(`GET /long answered 400: ${"x".repeat(300)}…`);
  });

  it("quotes a body of exactly 300 characters whole", async () => {
    const { url } = await listening((_s, res) => {
      res.writeHead(500, { "content-type": "text/plain" });
      res.end("y".repeat(300));
    });
    const failure = (await connect({ url })
      .request(get)
      .catch((e: unknown) => e)) as Error;
    expect(reason(failure)).toBe(`GET / answered 500: ${"y".repeat(300)}`);
  });

  it("returns an answer under 400 even when it lists no accepted status", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 399, { ok: 1 });
    });
    expect((await connect({ url }).request(get)).status).toBe(399);
  });

  it("a failed call is an OpenSearchResponseError naming the request, with the cause", async () => {
    const { url } = await listening(() => undefined);
    const connection = connect({ url });
    const cause = new Error("socket gone");
    failingWith(connection, cause);
    const failure = (await connection.request(get).catch((e: unknown) => e)) as Error;
    expect(failure).toBeInstanceOf(OpenSearchResponseError);
    expect(reason(failure)).toBe("GET / failed: socket gone");
    expect(failure.cause).toBe(cause);
  });

  it("a failure that is no Error is an unknown error", async () => {
    const { url } = await listening(() => undefined);
    const connection = connect({ url });
    failingWith(connection, "nope");
    const failure = (await connection.request(get).catch((e: unknown) => e)) as Error;
    expect(reason(failure)).toBe("GET / failed: unknown error");
    expect(failure.cause).toBe("nope");
  });
});

describe("the SigV4 refresh", () => {
  const sigv4 = (url: string, credentials?: object) =>
    ({
      url,
      auth: { kind: "aws-sigv4", region: "r", ...(credentials ? { credentials } : {}) },
    }) as OpenSearchConnectionOptions;
  const fixed = { accessKeyId: "A", secretAccessKey: "S" };

  it("a 401 is refreshed once as a 403 is", async () => {
    const { url, seen } = await listening((s, res) => {
      json(res, s.headers["x-amz-security-token"] === "NEW" ? 200 : 401, {});
    });
    const asked: (boolean | undefined)[] = [];
    const connection = connect({
      url,
      auth: {
        kind: "aws-sigv4",
        region: "r",
        credentials: ({ forceRefresh }) => {
          asked.push(forceRefresh);
          return Promise.resolve({ ...fixed, sessionToken: forceRefresh ? "NEW" : "OLD" });
        },
      },
    });
    expect((await connection.request(get)).status).toBe(200);
    expect(asked).toEqual([false, true]);
    expect(seen).toHaveLength(2);
  });

  it("a 403 the caller accepts is an answer: no refresh", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 403, {});
    });
    const connection = connect(sigv4(url, fixed));
    expect((await connection.request({ ...get, accept: [403] })).status).toBe(403);
    expect(seen).toHaveLength(1);
  });

  it("a 403 is no reason to retry with any other auth", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 403, {});
    });
    const connection = connect({ url, auth: { kind: "api-key", apiKey: "K" } });
    await expect(connection.request(get)).rejects.toBeInstanceOf(OpenSearchResponseError);
    expect(seen).toHaveLength(1);
  });

  it("a 404 is no reason to refresh", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 404, {});
    });
    const connection = connect(sigv4(url, fixed));
    await expect(connection.request(get)).rejects.toBeInstanceOf(OpenSearchResponseError);
    expect(seen).toHaveLength(1);
  });

  it("signs with the credentials of the environment when none are given", async () => {
    vi.stubEnv("AWS_ACCESS_KEY_ID", "ENVKEY");
    vi.stubEnv("AWS_SECRET_ACCESS_KEY", "ENVSECRET");
    try {
      const { url, seen } = await listening((_s, res) => {
        json(res, 200, {});
      });
      await connect(sigv4(url)).request(get);
      expect(seen[0]?.headers.authorization).toContain("Credential=ENVKEY/");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("signs with the host's clock when the connection has none", async () => {
    const { url, seen } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = new OpenSearchConnection(resolvedSettings(sigv4(url, fixed)));
    open.push(connection);
    const before = Date.now();
    await connection.request(get);
    const stamp = String(seen[0]?.headers["x-amz-date"]);
    const signedAt = Date.parse(
      stamp.replace(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/u, "$1-$2-$3T$4:$5:$6Z"),
    );
    expect(Math.abs(signedAt - before)).toBeLessThan(10_000);
  });
});

describe("the stop", () => {
  it("a finished request leaves nothing to abort and no listener on the signal", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = connect({ url });
    const aborts = spyAborts(connection);
    const stop = new AbortController();
    await connection.request({ ...get, signal: stop.signal });
    expect(getEventListeners(stop.signal, "abort")).toHaveLength(0);
    connection.onAbandon();
    expect(aborts).toHaveLength(1);
    expect(aborts[0]).not.toHaveBeenCalled();
  });

  it("a failed request leaves nothing to abort and no listener on the signal either", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 500, {});
    });
    const connection = connect({ url });
    const aborts = spyAborts(connection);
    const stop = new AbortController();
    await connection.request({ ...get, signal: stop.signal }).catch(() => undefined);
    expect(getEventListeners(stop.signal, "abort")).toHaveLength(0);
    connection.onAbandon();
    expect(aborts[0]).not.toHaveBeenCalled();
  });

  it("onAbandon refuses further requests and destroys the idle sockets", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = connect({ url });
    await connection.request(get);
    expect(sockets.size).toBe(1);
    connection.onAbandon();
    await expect(connection.request(get)).rejects.toThrow(/closed/u);
    await new Promise((r) => setTimeout(r, 50));
    expect(sockets.size).toBe(0);
  });

  it("onDestroy without a clock waits for the client and ends cleanly", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const connection = new OpenSearchConnection(resolvedSettings({ url }));
    open.push(connection);
    await connection.request(get);
    await connection.onDestroy();
    await expect(connection.request(get)).rejects.toThrow(/closed/u);
    await new Promise((r) => setTimeout(r, 50));
    expect(sockets.size).toBe(0);
  });

  it("onDestroy cancels the clock's wait once the client is closed", async () => {
    const { url } = await listening((_s, res) => {
      json(res, 200, {});
    });
    const signals: (AbortSignal | undefined)[] = [];
    class SpyClock extends RealClock {
      override sleep(
        delay: Parameters<RealClock["sleep"]>[0],
        signal?: AbortSignal,
      ): Promise<void> {
        signals.push(signal);
        return super.sleep(delay, signal);
      }
    }
    const connection = new OpenSearchConnection(resolvedSettings({ url }), new SpyClock());
    open.push(connection);
    await connection.onDestroy();
    expect(signals).toHaveLength(1);
    expect(signals[0]?.aborted).toBe(true);
  });
});
