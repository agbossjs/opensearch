import { describe, expect, it } from "vitest";
import { signAwsRequest } from "../../src/connection/aws-sigv4.js";
import { sigV4ConnectionClass, type SigV4State } from "../../src/connection/sigv4-connection.js";

/** The client `Connection` that signs (agbossjs/opensearch#1 AC4): the request it builds is signed as the signer would. */
const now = new Date("2026-01-02T03:04:05Z");
const credentials = { accessKeyId: "AK", secretAccessKey: "SK" };

function connectionTo(url: string, over: Partial<SigV4State> = {}) {
  const state: SigV4State = {
    region: "eu-west-1",
    service: "es",
    credentials,
    now: () => now,
    ...over,
  };
  const Signing = sigV4ConnectionClass(state);
  return new Signing({ url: new URL(url) });
}

/** What the signer gives the same request: the connection must sign exactly this. */
const expected = (
  url: string,
  method: string,
  headers: Record<string, string>,
  body?: string,
): Record<string, string> =>
  signAwsRequest({
    method,
    url: new URL(url),
    headers,
    body,
    region: "eu-west-1",
    service: "es",
    credentials,
    now,
  });

describe("SigV4 connection", () => {
  it("refuses to build a request when no credentials were fetched", () => {
    const connection = connectionTo("https://h:9243", { credentials: undefined });
    expect(() => connection.buildRequestObject({ method: "GET", path: "/" })).toThrow(
      "no AWS credentials were fetched for this request",
    );
  });

  it("signs the method, the path, the query, the body and the lower-cased headers, with the port in the host", () => {
    const connection = connectionTo("https://h:9243");
    const built = connection.buildRequestObject({
      method: "POST",
      path: "/idx/_search",
      querystring: "size=1",
      body: '{"a":1}',
      headers: { "Content-Type": "application/json", "X-Undefined": undefined },
    });
    const want = expected(
      "https://h:9243/idx/_search?size=1",
      "POST",
      { "content-type": "application/json" },
      '{"a":1}',
    );
    expect(built.headers).toEqual(want);
    expect(built.headers).not.toHaveProperty("x-undefined");
    expect((built.headers as Record<string, string>).host).toBe("h:9243");
    expect(built.path).toBe("/idx/_search?size=1");
  });

  it("a host with no port is signed with no port, and a request with no method is a GET", () => {
    const connection = connectionTo("https://h");
    const built = connection.buildRequestObject({ path: "/x" });
    expect(built.headers).toEqual(expected("https://h/x", "GET", {}));
    expect((built.headers as Record<string, string>).host).toBe("h");
  });

  it("drops an Authorization header it was given and signs a request with no body", () => {
    const connection = connectionTo("https://h:9243");
    const built = connection.buildRequestObject({
      method: "GET",
      path: "/",
      headers: { Authorization: "Basic xxx" },
    });
    expect(built.headers).toEqual(expected("https://h:9243/", "GET", {}));
  });
});
