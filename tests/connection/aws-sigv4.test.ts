import { describe, expect, it } from "vitest";
import {
  amzDateOf,
  canonicalPathOf,
  canonicalQueryOf,
  environmentCredentials,
  signAwsRequest,
} from "../../src/connection/aws-sigv4.js";

/** The signer of agbossjs/opensearch#1 (AC4): against AWS's published vector, and for the headers `es` needs. */
const credentials = {
  accessKeyId: "AKIDEXAMPLE",
  secretAccessKey: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
};
const now = new Date("2015-08-30T12:36:00Z");

describe("signAwsRequest", () => {
  it("reproduces AWS's get-vanilla test vector", () => {
    const signed = signAwsRequest({
      method: "GET",
      url: new URL("https://example.amazonaws.com/"),
      headers: {},
      body: undefined,
      region: "us-east-1",
      service: "service",
      credentials,
      now,
      signPayloadHash: false,
    });
    expect(signed.authorization).toBe(
      "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
    );
  });

  it("reproduces AWS's post-x-www-form-urlencoded test vector (a body, a content-type)", () => {
    const signed = signAwsRequest({
      method: "POST",
      url: new URL("https://example.amazonaws.com/"),
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: "Param1=value1",
      region: "us-east-1",
      service: "service",
      credentials,
      now,
      signPayloadHash: false,
    });
    expect(signed.authorization).toContain("SignedHeaders=content-type;host;x-amz-date");
    expect(signed.authorization).toContain(
      "Signature=ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a",
    );
  });

  it("signs x-amz-content-sha256 and the session token when there is one", () => {
    const signed = signAwsRequest({
      method: "POST",
      url: new URL("https://search-abc.us-east-1.es.amazonaws.com/idx/_search?size=1"),
      headers: { "content-type": "application/json" },
      body: '{"a":1}',
      region: "us-east-1",
      service: "es",
      credentials: { ...credentials, sessionToken: "TOKEN" },
      now,
    });
    expect(signed["x-amz-content-sha256"]).toBe(
      "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862",
    );
    expect(signed["x-amz-security-token"]).toBe("TOKEN");
    expect(signed.authorization).toContain(
      "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token",
    );
    expect(signed.authorization).toContain("/us-east-1/es/aws4_request");
  });

  it("a different body, region, service or time gives a different signature", () => {
    const base = {
      method: "POST",
      url: new URL("https://h.example/x"),
      headers: {},
      body: "a",
      region: "eu-west-1",
      service: "es",
      credentials,
      now,
    };
    const sig = (over: Partial<typeof base>) =>
      signAwsRequest({ ...base, ...over }).authorization?.split("Signature=")[1];
    const one = sig({});
    expect(sig({})).toBe(one);
    expect(sig({ body: "b" })).not.toBe(one);
    expect(sig({ region: "eu-west-2" })).not.toBe(one);
    expect(sig({ service: "other" })).not.toBe(one);
    expect(sig({ now: new Date(now.getTime() + 1000) })).not.toBe(one);
  });
});

describe("canonical forms", () => {
  it("sorts and encodes the query, and encodes each path segment once", () => {
    expect(canonicalQueryOf(new URL("https://h/?b=2&a=x y&a=1&c="))).toBe("a=1&a=x%20y&b=2&c=");
    expect(canonicalPathOf(new URL("https://h/idx/_doc/p-abc"))).toBe("/idx/_doc/p-abc");
    expect(canonicalPathOf(new URL("https://h/a%20b/c!d"))).toBe("/a%20b/c%21d");
    expect(amzDateOf(new Date("2026-01-02T03:04:05.678Z"))).toBe("20260102T030405Z");
  });
});

describe("environmentCredentials", () => {
  it("reads the standard variables and refuses when they are absent", async () => {
    const provider = environmentCredentials({
      AWS_ACCESS_KEY_ID: "A",
      AWS_SECRET_ACCESS_KEY: "S",
      AWS_SESSION_TOKEN: "T",
    });
    await expect(provider({})).resolves.toEqual({
      accessKeyId: "A",
      secretAccessKey: "S",
      sessionToken: "T",
    });
    await expect(environmentCredentials({})({})).rejects.toThrow(/AWS_ACCESS_KEY_ID/u);
  });
});

describe("canonical forms, by mutation (the sort, the encoding case, the header values)", () => {
  it("sorts the query by name, then by value, in either input order", () => {
    expect(canonicalQueryOf(new URL("https://h/?z=1&a=2&m=3&a=1&a=3&b=9"))).toBe(
      "a=1&a=2&a=3&b=9&m=3&z=1",
    );
    expect(canonicalQueryOf(new URL("https://h/?a=3&a=2&a=1"))).toBe("a=1&a=2&a=3");
    expect(canonicalQueryOf(new URL("https://h/?b=1&a=1"))).toBe("a=1&b=1");
    expect(canonicalQueryOf(new URL("https://h/?a=1&b=1"))).toBe("a=1&b=1");
    expect(canonicalQueryOf(new URL("https://h/?b=2&b=1&a=9"))).toBe("a=9&b=1&b=2");
  });

  it("encodes the reserved characters of a segment and of a query in upper-case hex", () => {
    expect(canonicalQueryOf(new URL("https://h/?q=*"))).toBe("q=%2A");
    expect(canonicalPathOf(new URL("https://h/a*b(c)'d!"))).toBe("/a%2Ab%28c%29%27d%21");
  });

  it("signs a header's value trimmed, its inner runs of spaces collapsed to one", () => {
    const sign = (value: string) =>
      signAwsRequest({
        method: "GET",
        url: new URL("https://example.amazonaws.com/"),
        headers: { "x-note": value },
        body: undefined,
        region: "us-east-1",
        service: "service",
        credentials,
        now,
        signPayloadHash: false,
      }).authorization;
    expect(sign("  a   b\t c  ")).toBe(sign("a b c"));
    expect(sign("a b")).not.toBe(sign("ab"));
  });

  it("signs the headers in name order with the canonical request AWS specifies", () => {
    const signed = signAwsRequest({
      method: "get",
      url: new URL("https://example.amazonaws.com/"),
      headers: { "my-header2": '"a   b   c"', "my-header1": "a   b   c" },
      body: undefined,
      region: "us-east-1",
      service: "service",
      credentials,
      now,
      signPayloadHash: false,
    });
    // AWS's get-header-value-multiline family: values trimmed and collapsed, names sorted
    expect(signed.authorization).toContain("SignedHeaders=host;my-header1;my-header2;x-amz-date");
  });
});

describe("environmentCredentials, each variable is required", () => {
  it("refuses with only the key id or only the secret, and sends no empty token", async () => {
    await expect(environmentCredentials({ AWS_ACCESS_KEY_ID: "A" })({})).rejects.toThrow(
      /not set/u,
    );
    await expect(environmentCredentials({ AWS_SECRET_ACCESS_KEY: "S" })({})).rejects.toThrow(
      /not set/u,
    );
    await expect(
      environmentCredentials({ AWS_ACCESS_KEY_ID: "A", AWS_SECRET_ACCESS_KEY: "S" })({}),
    ).resolves.toEqual({ accessKeyId: "A", secretAccessKey: "S" });
  });
});
