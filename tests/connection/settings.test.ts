import { describe, expect, it } from "vitest";
import { resolvedSettings } from "../../src/connection/settings.js";
import { OpenSearchSettingsError } from "../../src/errors.js";

/** The settings' checks: each error names the setting and never a secret. */
describe("resolvedSettings", () => {
  it("reads a secret through reveal() and defaults the bounds", () => {
    const s = resolvedSettings({
      url: { reveal: () => "https://h:9200" },
      auth: { kind: "api-key", apiKey: { reveal: () => "K" } },
    });
    expect(s).toMatchObject({
      url: "https://h:9200",
      requestTimeout: 10_000,
      closeTimeout: 5_000,
    });
    expect(s.auth).toEqual({ kind: "api-key", apiKey: "K" });
  });

  it("refuses an empty or non-http url, an out-of-range timeout and an empty credential", () => {
    expect(() => resolvedSettings({ url: "" })).toThrow(OpenSearchSettingsError);
    expect(() => resolvedSettings({ url: "ftp://h" })).toThrow(/http\(s\)/u);
    expect(() => resolvedSettings({ url: "not a url" })).toThrow(/http\(s\)/u);
    expect(() => resolvedSettings({ url: "http://h", requestTimeout: 99 })).toThrow(
      /requestTimeout/u,
    );
    expect(() => resolvedSettings({ url: "http://h", requestTimeout: 60_001 })).toThrow(
      /requestTimeout/u,
    );
    expect(() => resolvedSettings({ url: "http://h", requestTimeout: 1.5 })).toThrow(
      /requestTimeout/u,
    );
    expect(() => resolvedSettings({ url: "http://h", closeTimeout: 0 })).toThrow(/closeTimeout/u);
    expect(() =>
      resolvedSettings({ url: "http://h", auth: { kind: "basic", username: "u", password: "" } }),
    ).toThrow(/password/u);
    expect(() =>
      resolvedSettings({ url: "http://h", auth: { kind: "aws-sigv4", region: "" } }),
    ).toThrow(/region/u);
    expect(() => resolvedSettings({ url: "http://h", caCert: "" })).toThrow(/caCert/u);
  });

  it("a message never holds the url's password or a secret's value", () => {
    try {
      resolvedSettings({ url: "http://u:topsecret@h", requestTimeout: 1 });
    } catch (error) {
      expect(String(error)).not.toContain("topsecret");
    }
  });
});

describe("resolvedSettings messages, each names its setting", () => {
  const fail = (options: object): string => {
    try {
      resolvedSettings(Object.assign({ url: "http://h" }, options));
    } catch (error) {
      expect(error).toBeInstanceOf(OpenSearchSettingsError);
      return (error as Error).message.replace(/^OpenSearchConnection: /u, "");
    }
    return "no error";
  };

  it("names the url, the credential, the region and the kind that is wrong", () => {
    expect(fail({ url: "" })).toBe("url is empty");
    expect(fail({ url: "ftp://h" })).toBe("url is not an http(s) URL");
    expect(fail({ url: "nonsense" })).toBe("url is not an http(s) URL");
    expect(fail({ auth: { kind: "basic", username: "", password: "p" } })).toBe(
      "auth.username is empty",
    );
    expect(fail({ auth: { kind: "api-key", apiKey: "" } })).toBe("auth.apiKey is empty");
    expect(fail({ auth: { kind: "bearer", token: "" } })).toBe("auth.token is empty");
    expect(fail({ auth: { kind: "aws-sigv4", region: "" } })).toBe("auth.region is empty");
    expect(fail({ auth: { kind: "kerberos" } })).toBe(
      "auth.kind is none, basic, api-key, bearer or aws-sigv4",
    );
  });

  it("a service that is not es and not aoss is named as such, aoss as Serverless", () => {
    const other = fail({ auth: { kind: "aws-sigv4", region: "r", service: "execute-api" } });
    expect(other).toBe('auth.service is "es" (the only supported service)');
    expect(fail({ auth: { kind: "aws-sigv4", region: "r", service: "aoss" } })).toContain(
      'auth.service is "aoss": Amazon OpenSearch Serverless',
    );
  });
});
