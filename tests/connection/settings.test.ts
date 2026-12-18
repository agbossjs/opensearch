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
      isServerless: false,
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
