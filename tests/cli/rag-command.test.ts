import { describe, expect, it } from "vitest";
import { ExitCode, runCommand, USAGE, type CommandIo } from "../../src/cli.js";
import { OpenSearchRagSchemaError } from "../../src/errors.js";
import type { MigrateOpenSearchRagOptions } from "../../src/rag/migrate-rag.js";

/** `agboss-opensearch migrate` (AC4, agbossjs/opensearch#1): flags, environment, output and exit codes, no credential printed. */
function run(
  argv: string[],
  env: Record<string, string> = { OPENSEARCH_URL: "http://h:9200" },
  migrate?: (o: MigrateOpenSearchRagOptions) => Promise<never>,
) {
  const out: string[] = [];
  const err: string[] = [];
  const io: CommandIo = { env, out: (l) => out.push(l), err: (l) => err.push(l) };
  const seen: MigrateOpenSearchRagOptions[] = [];
  const done = runCommand(argv, io, {
    migrate:
      migrate ??
      ((options) => {
        seen.push(options);
        return Promise.resolve({
          result: "created" as const,
          indexName: options.indexName ?? "agboss_rag_chunks",
          dimensions: options.dimensions,
          similarity: options.similarity ?? "cosine",
          engine: options.engine ?? "lucene",
        });
      }),
  });
  return { done, out, err, seen };
}

describe("migrate", () => {
  it("prints the ready line and exits 0", async () => {
    const r = run(["migrate", "--index", "my_idx", "--dimensions", "1536"]);
    expect(await r.done).toBe(ExitCode.Ok);
    expect(r.out).toEqual(["opensearch index my_idx ready: knn_vector(1536, cosine, lucene)"]);
    expect(r.seen[0]).toMatchObject({
      indexName: "my_idx",
      dimensions: 1536,
      connection: { url: "http://h:9200" },
    });
  });

  it("passes --engine, --similarity and the flags in --flag=value form", async () => {
    const r = run([
      "migrate",
      "--index=i",
      "--dimensions=8",
      "--engine",
      "faiss",
      "--similarity=l2",
    ]);
    expect(await r.done).toBe(ExitCode.Ok);
    expect(r.out[0]).toBe("opensearch index i ready: knn_vector(8, l2, faiss)");
  });

  it("reads Basic and API-key credentials from the environment and AWS SigV4 from flags", async () => {
    const base = { OPENSEARCH_URL: "http://h" };
    const basic = run(["migrate", "--index", "i", "--dimensions", "3"], {
      ...base,
      OPENSEARCH_USERNAME: "u",
      OPENSEARCH_PASSWORD: "p",
    });
    await basic.done;
    expect(basic.seen[0]?.connection.auth).toEqual({ kind: "basic", username: "u", password: "p" });
    const key = run(["migrate", "--index", "i", "--dimensions", "3"], {
      ...base,
      OPENSEARCH_API_KEY: "k",
    });
    await key.done;
    expect(key.seen[0]?.connection.auth).toEqual({ kind: "api-key", apiKey: "k" });
    const aws = run(
      [
        "migrate",
        "--index",
        "i",
        "--dimensions",
        "3",
        "--aws-sigv4",
        "--region",
        "eu-west-1",
        "--service",
        "es",
      ],
      base,
    );
    await aws.done;
    expect(aws.seen[0]?.connection.auth).toEqual({
      kind: "aws-sigv4",
      region: "eu-west-1",
      service: "es",
    });
  });

  it("--service aoss (Serverless) exits 2 naming that it is unsupported, and runs nothing", async () => {
    const r = run(
      [
        "migrate",
        "--index",
        "i",
        "--dimensions",
        "3",
        "--aws-sigv4",
        "--region",
        "eu-west-1",
        "--service",
        "aoss",
      ],
      { OPENSEARCH_URL: "http://h" },
    );
    expect(await r.done).toBe(ExitCode.Usage);
    expect(r.err.join("\n")).toMatch(/aoss.*unsupported in 0\.1\.4/u);
    expect(r.seen).toHaveLength(0);
  });

  it("M2: a mismatch exits 1 naming both dimensions and printing no credential", async () => {
    const r = run(
      ["migrate", "--index", "i", "--dimensions", "768"],
      { OPENSEARCH_URL: "http://u:hunter2@h:9200" },
      () =>
        Promise.reject(
          new OpenSearchRagSchemaError(
            "index i: the index holds vectors of 1536 dimensions, not 768 at http://u:hunter2@h:9200/i",
          ),
        ),
    );
    expect(await r.done).toBe(ExitCode.Failed);
    expect(r.err.join("\n")).toContain("1536");
    expect(r.err.join("\n")).toContain("768");
    expect(r.err.join("\n")).not.toContain("hunter2");
    expect(r.out).toEqual([]);
  });

  it("exits 2 with the usage for a missing flag, URL or value, an unknown flag and an unknown command, echoing none", async () => {
    const cases: [string[], Record<string, string>][] = [
      [["migrate", "--dimensions", "3"], { OPENSEARCH_URL: "http://h" }],
      [["migrate", "--index", "i"], { OPENSEARCH_URL: "http://h" }],
      [["migrate", "--index", "i", "--dimensions", "3"], {}],
      [["migrate", "--index", "i", "--dimensions", "x"], { OPENSEARCH_URL: "http://h" }],
      [
        ["migrate", "--index", "i", "--dimensions", "3", "--engine", "nmslib"],
        { OPENSEARCH_URL: "http://h" },
      ],
      [
        ["migrate", "--index", "i", "--dimensions", "3", "--similarity", "x"],
        { OPENSEARCH_URL: "http://h" },
      ],
      [
        ["migrate", "--index", "i", "--dimensions", "3", "--password=secretvalue"],
        { OPENSEARCH_URL: "http://h" },
      ],
      [["migrate", "--index"], { OPENSEARCH_URL: "http://h" }],
      [
        ["migrate", "--index", "i", "--dimensions", "3", "--aws-sigv4"],
        { OPENSEARCH_URL: "http://h" },
      ],
      [
        ["migrate", "--index", "i", "--dimensions", "3", "--aws-sigv4=1", "--region", "r"],
        { OPENSEARCH_URL: "http://h" },
      ],
      [
        [
          "migrate",
          "--index",
          "i",
          "--dimensions",
          "3",
          "--aws-sigv4",
          "--region",
          "r",
          "--service",
          "x",
        ],
        { OPENSEARCH_URL: "http://h" },
      ],
      [
        ["migrate", "--index", "i", "--dimensions", "3"],
        { OPENSEARCH_URL: "http://h", OPENSEARCH_USERNAME: "u" },
      ],
      [["frobnicate", "https://u:secretvalue@h"], {}],
      [[], {}],
    ];
    for (const [argv, env] of cases) {
      const r = run(argv, env);
      expect(await r.done, argv.join(" ")).toBe(ExitCode.Usage);
      expect(r.err.join("\n") + r.out.join("\n")).toContain("usage:");
      expect(r.err.join("\n")).not.toContain("secretvalue");
    }
  });

  it("--help prints the usage and exits 0", async () => {
    const r = run(["migrate", "--help"]);
    expect(await r.done).toBe(ExitCode.Ok);
    expect(r.out[0]).toContain("usage: agboss-opensearch migrate");
  });
});

describe("the command line's words", () => {
  it("no command and an unknown command are usage errors that say so, first, then the usage", async () => {
    const none = run([]);
    expect(await none.done).toBe(ExitCode.Usage);
    expect(none.err[0]).toMatch(
      /^no command \(the commands: migrate\)\nusage: agboss-opensearch migrate/u,
    );
    const other = run(["frobnicate"]);
    expect(await other.done).toBe(ExitCode.Usage);
    expect(other.err[0]).toMatch(
      /^unknown command \(the commands: migrate\)\nusage: agboss-opensearch migrate/u,
    );
    expect(other.err[0]).not.toContain("frobnicate");
  });

  it("-h and --help, anywhere on the line, print the usage and exit 0, even with no valid command", async () => {
    for (const argv of [
      ["-h"],
      ["--help"],
      ["migrate", "-h"],
      ["nonsense", "--help"],
      ["migrate", "--index", "i", "-h"],
    ]) {
      const r = run(argv);
      expect(await r.done, argv.join(" ")).toBe(ExitCode.Ok);
      expect(r.out).toEqual([USAGE]);
      expect(r.err).toEqual([]);
      expect(r.seen).toHaveLength(0);
    }
  });

  it("a line with neither flag is no request for help", async () => {
    const r = run(["migrate", "--index", "help", "--dimensions", "3"]);
    expect(await r.done).toBe(ExitCode.Ok);
    expect(r.seen).toHaveLength(1);
  });

  it("a failure that is no Error is reported as a failed migration, exit 1", async () => {
    const lines: string[] = [];
    const io: CommandIo = {
      env: { OPENSEARCH_URL: "http://h" },
      out: () => undefined,
      err: (line) => lines.push(line),
    };
    const refusing = {
      then: (_resolve: unknown, reject: (reason: unknown) => void) => {
        reject("a plain value with http://u:topsecret@h");
      },
    };
    const code = await runCommand(["migrate", "--index", "i", "--dimensions", "3"], io, {
      migrate: () => refusing as never,
    });
    expect(code).toBe(ExitCode.Failed);
    expect(lines).toEqual(["the migration failed"]);
  });
});
