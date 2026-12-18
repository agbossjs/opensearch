import type { MigrateOpenSearchRagOptions, MigrateOpenSearchRagReport } from "./rag/migrate-rag.js";
import { migrateOpenSearchRag } from "./rag/migrate-rag.js";
import { withoutPasswords } from "./redaction.js";
import type { OpenSearchConnectionOptions } from "./connection/settings.js";

/**
 * `agboss-opensearch migrate --index <name> --dimensions <n> [--engine lucene|faiss] [--similarity cosine|dot|l2]`: makes
 * (or checks) the kNN index of `OpenSearchHybridRagSource`, for a Kubernetes init Job. The cluster is `OPENSEARCH_URL`
 * with `OPENSEARCH_USERNAME` / `OPENSEARCH_PASSWORD` or `OPENSEARCH_API_KEY`, or `--aws-sigv4 --region <r> [--service
 * es|aoss]` (credentials from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`). Exit code 0 when the
 * index is ready, 1 when the run failed or the index differs, 2 for a wrong command line. Credentials are never printed.
 */

/** Where the command reads its environment and writes its lines. */
export interface CommandIo {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly out: (line: string) => void;
  readonly err: (line: string) => void;
}

/** How the command ended. */
export enum ExitCode {
  Ok = 0,
  Failed = 1,
  Usage = 2,
}

export const USAGE = `usage: agboss-opensearch migrate --index <name> --dimensions <n> [--engine lucene|faiss] [--similarity cosine|dot|l2]
  Makes the knn index of @agboss/opensearch's OpenSearchHybridRagSource when it is absent, and checks it when it
  exists (an index of another dimension, similarity or engine fails and is never changed). The cluster is
  OPENSEARCH_URL, with OPENSEARCH_USERNAME and OPENSEARCH_PASSWORD, or OPENSEARCH_API_KEY; or --aws-sigv4
  --region <region> [--service es|aoss] with the AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN
  variables. The flags: --index, --dimensions, --engine, --similarity, --aws-sigv4, --region, --service, --help (-h).`;

const VALUE_FLAGS: ReadonlySet<string> = new Set([
  "--index",
  "--dimensions",
  "--engine",
  "--similarity",
  "--region",
  "--service",
]);
const SWITCHES: ReadonlySet<string> = new Set(["--aws-sigv4"]);

/** The command's seams: the migration, a test's own. */
export interface CommandDeps {
  readonly migrate?: (options: MigrateOpenSearchRagOptions) => Promise<MigrateOpenSearchRagReport>;
}

/** The flags: `--flag value` or `--flag=value`; a problem is a string that never echoes a value. */
function flagsOf(rest: readonly string[]): ReadonlyMap<string, string> | string {
  const flags = new Map<string, string>();
  for (let at = 0; at < rest.length; at++) {
    const arg = rest[at] ?? "";
    const eq = arg.startsWith("--") ? arg.indexOf("=") : -1;
    const name = eq < 0 ? arg : arg.slice(0, eq);
    if (SWITCHES.has(name)) {
      if (eq >= 0) return `${name} takes no value`;
      flags.set(name, "");
    } else if (VALUE_FLAGS.has(name)) {
      const value = eq >= 0 ? arg.slice(eq + 1) : rest[++at];
      if (value === undefined || value === "") return `${name} needs a value`;
      flags.set(name, value);
    } else return "unknown flag (the flags: --index --dimensions --engine --similarity --aws-sigv4 --region --service)";
  }
  return flags;
}

/** What the flags and the environment ask for; a string is a usage problem. */
function targetOf(
  flags: ReadonlyMap<string, string>,
  env: CommandIo["env"],
): MigrateOpenSearchRagOptions | string {
  const index = flags.get("--index");
  if (index === undefined) return "migrate needs --index <name>";
  const dimensions = Number(flags.get("--dimensions"));
  if (!Number.isInteger(dimensions)) return "migrate needs --dimensions <n>, a whole number";
  const engine = flags.get("--engine");
  if (engine !== undefined && engine !== "lucene" && engine !== "faiss")
    return "--engine is lucene or faiss";
  const similarity = flags.get("--similarity");
  if (similarity !== undefined && !["cosine", "dot", "l2"].includes(similarity))
    return "--similarity is cosine, dot or l2";
  const url = env["OPENSEARCH_URL"];
  if (url === undefined || url === "") return "OPENSEARCH_URL is not set";
  const connection = connectionOf(flags, env, url);
  if (typeof connection === "string") return connection;
  return {
    connection,
    indexName: index,
    dimensions,
    ...(engine === undefined ? {} : { engine: engine as "lucene" | "faiss" }),
    ...(similarity === undefined ? {} : { similarity: similarity as "cosine" | "dot" | "l2" }),
  };
}

function connectionOf(
  flags: ReadonlyMap<string, string>,
  env: CommandIo["env"],
  url: string,
): OpenSearchConnectionOptions | string {
  if (flags.has("--aws-sigv4")) {
    const region = flags.get("--region");
    if (region === undefined) return "--aws-sigv4 needs --region <region>";
    const service = flags.get("--service") ?? "es";
    if (service !== "es" && service !== "aoss") return "--service is es or aoss";
    return { url, auth: { kind: "aws-sigv4", region, service } };
  }
  const username = env["OPENSEARCH_USERNAME"];
  const password = env["OPENSEARCH_PASSWORD"];
  const apiKey = env["OPENSEARCH_API_KEY"];
  if (apiKey !== undefined && apiKey !== "") return { url, auth: { kind: "api-key", apiKey } };
  if (username !== undefined && username !== "") {
    if (password === undefined || password === "") return "OPENSEARCH_USERNAME needs OPENSEARCH_PASSWORD";
    return { url, auth: { kind: "basic", username, password } };
  }
  return { url };
}

/** The command's whole run: the exit code, every line through `io`. */
export async function runCommand(
  argv: readonly string[],
  io: CommandIo,
  deps: CommandDeps = {},
): Promise<ExitCode> {
  const [command, ...rest] = argv;
  if (command === undefined || command === "--help" || command === "-h") {
    io.out(USAGE);
    return command === undefined ? ExitCode.Usage : ExitCode.Ok;
  }
  if (command !== "migrate") {
    // never echoed: it may be a URL or a secret typed in the wrong place
    io.err(`unknown command (the commands: migrate)\n${USAGE}`);
    return ExitCode.Usage;
  }
  if (rest.includes("--help") || rest.includes("-h")) {
    io.out(USAGE);
    return ExitCode.Ok;
  }
  const flags = flagsOf(rest);
  const target = typeof flags === "string" ? flags : targetOf(flags, io.env);
  if (typeof target === "string") {
    io.err(`${target}\n${USAGE}`);
    return ExitCode.Usage;
  }
  try {
    const report = await (deps.migrate ?? migrateOpenSearchRag)(target);
    io.out(
      `opensearch index ${report.indexName} ready: knn_vector(${String(report.dimensions)}, ${report.similarity}, ${report.engine})`,
    );
    return ExitCode.Ok;
  } catch (error) {
    io.err(withoutPasswords(error instanceof Error ? error.message : "the migration failed"));
    return ExitCode.Failed;
  }
}
