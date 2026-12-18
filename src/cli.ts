import { flagsOf, targetOf } from "./cli-target.js";
import { migrateOpenSearchRag } from "./rag/migrate-rag.js";
import type { MigrateOpenSearchRagOptions, MigrateOpenSearchRagReport } from "./rag/migrate-rag.js";
import { withoutPasswords } from "./redaction.js";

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

/** The command's seams: the migration, a test's own. */
export interface CommandDeps {
  readonly migrate?: (options: MigrateOpenSearchRagOptions) => Promise<MigrateOpenSearchRagReport>;
}

const readyLine = (report: MigrateOpenSearchRagReport): string =>
  `opensearch index ${report.indexName} ready: knn_vector(${String(report.dimensions)}, ${report.similarity}, ${report.engine})`;

/** The target of a `migrate` run, or the usage problem. */
function parsedTarget(
  rest: readonly string[],
  env: CommandIo["env"],
): MigrateOpenSearchRagOptions | string {
  const flags = flagsOf(rest);
  return typeof flags === "string" ? flags : targetOf(flags, env);
}

const wantsHelp = (argv: readonly string[]): boolean =>
  argv.some((arg) => arg === "--help" || arg === "-h");

/** The command's whole run: the exit code, every line through `io`. */
export async function runCommand(
  argv: readonly string[],
  io: CommandIo,
  deps: CommandDeps = {},
): Promise<ExitCode> {
  const [command, ...rest] = argv;
  if (command === undefined) return usage(io, "no command (the commands: migrate)");
  if (wantsHelp(argv)) {
    io.out(USAGE);
    return ExitCode.Ok;
  }
  // never echoed: it may be a URL or a secret typed in the wrong place
  if (command !== "migrate") return usage(io, "unknown command (the commands: migrate)");
  const target = parsedTarget(rest, io.env);
  if (typeof target === "string") return usage(io, target);
  try {
    io.out(readyLine(await (deps.migrate ?? migrateOpenSearchRag)(target)));
    return ExitCode.Ok;
  } catch (error) {
    io.err(withoutPasswords(error instanceof Error ? error.message : "the migration failed"));
    return ExitCode.Failed;
  }
}

function usage(io: CommandIo, problem: string): ExitCode {
  io.err(`${problem}\n${USAGE}`);
  return ExitCode.Usage;
}
