import type { OpenSearchConnectionOptions } from "./connection/settings.js";
import type { MigrateOpenSearchRagOptions } from "./rag/migrate-rag.js";

/** What `agboss-opensearch migrate`'s flags and environment ask for (agbossjs/agboss#701); a string is a usage problem. */

export type Env = Readonly<Record<string, string | undefined>>;

const VALUE_FLAGS: ReadonlySet<string> = new Set([
  "--index",
  "--dimensions",
  "--engine",
  "--similarity",
  "--region",
  "--service",
]);
const SWITCHES: ReadonlySet<string> = new Set(["--aws-sigv4"]);
const UNKNOWN_FLAG =
  "unknown flag (the flags: --index --dimensions --engine --similarity --aws-sigv4 --region --service)";

/** One flag with a value at `at`: its name, its value and where the next starts, or a problem. */
function valueFlagAt(
  rest: readonly string[],
  at: number,
  name: string,
  inline: string | undefined,
): { readonly name: string; readonly value: string; readonly next: number } | string {
  const value = inline ?? rest[at + 1];
  if (value === undefined || value === "") return `${name} needs a value`;
  return { name, value, next: inline === undefined ? at + 2 : at + 1 };
}

/** One flag at `at`: its name, its value and where the next starts, or a problem that never echoes a value. */
function flagAt(
  rest: readonly string[],
  at: number,
): { readonly name: string; readonly value: string; readonly next: number } | string {
  const arg = rest[at] ?? "";
  const eq = arg.startsWith("--") ? arg.indexOf("=") : -1;
  const name = eq < 0 ? arg : arg.slice(0, eq);
  const inline = eq < 0 ? undefined : arg.slice(eq + 1);
  if (SWITCHES.has(name))
    return inline === undefined ? { name, value: "", next: at + 1 } : `${name} takes no value`;
  return VALUE_FLAGS.has(name) ? valueFlagAt(rest, at, name, inline) : UNKNOWN_FLAG;
}

/** The flags: `--flag value` or `--flag=value`. */
export function flagsOf(rest: readonly string[]): ReadonlyMap<string, string> | string {
  const flags = new Map<string, string>();
  for (let at = 0; at < rest.length;) {
    const one = flagAt(rest, at);
    if (typeof one === "string") return one;
    flags.set(one.name, one.value);
    at = one.next;
  }
  return flags;
}

const CHOICES: readonly (readonly [string, readonly string[]])[] = [
  ["--engine", ["lucene", "faiss"]],
  ["--similarity", ["cosine", "dot", "l2"]],
];

/** A flag with a fixed set of values: a problem when it holds another. */
function choiceProblemOf(flags: ReadonlyMap<string, string>): string | undefined {
  for (const [name, allowed] of CHOICES) {
    const value = flags.get(name);
    if (value !== undefined && !allowed.includes(value)) return `${name} is ${allowed.join(", ")}`;
  }
  return undefined;
}

function awsConnection(
  flags: ReadonlyMap<string, string>,
  url: string,
): OpenSearchConnectionOptions | string {
  const region = flags.get("--region");
  if (region === undefined) return "--aws-sigv4 needs --region <region>";
  const service = flags.get("--service") ?? "es";
  if (service === "aoss")
    return "--service aoss (Amazon OpenSearch Serverless) is unsupported in 0.1.4: --service is es";
  if (service !== "es") return "--service is es";
  return { url, auth: { kind: "aws-sigv4", region, service } };
}

function envConnection(env: Env, url: string): OpenSearchConnectionOptions | string {
  const apiKey = env.OPENSEARCH_API_KEY;
  if (apiKey !== undefined && apiKey !== "") return { url, auth: { kind: "api-key", apiKey } };
  const username = env.OPENSEARCH_USERNAME;
  if (username === undefined || username === "") return { url };
  const password = env.OPENSEARCH_PASSWORD;
  if (password === undefined || password === "")
    return "OPENSEARCH_USERNAME needs OPENSEARCH_PASSWORD";
  return { url, auth: { kind: "basic", username, password } };
}

/** What the flags and the environment ask for; a string is a usage problem. */
export function targetOf(
  flags: ReadonlyMap<string, string>,
  env: Env,
): MigrateOpenSearchRagOptions | string {
  const index = flags.get("--index");
  if (index === undefined) return "migrate needs --index <name>";
  const dimensions = Number(flags.get("--dimensions"));
  if (!Number.isInteger(dimensions)) return "migrate needs --dimensions <n>, a whole number";
  const problem = choiceProblemOf(flags);
  if (problem !== undefined) return problem;
  const url = env.OPENSEARCH_URL;
  if (url === undefined || url === "") return "OPENSEARCH_URL is not set";
  const connection = flags.has("--aws-sigv4") ? awsConnection(flags, url) : envConnection(env, url);
  if (typeof connection === "string") return connection;
  const engine = flags.get("--engine");
  const similarity = flags.get("--similarity");
  return {
    connection,
    indexName: index,
    dimensions,
    ...(engine === undefined ? {} : { engine: engine as "lucene" | "faiss" }),
    ...(similarity === undefined ? {} : { similarity: similarity as "cosine" | "dot" | "l2" }),
  };
}
