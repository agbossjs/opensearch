/**
 * The mutation shards of this package (agbossjs/agboss#1213, as agbossjs/postgres's): each the modules it mutates and the
 * tests that must kill them. Read by `stryker.config.mjs` (what to mutate) and `vitest.mutation.config.ts` (what to run);
 * `MUTATION_SHARD` picks one. The shards run against the in-memory cluster of `tests/support/fake-cluster.ts` and a local
 * HTTP server — no OpenSearch needed; the integration tests (`AGBOSS_OPENSEARCH_TEST_URL`) are not in a shard.
 * `timeoutMS`: 3 x the shard's dry-run overhead, 120 s at least (agbossjs/agboss#1367).
 */
export const SHARDS = {
  // the connection: auth headers, SigV4 signing, the credential refresh on 401/403, the bounds, the bounded stop (#954)
  connection: {
    mutate: [
      "src/connection/opensearch-connection.ts",
      "src/connection/sigv4-connection.ts",
      "src/connection/aws-sigv4.ts",
      "src/connection/settings.ts",
    ],
    tests: [
      "tests/connection/opensearch-connection.test.ts",
      "tests/connection/aws-sigv4.test.ts",
      "tests/connection/sigv4-connection.test.ts",
      "tests/connection/settings.test.ts",
    ],
    timeoutMS: 120_000,
  },
  // the index's shape, mapping, check, migration and ids
  "rag-schema": {
    mutate: ["src/rag/rag-schema.ts"],
    tests: ["tests/rag/opensearch-rag-schema.test.ts", "tests/rag/opensearch-rag-contract.test.ts"],
    timeoutMS: 120_000,
  },
  // the build: the $0 re-index, the generation, the staging, the pointer swap, the cleanup
  "rag-index": {
    mutate: ["src/rag/rag-index.ts", "src/rag/opensearch-hybrid-rag-source.ts"],
    tests: [
      "tests/rag/opensearch-rag-build.test.ts",
      "tests/rag/opensearch-rag-retrieve.test.ts",
      "tests/rag/opensearch-rag-contract.test.ts",
      // the source's start (`onInit`: the check, the migration)
      "tests/rag/opensearch-rag-schema.test.ts",
    ],
    timeoutMS: 180_000,
  },
  // the retrieval: the pointer read, the scope pre-filter, both arms, the filter, the fusion hand-over
  "rag-retrieve": {
    mutate: ["src/rag/rag-retrieve.ts", "src/rag/rag-query.ts"],
    tests: [
      "tests/rag/opensearch-rag-retrieve.test.ts",
      "tests/rag/opensearch-rag-contract.test.ts",
    ],
    timeoutMS: 120_000,
  },
  // the init-Job command
  cli: {
    mutate: ["src/cli.ts", "src/redaction.ts"],
    tests: ["tests/cli/*.test.ts"],
    timeoutMS: 120_000,
  },
};

/** The shard `MUTATION_SHARD` names (default `connection`); a name of none fails. */
export function chosenShard() {
  const name = process.env.MUTATION_SHARD ?? "connection";
  const shard = SHARDS[name];
  if (shard === undefined)
    throw new Error(`MUTATION_SHARD: "${name}" is none of ${Object.keys(SHARDS).join(", ")}`);
  return { name, ...shard };
}
