# CLAUDE.md — @agboss/opensearch

A hybrid-search (BM25 + kNN) `RagSource` on OpenSearch for AGBoss (agbossjs/agboss#701). It implements the core's RAG contracts (`@agboss/core/rag`); it never changes them. Models its RAG API on `@agboss/postgres/rag`.

## Supported targets

Self-hosted OpenSearch 2.11+ / 3.x and Amazon OpenSearch Service managed domains (`service: "es"`). Amazon OpenSearch Serverless (`aoss`) is unsupported in 0.1.4: `resolvedSettings` rejects `service: "aoss"` and `*.aoss.amazonaws.com` hosts fail-closed, and there is no `_refresh`-less poll path. There is no `searchPipeline`: the fusion is the `@Rag`'s, run by the core over `retrieveArms`. A filter property `undefined` is no clause; `null` is `must_not exists`. `deleteScope` removes every generation of a scope and its pointer.

## Stack

TypeScript strict, ESM, Node 22+ · `@opensearch-project/opensearch` 3.x · zod for every body read back · Vitest (unit on an in-memory cluster, integration on `AGBOSS_OPENSEARCH_TEST_URL`, skipped when unset) · Stryker on the shards of `scripts/mutation-shards.mjs`.

## Commands

- `npm run check:static` — root allowlist, format, suppressions, lint, types, knip, API report, docs.
- `npx vitest run --maxWorkers=1` — the unit tests; the integration tests join them when `AGBOSS_OPENSEARCH_TEST_URL=http://127.0.0.1:9200` names a cluster (`docker run -d --name agboss-os-test -p 9200:9200 -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true -e OPENSEARCH_JAVA_OPTS=-Xmx512m opensearchproject/opensearch:2.19.0`).
- `npm run check:api` / `npm run api:update` — the API report `api/opensearch.api.md`; `npm run check:docs` — every `ts` block of README.md, CLAUDE.md and `wiki/Knowledge-bases-on-OpenSearch.md` compiles.
- `MUTATION_SHARD=<shard> npm run test:mutation` — Stryker on one shard (connection, rag-schema, rag-index, rag-retrieve, cli), `--concurrency 1` on a shared machine.

## Architecture

- `src/connection/` — `OpenSearchConnection` (DI token `OPENSEARCH_SETTINGS`; `providers(options)`; never a static named `provide`: the core reads it as a value provider and refuses the class), the `OpenSearchRequester` port the source depends on (one HTTP request; tests fake it), the zero-SDK SigV4 signer (`aws-sigv4.ts`) and the client `Connection` subclass that signs (`sigv4-connection.ts`; credentials are fetched before each request, refreshed once on 401/403).
- `src/rag/` — the source, the index mapping and its check/migrate (`rag-schema.ts`), the generation build (`rag-index.ts`), the arms and queries (`rag-retrieve.ts`, `rag-query.ts`), the data map.
- Reader atomicity: chunks carry `scope_generation`; a pointer document per scope (`_id` from `pointerIdOf`) names the active one; a build stages `active + 1 + random(2^30)` (unique per build, above the active), swaps the pointer by `if_seq_no`/`if_primary_term` (or `op_type=create`), keeps the previous generation one build, deletes older ones.
- Tests: unit on `tests/support/fake-cluster.ts`; integration (`tests/integration`, a real cluster, skipped without `AGBOSS_OPENSEARCH_TEST_URL`) incl. the agent end-to-end test `opensearch-agent-e2e.test.ts` (`@Agent` + `@Rag` + `@Budget` + `CostLedger`, priced test-double model providers).
- `bin/agboss-opensearch.js` → `src/cli.ts`: `migrate`.
