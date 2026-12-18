# @agboss/opensearch

Hybrid-search (BM25 + kNN) knowledge base for [AGBoss](https://agboss.dev) agents on OpenSearch: one `RagSource` that finds a passage by its exact words and by its meaning, on the official `@opensearch-project/opensearch` client. Supported targets: self-hosted OpenSearch 2.11+ / 3.x and Amazon OpenSearch Service managed domains (`es`); AWS SigV4 with no AWS SDK. Amazon OpenSearch Serverless (`aoss`) is unsupported in 0.1.4: its collections restrict custom document ids and the `if_seq_no` compare-and-set the pointer swap rests on, so `service: "aoss"` and an `*.aoss.amazonaws.com` host are refused with an error.

Requires `@agboss/core` `^0.1.3` and Node 22.16+. Embeddings are computed in your application through AGBoss's `@ModelProvider` (budgeted, rate-limited, traced, charged once); nothing is embedded inside the cluster.

## Use

```ts no-check: needs a model provider, a database and a cluster to run
import { Rag, RagScope } from "@agboss/core/rag";
import { OpenSearchConnection, OpenSearchHybridRagSource } from "@agboss/opensearch";

@Rag({
  name: "docs",
  scope: RagScope.Tenant,
  topK: 5,
  retrieval: { mode: "hybrid", dense: { embeddingModel: "embed", dimensions: 1536 } },
  deps: [OpenSearchConnection],
})
class Docs extends OpenSearchHybridRagSource {
  constructor(connection: OpenSearchConnection) {
    super(connection, { dimensions: 1536, directory: "./docs" });
  }
}
// providers: [...OpenSearchConnection.providers({ url: secret("OPENSEARCH_URL") })]
```

`agboss rag index --tenant acme` chunks the Markdown of `directory`, embeds only the chunks whose text changed (a second run with no edit makes no embedding call and writes nothing) and publishes the scope. The index is made once by an init Job:

```sh
OPENSEARCH_URL=https://search:9200 npx agboss-opensearch migrate --index agboss_rag_chunks --dimensions 1536
```

It creates the kNN index when it is absent and checks it when it exists (another dimension, similarity or engine exits 1 and changes nothing). The source checks the index at start (`SchemaSetup.Check`, the default) or makes it (`indexSetup: SchemaSetup.MigrateOnStart`).

## The connection

```ts
import { OpenSearchConnection, type OpenSearchConnectionOptions } from "@agboss/opensearch";

const options: OpenSearchConnectionOptions = {
  url: "https://search.example:9200",
  auth: { kind: "basic", username: "agboss", password: "from-a-secret" },
  requestTimeout: 10_000,
};
export const providers = OpenSearchConnection.providers(options);
```

Auth: `none`, `basic`, `api-key`, `bearer`, or `aws-sigv4` with a `region`, a `service` (`"es"`, the default and the only one) and `credentials` (static, a provider asked before each request so rotated IAM credentials are picked up, or the `AWS_*` environment variables). A secret is a string or anything with `reveal()` (the core's `secret("VAR")`). Every request is bounded by `requestTimeout` (100 ms to 60 s) and by the `AbortSignal` of the call; `onDestroy` closes the client within `closeTimeout`, `onAbandon` destroys the sockets at once.

## The metadata filter

A `filter` is an object of exact matches on the chunks' `metadata` (a string, a finite number or a boolean). A property whose value is `undefined` adds no clause; an explicit `null` matches the chunks whose key is unset (`null` or absent: OpenSearch does not index a `null`), as a `must_not` `exists` inside the kNN pre-filter.

## How a scope stays whole while it is rebuilt

Each chunk carries a `scope_generation`; a pointer document per scope names the active one. `index()` writes the new generation's chunks, makes them visible, then swaps the pointer with `if_seq_no` / `if_primary_term`: readers read the generation the pointer names, so they see all of the old scope or all of the new one. A build that loses the swap to another removes only its own chunks and throws `OpenSearchConcurrentIndexError`. The previous generation is kept for one more build, for a reader that read the pointer just before a swap. `deleteScope` (erasure) removes every generation of the scope at once, the active one, the retained previous one and any orphaned staging one, and the pointer document.

## Tests

Unit tests use an in-memory cluster and a local HTTP server. The integration tests (`tests/integration`) run against `AGBOSS_OPENSEARCH_TEST_URL` and are skipped when it is unset; CI runs them on an OpenSearch 2.19 service.

Apache-2.0.
