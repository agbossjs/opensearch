# Knowledge bases on OpenSearch

`@agboss/opensearch` is the `RagSource` for teams that run retrieval on OpenSearch (self-hosted 2.11 to 3.x, Amazon OpenSearch Service, Amazon OpenSearch Serverless). It implements the provider-neutral hybrid contract of the core (`RagCapabilities`, `RagRetrievalPolicy`) as `@agboss/postgres/rag` does, with the same ranking.

## Declare it

```ts no-check: needs the application's providers and a running cluster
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
```

Capabilities: lexical `bm25` and `full-text`, dense up to 16 000 dimensions (cosine, dot, l2; Lucene HNSW up to 4 096, Faiss up to 16 000), a metadata filter. Fusion is the core's (`rrf`, `weighted` with `min-max` or `rank`): both arms are read in one `_msearch` and fused in the application, so it works on Serverless and needs no `_search/pipeline` permission.

## Connect

`OpenSearchConnection.provide({ url, auth, caCert, requestTimeout })`. For Amazon OpenSearch: `auth: { kind: "aws-sigv4", region, service: "es" | "aoss" }`. Credentials default to `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`; give a provider function to read IAM credentials that rotate (it is asked again, forced, after a 401 or 403). No AWS SDK is installed.

## Create the index

`npx agboss-opensearch migrate --index agboss_rag_chunks --dimensions 1536 [--engine lucene|faiss] [--similarity cosine|dot|l2]`, with `OPENSEARCH_URL` and `OPENSEARCH_USERNAME` / `OPENSEARCH_PASSWORD` or `OPENSEARCH_API_KEY`, or `--aws-sigv4 --region <r> --service es|aoss`. Run it as a Kubernetes init Job. It is idempotent and never changes or drops an index of another shape.

## Index and erase

`agboss rag index` embeds only changed chunks, so an unchanged re-index costs `$0`. A rebuild is published atomically (see the package README). `deleteScope` erases one scope or a tenant's every scope, the vectors included, and never the shared corpus; the data map `OPENSEARCH_RAG_DATA_MAP` declares the index's fields for the core's erasure.
