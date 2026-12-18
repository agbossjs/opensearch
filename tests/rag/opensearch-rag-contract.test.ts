import { RagScope } from "@agboss/core/rag";
import { dataMapContract, ragSourceContract } from "@agboss/core/testing/contracts";
import { afterAll, beforeAll } from "vitest";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import { DocumentFolders } from "../support/document-folders.js";
import { FakeCluster } from "../support/fake-cluster.js";

/**
 * AC2 of agbossjs/opensearch#1: `OpenSearchHybridRagSource` passes the core's `ragSourceContract` under every scope —
 * Tenant, Owner, Custom, Shared — and `dataMapContract` on its index. Here on the in-memory cluster (the logic of the
 * source: keys, generations, arms, fusion, erasure); `tests/integration/` runs the same contract on a real OpenSearch.
 */
const cluster = new FakeCluster();
const folders = new DocumentFolders();

beforeAll(async () => {
  await migrateOnRequester(cluster, { dimensions: 5 });
});
afterAll(() => {
  folders.dispose();
});

for (const scope of [RagScope.Tenant, RagScope.Owner, RagScope.Custom, RagScope.Shared])
  ragSourceContract({
    name: `OpenSearch hybrid (fake cluster), ${scope}`,
    scope,
    source: () =>
      new OpenSearchHybridRagSource(cluster, {
        dimensions: 5,
        corpus: `contract-${scope}`,
        directory: folders.directory,
      }),
    documents: (_source, scopeId, documents, tenantId) => {
      folders.write(scope === RagScope.Shared ? {} : { tenantId, scopeId }, documents);
      return Promise.resolve();
    },
    reset: () => {
      folders.clear();
      cluster.indices.get("agboss_rag_chunks")?.docs.clear();
      return Promise.resolve();
    },
  });

dataMapContract({
  name: "OpenSearch hybrid RAG (fake cluster)",
  stores: [OpenSearchHybridRagSource],
  schema: () => {
    const mapping = cluster.indices.get("agboss_rag_chunks")?.body as {
      mappings: { properties: Record<string, unknown> };
    };
    return Promise.resolve(
      new Map([["agboss_rag_chunks", Object.keys(mapping.mappings.properties)]]),
    );
  },
});
