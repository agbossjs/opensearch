import { RagScope } from "@agboss/core/rag";
import { dataMapContract, ragSourceContract } from "@agboss/core/testing/contracts";
import { afterAll, beforeAll, describe } from "vitest";
import type { OpenSearchConnection } from "../../src/connection/opensearch-connection.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import { OpenSearchHybridRagSource } from "../../src/rag/opensearch-hybrid-rag-source.js";
import { DocumentFolders } from "../support/document-folders.js";
import { dropIndex, hasCluster, liveConnection, uniqueIndex } from "../support/live.js";

/**
 * AC2 of agbossjs/opensearch#1 on a real OpenSearch (`AGBOSS_OPENSEARCH_TEST_URL`; skipped when unset): the core's
 * `ragSourceContract` under Tenant, Owner, Custom and Shared on a Lucene index, and `dataMapContract` on its mapping.
 */
describe.skipIf(!hasCluster)("OpenSearch hybrid RAG contract (real cluster)", () => {
  const index = uniqueIndex("contract");
  const folders = new DocumentFolders();
  let connection: OpenSearchConnection;

  beforeAll(async () => {
    connection = liveConnection();
    await migrateOnRequester(connection, { indexName: index, dimensions: 5 });
  });
  afterAll(async () => {
    await dropIndex(connection, index);
    await connection.onDestroy();
    folders.dispose();
  });

  for (const scope of [RagScope.Tenant, RagScope.Owner, RagScope.Custom, RagScope.Shared])
    ragSourceContract({
      name: `OpenSearch hybrid (real cluster), ${scope}`,
      scope,
      source: () =>
        new OpenSearchHybridRagSource(connection, {
          dimensions: 5,
          indexName: index,
          corpus: `contract-${scope}`,
          directory: folders.directory,
        }),
      documents: (_source, scopeId, documents, tenantId) => {
        folders.write(scope === RagScope.Shared ? {} : { tenantId, scopeId }, documents);
        return Promise.resolve();
      },
      reset: async () => {
        folders.clear();
        await connection.request({
          method: "POST",
          path: `/${index}/_delete_by_query`,
          query: { refresh: true, conflicts: "proceed" },
          body: { query: { match_all: {} } },
        });
      },
    });
});
