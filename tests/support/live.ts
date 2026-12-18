import { OpenSearchConnection } from "../../src/connection/opensearch-connection.js";
import { resolvedSettings } from "../../src/connection/settings.js";

/**
 * The integration tests run against a real OpenSearch named by `AGBOSS_OPENSEARCH_TEST_URL` and are skipped when it is
 * unset (the coordinator runs them with a container). Start one with:
 *   docker run -d --name agboss-os-test -p 9200:9200 -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true \
 *     -e OPENSEARCH_JAVA_OPTS=-Xmx512m opensearchproject/opensearch:2.19.0
 *   export AGBOSS_OPENSEARCH_TEST_URL=http://127.0.0.1:9200
 */
export const LIVE_URL = process.env.AGBOSS_OPENSEARCH_TEST_URL;
export const hasCluster = LIVE_URL !== undefined && LIVE_URL !== "";

export function liveConnection(): OpenSearchConnection {
  return new OpenSearchConnection(
    resolvedSettings({ url: LIVE_URL ?? "", requestTimeout: 30_000 }),
  );
}

let counter = 0;
/** An index name of its own, so files never share one. */
export const uniqueIndex = (label: string): string =>
  `agboss_test_${label}_${Date.now().toString(36)}_${String((counter += 1))}`.slice(0, 80);

export async function dropIndex(connection: OpenSearchConnection, index: string): Promise<void> {
  await connection.request({ method: "DELETE", path: `/${index}`, accept: [404] });
}
