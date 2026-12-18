import { defineConfig } from "vitest/config";
import { chosenShard } from "./scripts/mutation-shards.mjs";

/**
 * The tests Stryker runs on one shard (`MUTATION_SHARD`, `scripts/mutation-shards.mjs`): that shard's
 * own, against `AGBOSS_OPENSEARCH_TEST_URL`.
 */
const shard = chosenShard();

export default defineConfig({
  test: {
    include: [...shard.tests],
    exclude: ["node_modules/**"],
    expect: { requireAssertions: true },
    testTimeout: 20_000,
    hookTimeout: 60_000,
  },
});
