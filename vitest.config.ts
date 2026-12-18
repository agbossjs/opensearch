import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/**/*.test.ts"],
    // the core's matchers (`toFinishWith`) for the agent end-to-end test
    setupFiles: ["@agboss/core/testing/setup"],
    exclude: ["node_modules/**"],
    // a test that asserts nothing proves nothing (the core's #180)
    expect: { requireAssertions: true },
    testTimeout: 20_000,
    hookTimeout: 60_000,
  },
});
