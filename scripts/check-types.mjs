#!/usr/bin/env node
/**
 * The `check:types` step: `agboss check` (the pinned `@agboss/cli`) on the application of the agent end-to-end test
 * (`tests/support/desk-application.ts`), which writes `.agboss/types.d.ts` — the flow types its workflow compiles
 * against. Never committed; run before lint and typecheck. The check assembles the application only: nothing connects.
 */
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const cli = createRequire(join(ROOT, "package.json")).resolve("@agboss/cli/bin/agboss.js");
execFileSync(
  process.execPath,
  [cli, "check", "--application", "tests/support/desk-application.ts"],
  {
    cwd: ROOT,
    stdio: ["ignore", "inherit", "inherit"],
  },
);
console.log("check:types: wrote .agboss/types.d.ts");
