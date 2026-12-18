import { BudgetScope, CostLedgerRepository, Embeddings, LimitError, provide } from "@agboss/core";
import { PlainTextDto } from "@agboss/core/dto";
import { replyWith, testWith } from "@agboss/core/testing";
import { usd } from "@agboss/core/units";
import { afterAll, beforeAll, describe, expect } from "vitest";
import { type OpenSearchConnection } from "../../src/connection/opensearch-connection.js";
import { migrateOnRequester } from "../../src/rag/migrate-rag.js";
import {
  ANSWER,
  CHAT_COST,
  DeskAgent,
  DeskAnsweredWorkflowFinish,
  DeskApplication,
  DeskWorkflowStart,
  DocsRag,
  embeddings,
  INDEX,
  QUESTION,
} from "../support/desk-application.js";
import { dropIndex, hasCluster, liveConnection } from "../support/live.js";

/**
 * AC1 and AC3 of agbossjs/agboss#701 end to end, on a real OpenSearch (`AGBOSS_OPENSEARCH_TEST_URL`; skipped when unset):
 * an `@Agent` with an `@Rag` on `OpenSearchHybridRagSource` (hybrid BM25 + kNN), the `@Budget`s of the application and
 * its `CostLedger`, with no real key: the chat answers are the core's scripted `replyWith(…, { cost })` on
 * a priced `@ModelProvider` (deterministic) and the embeddings a recording `Embeddings` (deterministic vectors).
 * The core's test application has no gateway for a real embeddings `@ModelProvider` (only a VCR cassette adds one), so
 * the embedding calls are `$0`; the priced spend is the chat call's.
 *
 * AC1: the agent's retrieval finds one passage by its exact words and one with no word in common by its meaning, both
 * as citations the model reads. AC3: the cost is recorded in the run and in the ledger, and a tenant's exhausted budget
 * stops the next run with `LimitError.Budget`.
 */

const test = testWith(DeskApplication, {
  services: [provide(Embeddings, embeddings)],
  allowNetwork: ["127.0.0.1"],
});

describe.skipIf(!hasCluster)(
  "an @Agent over OpenSearch hybrid RAG, budgeted (real cluster)",
  () => {
    let admin: OpenSearchConnection;

    beforeAll(async () => {
      admin = liveConnection();
      await migrateOnRequester(admin, { indexName: INDEX, dimensions: 3 });
    });
    afterAll(async () => {
      await dropIndex(admin, INDEX);
      await admin.onDestroy();
    });

    test("AC1: the agent's hybrid retrieval cites the passage found by its words and the one found by its meaning", async ({
      app,
      mockModel,
    }) => {
      embeddings.calls.length = 0;
      await app.ready();
      await app.get(DocsRag).buildScope("acme");
      mockModel(DeskAgent).thenReturn(
        replyWith(PlainTextDto, { text: ANSWER }, { cost: CHAT_COST }),
      );

      const result = await app.execute(
        DeskWorkflowStart,
        { text: QUESTION },
        { tenant: { tenantId: "acme" } },
      );

      expect(result).toFinishWith(DeskAnsweredWorkflowFinish, { text: ANSWER });
      expect(result.retrievals).toHaveLength(1);
      const [retrieval] = result.retrievals;
      expect(retrieval).toMatchObject({
        rag: "docs-rag",
        query: expect.stringContaining(QUESTION) as string,
        retrievalMode: "hybrid",
        fusion: "rrf",
      });
      // code.md shares words with the question, wheels.md only its meaning; the garden notes are neither
      expect(retrieval?.results.map((r) => r.id).sort()).toEqual(["code.md#0", "wheels.md#0"]);
      expect(retrieval?.results.map((r) => r.source).sort()).toEqual(["code.md", "wheels.md"]);
      // the model read the passages it cites
      expect(mockModel(DeskAgent).lastRequest.input).toContain(
        "rubber rings that go around wheels",
      );
      // the question was embedded once, as a query
      expect(embeddings.calls).toMatchObject([{ model: "stub-embed" }]);
    });

    test("AC3: the chat call's cost is recorded in the run's spend and in the ledger's counters", async ({
      app,
      mockModel,
    }) => {
      embeddings.calls.length = 0;
      await app.ready();
      await app.get(DocsRag).buildScope("acme");
      mockModel(DeskAgent).thenReturn(
        replyWith(PlainTextDto, { text: ANSWER }, { cost: CHAT_COST }),
      );

      const result = await app.execute(
        DeskWorkflowStart,
        { text: QUESTION },
        { tenant: { tenantId: "acme" } },
      );

      expect(result.spend.totalUsd).toBeCloseTo(CHAT_COST, 9);
      const ledger = app.get(CostLedgerRepository);
      const day = await ledger.findUsageByCounter({
        budget: "e2e-tenant-daily-budget",
        scope: BudgetScope.Tenant,
        key: "acme",
        period: "2026-01-05",
      });
      expect(day.spent).toBeCloseTo(CHAT_COST, 9);
      const application = await ledger.findUsageByCounter({
        budget: "e2e-application-daily-budget",
        scope: BudgetScope.Application,
        key: "desk-application",
        period: "2026-01-05",
      });
      expect(application.spent).toBeCloseTo(CHAT_COST, 9);
    });

    test("AC3: once the tenant's budget is spent, the next execution is rejected with LimitError.Budget before it embeds, retrieves or calls a model", async ({
      app,
      mockModel,
    }) => {
      embeddings.calls.length = 0;
      await app.ready();
      await app.get(DocsRag).buildScope("acme");
      mockModel(DeskAgent).thenReturn(
        replyWith(PlainTextDto, { text: ANSWER }, { cost: CHAT_COST }),
      );
      await app.execute(DeskWorkflowStart, { text: QUESTION }, { tenant: { tenantId: "acme" } });
      const asked = embeddings.calls.length;

      await expect(
        app.execute(DeskWorkflowStart, { text: QUESTION }, { tenant: { tenantId: "acme" } }),
      ).rejects.toBeInstanceOf(LimitError.Budget);

      expect(embeddings.calls).toHaveLength(asked);
      // another tenant has a budget of its own: it still runs
      await app.get(DocsRag).buildScope("globex");
      mockModel(DeskAgent).thenReturn(
        replyWith(PlainTextDto, { text: ANSWER }, { cost: usd(0.01) }),
      );
      const other = await app.execute(
        DeskWorkflowStart,
        { text: QUESTION },
        { tenant: { tenantId: "globex" } },
      );
      expect(other.retrievals[0]?.results).toHaveLength(2);
    });
  },
);
