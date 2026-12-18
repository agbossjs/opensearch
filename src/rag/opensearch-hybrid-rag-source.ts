import {
  RagSource,
  type RagArmRetrievals,
  type RagCapabilities,
  type RagDeleteOptions,
  type RagIndexOptions,
  type RagIndexReport,
  type RagRetrieval,
  type RagRetrieveOptions,
} from "@agboss/core/rag";
import { SchemaSetup } from "@agboss/core/stores";
import { usd } from "@agboss/core/units";
import type { OpenSearchRequester } from "../connection/requester.js";
import { OPENSEARCH_RAG_DATA_MAP } from "./rag-data-map.js";
import {
  documentsIn,
  folderOf,
  type RagDirectory,
  type RagDocument,
  type RagScopeKey,
} from "./rag-documents.js";
import { builtScope } from "./rag-index.js";
import { erasedScope, fingerprintOf } from "./rag-scope-ops.js";
import type { ScopeRows } from "./rag-query.js";
import { retrieved, retrievedArms, type Retrieval } from "./rag-retrieve.js";
import {
  checkedRagIndex,
  checkedShape,
  migratedRagIndex,
  type OpenSearchKnnEngine,
  type OpenSearchSimilarity,
  type RagIndexShape,
} from "./rag-schema.js";

/** How an `OpenSearchHybridRagSource` keeps and finds its passages. */
export interface OpenSearchHybridRagOptions {
  /** Vector length (1 to 16 000; Lucene HNSW up to 4 096, Faiss HNSW up to 16 000). */
  readonly dimensions: number;
  /** Default `"cosine"`. */
  readonly similarity?: OpenSearchSimilarity;
  /** Default `"lucene"`. */
  readonly engine?: OpenSearchKnnEngine;
  /** The corpus its documents are kept under, so several `@Rag` classes share one index (default: the class's name). */
  readonly corpus?: string;
  /** The index, a lowercase identifier (default `agboss_rag_chunks`). */
  readonly indexName?: string;
  /** The BM25 text analyzer (default `"standard"`). */
  readonly analyzer?: string;
  /** `SchemaSetup.Check` (default) or `SchemaSetup.MigrateOnStart`. */
  readonly indexSetup?: SchemaSetup;
  /** Where `index()` reads a scope's Markdown: one folder, or a scope's own by its whole key. */
  readonly directory?: RagDirectory;
  /** Upper bound of a chunk, in characters (default 800). */
  readonly maxChunkLength?: number;
}

const DEFAULT_CHUNK_LENGTH = 800;

/** The rows of a scope: the pair (tenant, scope id) as given, or the shared corpus; one part alone is no scope. */
function rowsOf(corpus: string, key: RagScopeKey): ScopeRows {
  const { tenantId, scopeId } = key;
  if (tenantId === undefined && scopeId === undefined) return { corpus, tenantId: "", scopeId: "" };
  if (tenantId === undefined || scopeId === undefined || tenantId === "" || scopeId === "")
    throw new TypeError(
      "OpenSearchHybridRagSource: a scope names its tenant and its id (non-empty), or neither (shared)",
    );
  return { corpus, tenantId, scopeId };
}

/** What a source needs of its connection: the request port, and (when it can) its own setup. */
export type OpenSearchRagConnection = OpenSearchRequester;

/**
 * A knowledge base on OpenSearch (agbossjs/opensearch#1, agbossjs/agboss#701, #1551): BM25 and HNSW kNN over one chunk
 * index, both arms in one `_msearch` round trip and fused by the core's `fuseRetrievals` (RRF or weighted) — on self-hosted OpenSearch
 * 2.11 to 3.x and Amazon OpenSearch Service managed domains (`es`; Serverless is unsupported in 0.1.4), with no
 * cluster-admin permission and no server-side search pipeline (the fusion is the `@Rag`'s own). Every query is keyed on the exact `keyword` fields
 * (corpus, tenant, scope id, generation) and pre-filters inside the kNN clause; a passage's id is `${source}#${chunkIndex}`.
 * `index()` embeds only the chunks whose text changed and publishes a scope by one compare-and-set of its pointer
 * document, so a reader sees the scope before or after a build, never half of it. `deleteScope` erases one scope or the
 * whole tenant, vectors included: every generation of it (the active one, the retained previous one, any orphaned
 * staging one) and its pointer document, in one call.
 *
 * The metadata `filter` is an object of exact matches: a property left `undefined` adds no clause, an explicit `null`
 * matches the chunks whose key is unset (`null` or absent: OpenSearch does not index a `null`).
 *
 * `@Rag({ name: "docs", scope: RagScope.Tenant, topK: 5, retrieval: { mode: "hybrid", dense: { embeddingModel, dimensions: 1536 } }, deps: [OpenSearchConnection] })`
 * on `class Docs extends OpenSearchHybridRagSource { constructor(c: OpenSearchConnection) { super(c, { dimensions: 1536, directory }) } }`.
 */
export class OpenSearchHybridRagSource<
  TFilter = Readonly<Record<string, string | number | boolean | null | undefined>>,
> extends RagSource<TFilter> {
  /** What its index keeps (agbossjs/agboss#1470): the default index's passages and vectors, deleted by an erasure. */
  static readonly dataMap = OPENSEARCH_RAG_DATA_MAP;

  /** What it serves: BM25 and full text, vectors up to 16 000 (cosine, dot, l2), a metadata filter. */
  static readonly capabilities: RagCapabilities = {
    lexical: ["bm25", "full-text"],
    dense: { maxDimensions: 16_000, similarities: ["cosine", "dot", "l2"] },
    metadataFilter: true,
  };

  protected readonly shape: RagIndexShape;
  protected readonly corpus: string;

  constructor(
    protected readonly connection: OpenSearchRagConnection,
    protected readonly options: OpenSearchHybridRagOptions,
  ) {
    super();
    this.shape = checkedShape(options);
    this.corpus = options.corpus ?? new.target.name;
  }

  /** The start: the index made under `SchemaSetup.MigrateOnStart`, else checked against the options. */
  async onInit(): Promise<void> {
    await (this.options.indexSetup === SchemaSetup.MigrateOnStart
      ? migratedRagIndex(this.connection, this.shape)
      : checkedRagIndex(this.connection, this.shape));
  }

  #retrievalOf(key: RagScopeKey): Retrieval {
    return {
      requester: this.connection,
      shape: this.shape,
      rows: rowsOf(this.corpus, key),
    };
  }

  protected override async retrieve(
    query: string,
    options: RagRetrieveOptions<TFilter>,
  ): Promise<RagRetrieval> {
    options.signal.throwIfAborted();
    const policy = options.retrieval ?? {
      mode: "lexical" as const,
      lexical: { language: this.shape.analyzer },
    };
    const results = await retrieved(this.#retrievalOf(options), query, { ...options, policy });
    // the query's embedding is the pipeline's to charge, once: never added here
    return { results, costUsd: usd(0) };
  }

  protected override async retrieveArms(
    query: string,
    options: RagRetrieveOptions<TFilter>,
  ): Promise<RagArmRetrievals> {
    options.signal.throwIfAborted();
    return retrievedArms(this.#retrievalOf(options), query, options);
  }

  protected override async index(options: RagIndexOptions): Promise<RagIndexReport> {
    options.signal.throwIfAborted();
    const rows = rowsOf(this.corpus, options);
    const documents = await this.documentsOf(options, options.signal);
    const report = await builtScope(this.connection, this.shape, rows, {
      documents,
      maxChunkLength: this.options.maxChunkLength ?? DEFAULT_CHUNK_LENGTH,
      embed: options.embedDocuments,
      signal: options.signal,
    });
    // the embeddings' spend is the pipeline's to charge, once: never added here
    return { ...report, costUsd: usd(0) };
  }

  /**
   * Deletes one scope's passages, or every scope of the tenant (no `scopeId`), vectors included; how many chunks went.
   * The pointer documents go first, so a reader finds an empty scope at once; never the shared corpus.
   */
  protected override async deleteScope(options: RagDeleteOptions): Promise<number> {
    const tenant = rowsOf(this.corpus, {
      tenantId: options.tenantId,
      scopeId: options.scopeId ?? "*",
    });
    return erasedScope(this.connection, this.shape, tenant, options.scopeId);
  }

  /**
   * The identity of what it serves (agbossjs/agboss#863): every scope's digest of its chunks, the index's shape and the
   * chunk length.
   */
  override async fingerprint(): Promise<string> {
    return fingerprintOf(
      this.connection,
      this.shape,
      this.corpus,
      this.options.maxChunkLength ?? DEFAULT_CHUNK_LENGTH,
    );
  }

  /** A scope's documents: its folder's Markdown (`options.directory`); a subclass reads them from elsewhere. */
  protected async documentsOf(
    key: RagScopeKey,
    signal: AbortSignal,
  ): Promise<readonly RagDocument[]> {
    const { directory } = this.options;
    if (directory === undefined)
      throw new TypeError(
        "OpenSearchHybridRagSource: index() reads a scope's documents from options.directory — give one, or override documentsOf",
      );
    return documentsIn(folderOf(directory, key), signal);
  }
}
