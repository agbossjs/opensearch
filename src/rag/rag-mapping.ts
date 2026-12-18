/**
 * The index's mapping (agbossjs/agboss#701): one `knn_vector` HNSW index of chunk documents and pointer documents (the
 * active generation of each scope). `dynamic: "strict"` at the root; a metadata string is one exact keyword.
 */

export type OpenSearchKnnEngine = "lucene" | "faiss";
export type OpenSearchSimilarity = "cosine" | "dot" | "l2";

export const DEFAULT_INDEX = "agboss_rag_chunks";
export const DEFAULT_ANALYZER = "standard";
export const MAX_DIMENSIONS = 16_000;
export const MAX_LUCENE_DIMENSIONS = 4_096;

/** What the index is made for. */
export interface RagIndexShape {
  readonly indexName: string;
  readonly dimensions: number;
  readonly similarity: OpenSearchSimilarity;
  readonly engine: OpenSearchKnnEngine;
  readonly analyzer: string;
}

export const SPACE_TYPES: Readonly<Record<OpenSearchSimilarity, string>> = {
  cosine: "cosinesimil",
  dot: "innerproduct",
  l2: "l2",
};

export const spaceTypeOf = (similarity: OpenSearchSimilarity): string => SPACE_TYPES[similarity];

/** The body that creates the index. */
export function indexBodyOf(shape: RagIndexShape): Record<string, unknown> {
  return {
    settings: { index: { knn: true } },
    mappings: {
      dynamic: "strict",
      // a metadata string is one exact keyword: a filter matches it byte for byte, never tokenized
      dynamic_templates: [
        {
          metadata_strings: {
            path_match: "metadata.*",
            match_mapping_type: "string",
            mapping: { type: "keyword" },
          },
        },
      ],
      properties: {
        record_kind: { type: "keyword" },
        corpus_name: { type: "keyword" },
        tenant_id: { type: "keyword" },
        scope_id: { type: "keyword" },
        scope_generation: { type: "long" },
        active_generation: { type: "long" },
        scope_digest: { type: "keyword" },
        source_id: { type: "keyword" },
        chunk_index: { type: "integer" },
        content_sha256: { type: "keyword" },
        text: { type: "text", analyzer: shape.analyzer },
        title: { type: "text", fields: { raw: { type: "keyword" } } },
        url: { type: "keyword" },
        metadata: { type: "object", dynamic: true },
        embedding: {
          type: "knn_vector",
          dimension: shape.dimensions,
          method: {
            name: "hnsw",
            engine: shape.engine,
            space_type: spaceTypeOf(shape.similarity),
            parameters: { ef_construction: 128, m: 16 },
          },
        },
      },
    },
  };
}
