import { OpenSearchInvalidDimensionsError } from "../errors.js";
import {
  DEFAULT_ANALYZER,
  DEFAULT_INDEX,
  MAX_DIMENSIONS,
  MAX_LUCENE_DIMENSIONS,
  SPACE_TYPES,
  type OpenSearchKnnEngine,
  type OpenSearchSimilarity,
  type RagIndexShape,
} from "./rag-mapping.js";

const INDEX_NAME = /^[a-z0-9][a-z0-9_-]{0,254}$/u;
const ANALYZER = /^[a-z][a-z0-9_]{0,63}$/u;

/** The options a shape is made of. */
export interface ShapeOptions {
  readonly indexName?: string | undefined;
  readonly dimensions: number;
  readonly similarity?: OpenSearchSimilarity | undefined;
  readonly engine?: OpenSearchKnnEngine | undefined;
  readonly analyzer?: string | undefined;
}

/** The names and enumerations of a shape: a mistake is a `TypeError` naming the option. */
function checkedNames(shape: RagIndexShape): void {
  if (!INDEX_NAME.test(shape.indexName))
    throw new TypeError(
      `OpenSearchHybridRagSource: the index name is a lowercase identifier (a-z, 0-9, _ and -, at most 255), not "${shape.indexName}"`,
    );
  if (!ANALYZER.test(shape.analyzer))
    throw new TypeError("OpenSearchHybridRagSource: the analyzer is a lowercase identifier");
  if (!(shape.similarity in SPACE_TYPES))
    throw new TypeError("OpenSearchHybridRagSource: similarity is cosine, dot or l2");
  if ((shape.engine as string) !== "lucene" && (shape.engine as string) !== "faiss")
    throw new TypeError('OpenSearchHybridRagSource: engine is "lucene" or "faiss"');
}

/** The vector length against the engine's bound. */
function checkedDimensions({ dimensions, engine }: RagIndexShape): void {
  if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > MAX_DIMENSIONS)
    throw new OpenSearchInvalidDimensionsError(
      dimensions,
      "dimensions",
      `not a whole number from 1 to ${String(MAX_DIMENSIONS)}`,
    );
  if (engine === "lucene" && dimensions > MAX_LUCENE_DIMENSIONS)
    throw new OpenSearchInvalidDimensionsError(
      dimensions,
      "dimensions",
      `the Lucene engine's HNSW serves up to ${String(MAX_LUCENE_DIMENSIONS)} — set engine: "faiss" (up to ${String(MAX_DIMENSIONS)}) or dimensions <= ${String(MAX_LUCENE_DIMENSIONS)}`,
    );
}

/** The shape of the options, or the error that names what is wrong. */
export function checkedShape(input: ShapeOptions): RagIndexShape {
  const shape: RagIndexShape = {
    indexName: input.indexName ?? DEFAULT_INDEX,
    dimensions: input.dimensions,
    similarity: input.similarity ?? "cosine",
    engine: input.engine ?? "lucene",
    analyzer: input.analyzer ?? DEFAULT_ANALYZER,
  };
  checkedNames(shape);
  checkedDimensions(shape);
  return shape;
}
