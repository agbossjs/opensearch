import type { ResolvedRagDense, ResolvedRagRetrievalPolicy } from "@agboss/core/rag";
import type { RagIndexShape } from "./rag-schema.js";

/** A retrieval's policy checked against the index (agbossjs/agboss#701): its analyzer, its vector length, its similarity. */

const EXPECTED_LANGUAGES = new Set(["simple"]);

/** The lexical language a policy asks: the index's analyzer only (`"simple"` is the core's default and means it). */
export function assertLanguage(policy: ResolvedRagRetrievalPolicy, shape: RagIndexShape): void {
  if (policy.mode === "dense") return;
  const { language } = policy.lexical;
  if (language === shape.analyzer || EXPECTED_LANGUAGES.has(language)) return;
  throw new TypeError(
    `OpenSearchHybridRagSource: the @Rag asks the lexical language "${language}", the index is searched with the analyzer "${shape.analyzer}"`,
  );
}

/** The query's vector checked against the index: present, of its length, compared as the index does. */
export function vectorOf(
  dense: ResolvedRagDense,
  shape: RagIndexShape,
  vector: Float32Array | undefined,
): Float32Array {
  if (dense.similarity !== shape.similarity)
    throw new TypeError(
      `OpenSearchHybridRagSource: the index compares vectors by ${shape.similarity}, the @Rag asks ${dense.similarity}`,
    );
  if (
    vector?.length !== shape.dimensions ||
    (dense.dimensions ?? shape.dimensions) !== shape.dimensions
  )
    throw new TypeError(
      `OpenSearchHybridRagSource: the query's vector has ${String(vector?.length ?? 0)} dimensions, the index holds ${String(shape.dimensions)}`,
    );
  return vector;
}
