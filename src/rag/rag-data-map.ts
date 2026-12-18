import {
  DataKey,
  DataKind,
  ErasureAction,
  type DataMap,
  type DataMapCollection,
} from "@agboss/core";
import { DEFAULT_INDEX } from "./rag-schema.js";

/**
 * What `OpenSearchHybridRagSource` keeps (agbossjs/agboss#1470, ADR-0037), on its default index: the passages, their
 * vectors and each scope's pointer document, deleted by an erasure (`deleteScope`, agbossjs/agboss#1471). `tenant_id` is
 * a document's tenant (`''` for the shared corpus, which no erasure selects); `scope_id` the scope's id within it — the
 * owner's for `RagScope.Owner`, the tenant's own for `RagScope.Tenant`. Both are exact `keyword` fields.
 */
const { Payload, None } = DataKind;

const columnsOf = (
  byKind: Readonly<Partial<Record<DataKind, string>>>,
): Readonly<Record<string, DataKind>> => {
  const columns: Record<string, DataKind> = {};
  for (const kind of Object.values(DataKind))
    for (const name of (byKind[kind] ?? "").split(",").map((text) => text.trim()))
      if (name !== "") columns[name] = kind;
  return columns;
};

const chunks: DataMapCollection = {
  erasure: ErasureAction.Delete,
  keys: { [DataKey.Tenant]: "tenant_id", [DataKey.Owner]: "scope_id" },
  columns: columnsOf({
    [None]:
      "record_kind, corpus_name, tenant_id, scope_id, scope_generation, active_generation, scope_digest, source_id, chunk_index, content_sha256",
    // the vector is the text's own: personal data as much as it is
    [Payload]: "text, title, url, metadata, embedding",
  }),
  keyDescription:
    "tenant_id is the document's tenant ('' for the shared corpus); scope_id is the scope's id within it: the owner's for RagScope.Owner, the tenant's own id for RagScope.Tenant",
};

export const OPENSEARCH_RAG_DATA_MAP: DataMap = {
  collections: { [DEFAULT_INDEX]: chunks },
};
