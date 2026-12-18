import type { RagSearchResultDto } from "@agboss/core/rag";
import { z } from "zod";

/** The hits of a search as results (agbossjs/agboss#701): each parsed, never trusted. */

const Hit = z.object({
  _score: z.number().nullable().optional(),
  _source: z.object({
    source_id: z.string(),
    chunk_index: z.number(),
    text: z.string(),
    title: z.string().nullish(),
    url: z.string().nullish(),
    metadata: z
      .record(z.string(), z.union([z.string(), z.number(), z.boolean(), z.null()]))
      .nullish(),
  }),
});
const Hits = z.object({ hits: z.object({ hits: z.array(z.unknown()) }) });

/** A hit as a result: its id `${source}#${chunkIndex}`, the source it cites, its text and score. */
export function resultOf(raw: unknown): RagSearchResultDto {
  const hit = Hit.parse(raw);
  const s = hit._source;
  return {
    id: `${s.source_id}#${String(s.chunk_index)}`,
    source: s.source_id,
    text: s.text,
    score: hit._score ?? 0,
    ...(s.title == null ? {} : { title: s.title }),
    ...(s.url == null ? {} : { url: s.url }),
    ...(s.metadata == null || Object.keys(s.metadata).length === 0 ? {} : { metadata: s.metadata }),
  };
}

export const resultsOf = (body: unknown): readonly RagSearchResultDto[] =>
  Hits.parse(body).hits.hits.map(resultOf);
