import { createHash } from "node:crypto";
import { readdir, readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { RagScope } from "@agboss/core/rag";

/**
 * Where `OpenSearchHybridRagSource` reads a scope's documents from, and how it cuts them (agbossjs/opensearch#1): a folder
 * of Markdown — every scope's own copy of one folder, or a scope's own folder looked up by its whole key — split at
 * headings and merged into chunks of at most `maxChunkLength` characters, as the core's `SqliteFtsRagSource` does (its
 * rule restated: the core exports the source, not its chunker), so `${source}#${chunkIndex}` ids name the same chunks.
 */

/** A scope's key as the core gives it: its tenant and its id (both absent: the shared corpus), and its declared scope. */
export interface RagScopeKey {
  readonly tenantId?: string | undefined;
  readonly scopeId?: string | undefined;
  readonly scope?: RagScope | undefined;
}

/** What a `directory` callback is asked: the scope's whole key (an owner's id is unique within a tenant only). */
export interface RagDirectoryKey {
  readonly tenantId: string | undefined;
  readonly scopeId: string | undefined;
  readonly scope: RagScope;
}

/** One folder, or a function of the scope's whole key (`undefined`: the scope has no documents). */
export type RagDirectory = string | ((key: RagDirectoryKey) => string | undefined);

/** One document of a scope: what a chunk cites (`source`), its text, and what a result carries besides. */
export interface RagDocument {
  readonly source: string;
  readonly text: string;
  readonly title?: string | undefined;
  readonly url?: string | undefined;
  readonly metadata?: Readonly<Record<string, string | number | boolean | null>> | undefined;
}

const DOCUMENT_EXTENSIONS = new Set([".md", ".markdown", ".txt"]);

/**
 * The folder of a scope: under any scope but `Shared` a callback is asked once more for the same scope id in ANOTHER
 * tenant and must answer another folder — one keyed on the scope id alone would index two tenants' owners alike.
 */
export function folderOf(directory: RagDirectory, key: RagScopeKey): string | undefined {
  if (typeof directory === "string") return directory;
  const scope = key.scope ?? (key.tenantId === undefined ? RagScope.Shared : RagScope.Custom);
  const folder = directory({ tenantId: key.tenantId, scopeId: key.scopeId, scope });
  if (scope === RagScope.Shared || folder === undefined) return folder;
  const probe = `${String(key.tenantId)}\u0000another-tenant`;
  if (directory({ tenantId: probe, scopeId: key.scopeId, scope }) === folder)
    throw new TypeError(
      `[rag.directory-not-tenant-keyed] OpenSearchHybridRagSource: the directory callback answers one folder for a ${scope} scope id in two tenants — key it on the whole { tenantId, scopeId }, or give a plain folder`,
    );
  return folder;
}

/** The Markdown and text documents of a folder (recursively, sorted by path); no folder → none. */
export async function documentsIn(
  folder: string | undefined,
  signal: AbortSignal,
): Promise<readonly RagDocument[]> {
  if (folder === undefined) return [];
  const files = (await readdir(folder, { recursive: true }))
    .filter((file) => DOCUMENT_EXTENSIONS.has(extname(file).toLowerCase()))
    .sort();
  const documents: RagDocument[] = [];
  for (const source of files) {
    signal.throwIfAborted();
    documents.push({
      source,
      text: await readFile(join(folder, source), { encoding: "utf8", signal }),
    });
  }
  return documents;
}

/** Splits Markdown at headings, then merges paragraphs into chunks of at most `max` characters. */
export function chunkMarkdown(text: string, max: number): readonly string[] {
  const paragraphs = text.split(/\n(?=#{1,6} )|\n\s*\n/u).map((p) => p.trim());
  const chunks: string[] = [];
  let current = "";
  // a paragraph longer than a chunk is cut every `max` code units (the core's `[\s\S]{1,max}` without `u`); an empty
  // one (blank, once trimmed) has no piece
  const pieces = (p: string): readonly string[] =>
    Array.from({ length: Math.ceil(p.length / max) }, (_piece, at) =>
      p.slice(at * max, (at + 1) * max),
    );
  for (const paragraph of paragraphs.flatMap(pieces)) {
    const startsSection = /^#{1,6} /u.test(paragraph);
    if (current !== "" && (startsSection || current.length + paragraph.length + 2 > max)) {
      chunks.push(current);
      current = "";
    }
    current = current === "" ? paragraph : `${current}\n\n${paragraph}`;
  }
  if (current !== "") chunks.push(current);
  return chunks;
}

/** The SHA-256 of a chunk's text, as `content_sha256` keeps it: an unchanged chunk is never embedded again. */
export const sha256Of = (text: string): string => createHash("sha256").update(text).digest("hex");
