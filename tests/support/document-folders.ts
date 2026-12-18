import { mkdirSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { RagDirectoryKey } from "../../src/rag/rag-documents.js";

/** Folders of Markdown a test writes per scope key; `directory` is what a source's `directory` option is. */
export class DocumentFolders {
  readonly #root = mkdtempSync(join(tmpdir(), "agboss-os-rag-"));
  readonly #folders = new Map<string, string>();
  #made = 0;

  readonly directory = (key: RagDirectoryKey): string | undefined =>
    this.#folders.get(JSON.stringify([key.tenantId ?? null, key.scopeId ?? null]));

  write(
    key: { readonly tenantId?: string | undefined; readonly scopeId?: string | undefined },
    documents: readonly { readonly source: string; readonly text: string }[],
  ): void {
    const name = JSON.stringify([key.tenantId ?? null, key.scopeId ?? null]);
    this.#made += 1;
    const folder = join(this.#root, String(this.#made));
    rmSync(this.#folders.get(name) ?? join(this.#root, "none"), { recursive: true, force: true });
    mkdirSync(folder, { recursive: true });
    for (const document of documents) {
      mkdirSync(dirname(join(folder, document.source)), { recursive: true });
      writeFileSync(join(folder, document.source), document.text);
    }
    this.#folders.set(name, folder);
  }

  clear(): void {
    this.#folders.clear();
  }

  dispose(): void {
    rmSync(this.#root, { recursive: true, force: true });
  }
}
