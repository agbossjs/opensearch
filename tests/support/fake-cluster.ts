import { RealClock } from "./real-clock.js";
import type {
  OpenSearchRequest,
  OpenSearchRequester,
  OpenSearchResponse,
} from "../../src/connection/requester.js";

/**
 * An in-memory OpenSearch for the unit tests: the subset of the REST API `OpenSearchHybridRagSource` speaks — the index,
 * documents with `_seq_no` / `_primary_term` compare-and-set, `_bulk`, `_search` / `_msearch` (bool, term, range, exists,
 * match, knn with its inner filter, sort, search_after), `_count`, `_refresh`, `_delete_by_query`. Every write is
 * visible at once. Ranking: a `match` scores the query's words found (term frequency), a `knn` by (1 + cosine) / 2, as
 * OpenSearch's cosinesimil space does.
 */

type Doc = Record<string, unknown>;
interface Stored {
  readonly source: Doc;
  readonly seq: number;
}
interface FakeIndex {
  readonly body: unknown;
  readonly docs: Map<string, Stored>;
}

const tokens = (text: string): string[] =>
  text
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((t) => t !== "");

const valueAt = (doc: Doc, path: string): unknown =>
  path.split(".").reduce<unknown>((at, key) => (at as Doc | undefined)?.[key], doc);

type Query = Record<string, unknown>;

type Clause = (doc: Doc, spec: never) => boolean;

const boolPasses = (doc: Doc, spec: Record<string, Query[]>): boolean =>
  (spec.filter ?? []).every((q) => passes(doc, q)) &&
  (spec.must ?? []).every((q) => passes(doc, q)) &&
  (spec.must_not ?? []).every((q) => !passes(doc, q));

const termPasses = (doc: Doc, spec: Doc): boolean => {
  const [field, expected] = Object.entries(spec)[0] ?? [];
  return valueAt(doc, field ?? "") === expected;
};

const BOUNDS: readonly (readonly [string, (value: number, bound: number) => boolean])[] = [
  ["gte", (v, b) => v >= b],
  ["gt", (v, b) => v > b],
  ["lte", (v, b) => v <= b],
  ["lt", (v, b) => v < b],
];

const rangePasses = (doc: Doc, spec: Record<string, Record<string, number>>): boolean => {
  const [field, bounds] = Object.entries(spec)[0] ?? [];
  const value = valueAt(doc, field ?? "");
  return (
    typeof value === "number" &&
    BOUNDS.every(([key, test]) => {
      const bound = bounds?.[key];
      return bound === undefined || test(value, bound);
    })
  );
};

const existsPasses = (doc: Doc, spec: { field: string }): boolean => {
  const value = valueAt(doc, spec.field);
  return value !== undefined && value !== null;
};

const CLAUSES: Readonly<Record<string, Clause>> = {
  bool: boolPasses,
  term: termPasses,
  range: rangePasses,
  exists: existsPasses,
  match: (doc: Doc, spec: unknown) => lexicalScore(doc, { match: spec }) > 0,
};

/** Whether `doc` passes a filter-context query. */
function passes(doc: Doc, query: Query): boolean {
  const kind = Object.keys(query)[0] ?? "";
  const clause = CLAUSES[kind];
  if (clause === undefined)
    throw new Error(
      `the fake cluster does not know the query ${JSON.stringify(Object.keys(query))}`,
    );
  return (clause as (d: Doc, s: unknown) => boolean)(doc, query[kind]);
}

function lexicalScore(doc: Doc, query: Query): number {
  const clause = (query.match as Record<string, { query: string }>).text;
  const words = new Set(tokens(clause?.query ?? ""));
  const text = doc.text;
  const have = tokens(typeof text === "string" ? text : "");
  return have.filter((t) => words.has(t)).length;
}

/** The score of the query's scoring clause (a `bool.must` match, else 0). */
function scoreOf(doc: Doc, query: Query): number {
  const must = ((query.bool as Record<string, Query[]> | undefined)?.must ?? [])[0];
  return must === undefined ? 0 : lexicalScore(doc, must);
}

const cosine = (a: readonly number[], b: readonly number[]): number => {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += (a[i] ?? 0) * (b[i] ?? 0);
    na += (a[i] ?? 0) ** 2;
    nb += (b[i] ?? 0) ** 2;
  }
  return na === 0 || nb === 0 ? 0 : dot / Math.sqrt(na * nb);
};

interface Hit {
  readonly _id: string;
  readonly _score: number;
  readonly _source: Doc;
  sort?: unknown[];
}

function compareValues(a: unknown, b: unknown): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  const x = String(a);
  const y = String(b);
  return x < y ? -1 : x > y ? 1 : 0;
}

export interface FakeRequestLog {
  readonly method: string;
  readonly path: string;
  readonly query: Readonly<Record<string, string | number | boolean>> | undefined;
  readonly body: unknown;
  readonly lines: readonly unknown[] | undefined;
}

export class FakeCluster implements OpenSearchRequester {
  isServerless = false;
  readonly clock = new RealClock();
  readonly indices = new Map<string, FakeIndex>();
  readonly log: FakeRequestLog[] = [];
  /** Called before every request is answered; a test awaits in it to hold a request. */
  before: (request: OpenSearchRequest) => Promise<void> | void = () => undefined;
  #seq = 0;

  docsOf(index: string): readonly Doc[] {
    return [...(this.indices.get(index)?.docs.values() ?? [])].map((s) => s.source);
  }

  count(path: string): number {
    return this.log.filter((l) => l.path.endsWith(path)).length;
  }

  async request(request: OpenSearchRequest): Promise<OpenSearchResponse> {
    request.signal?.throwIfAborted();
    this.log.push({
      method: request.method,
      path: request.path,
      query: request.query,
      body: request.body,
      lines: request.lines,
    });
    await this.before(request);
    request.signal?.throwIfAborted();
    const answer = this.#answer(request);
    if (answer.status >= 400 && !(request.accept ?? []).includes(answer.status))
      throw new Error(
        `fake cluster: ${request.method} ${request.path} answered ${String(answer.status)}`,
      );
    return answer;
  }

  #answer(request: OpenSearchRequest): OpenSearchResponse {
    const parts = request.path
      .split("/")
      .filter((p) => p !== "")
      .map(decodeURIComponent);
    const [first, second, third] = parts;
    if (first === "_bulk") return this.#bulk(request);
    if (first === undefined) return { status: 200, body: { version: { number: "fake" } } };
    const index = this.indices.get(first);
    if (second === undefined) return this.#indexLevel(first, index, request);
    if (index === undefined) return { status: 404, body: { error: "index_not_found_exception" } };
    if (second === "_doc" && third !== undefined) return this.#doc(index, third, request);
    return this.#endpoint(index, second, request);
  }

  #indexLevel(
    name: string,
    index: FakeIndex | undefined,
    request: OpenSearchRequest,
  ): OpenSearchResponse {
    if (request.method === "GET") {
      if (index === undefined) return { status: 404, body: { error: "index_not_found_exception" } };
      const body = index.body as { mappings: unknown; settings: { index: { knn: boolean } } };
      return {
        status: 200,
        body: {
          [name]: {
            settings: { index: { knn: String(body.settings.index.knn) } },
            mappings: body.mappings,
          },
        },
      };
    }
    if (index !== undefined)
      return { status: 400, body: { error: { type: "resource_already_exists_exception" } } };
    this.indices.set(name, { body: request.body, docs: new Map() });
    return { status: 200, body: { acknowledged: true } };
  }

  #endpoint(index: FakeIndex, name: string, request: OpenSearchRequest): OpenSearchResponse {
    const query = (request.body as { query?: Query } | undefined)?.query ?? {};
    switch (name) {
      case "_refresh":
        return { status: 200, body: {} };
      case "_count":
        return { status: 200, body: { count: this.#matching(index, query).length } };
      case "_search":
        return { status: 200, body: this.#search(index, request.body as Query) };
      case "_msearch": {
        const lines = request.lines ?? [];
        const responses = lines
          .filter((_l, at) => at % 2 === 1)
          .map((l) => this.#search(index, l as Query));
        return { status: 200, body: { responses } };
      }
      case "_delete_by_query": {
        const gone = this.#matching(index, query);
        for (const [id] of gone) index.docs.delete(id);
        return { status: 200, body: { deleted: gone.length } };
      }
      default:
        return { status: 400, body: { error: `unsupported ${request.method} ${request.path}` } };
    }
  }

  #matching(index: FakeIndex, query: Query): [string, Stored][] {
    return [...index.docs.entries()].filter(([, s]) => passes(s.source, query));
  }

  #doc(index: FakeIndex, id: string, request: OpenSearchRequest): OpenSearchResponse {
    const found = index.docs.get(id);
    if (request.method === "GET")
      return found === undefined
        ? { status: 404, body: { found: false } }
        : { status: 200, body: { _source: found.source, _seq_no: found.seq, _primary_term: 1 } };
    const q = request.query ?? {};
    if (q.op_type === "create" && found !== undefined) return { status: 409, body: {} };
    if (q.if_seq_no !== undefined && found?.seq !== Number(q.if_seq_no))
      return { status: 409, body: {} };
    index.docs.set(id, { source: request.body as Doc, seq: ++this.#seq });
    return { status: 200, body: { result: "created" } };
  }

  #bulk(request: OpenSearchRequest): OpenSearchResponse {
    const lines = request.lines ?? [];
    for (let at = 0; at < lines.length; at += 2) {
      const action = (lines[at] as { index: { _index: string; _id: string } }).index;
      const index = this.indices.get(action._index);
      if (index === undefined)
        return { status: 200, body: { errors: true, items: [{ index: { error: "no index" } }] } };
      index.docs.set(action._id, { source: lines[at + 1] as Doc, seq: ++this.#seq });
    }
    return { status: 200, body: { errors: false, items: [] } };
  }

  #search(index: FakeIndex, body: Query): unknown {
    const size = Number(body.size ?? 10);
    const query = body.query as Query;
    let hits: Hit[];
    if ("knn" in query) {
      const { vector, k, filter } = (
        query.knn as { embedding: { vector: number[]; k: number; filter: Query } }
      ).embedding;
      hits = this.#matching(index, filter)
        .map(([_id, s]) => ({
          _id,
          _source: s.source,
          _score: (1 + cosine(vector, s.source.embedding as number[])) / 2,
        }))
        .sort((a, b) => b._score - a._score)
        .slice(0, k);
    } else {
      hits = this.#matching(index, query).map(([_id, s]) => ({
        _id,
        _source: s.source,
        _score: scoreOf(s.source, query),
      }));
    }
    const sort = (body.sort as Record<string, string>[] | undefined) ?? [{ _score: "desc" }];
    const keyOf = (h: Hit): unknown[] =>
      sort.map((s) => {
        const field = Object.keys(s)[0] ?? "_score";
        return field === "_score" ? h._score : valueAt(h._source, field);
      });
    hits.sort((a, b) => {
      for (const [i, s] of sort.entries()) {
        const order = Object.values(s)[0] === "desc" ? -1 : 1;
        const c = compareValues(keyOf(a)[i], keyOf(b)[i]) * order;
        if (c !== 0) return c;
      }
      return 0;
    });
    for (const h of hits) h.sort = keyOf(h);
    const after = body.search_after as unknown[] | undefined;
    if (after !== undefined)
      hits = hits.filter((h) => {
        for (const [i, s] of sort.entries()) {
          const order = Object.values(s)[0] === "desc" ? -1 : 1;
          const c = compareValues((h.sort ?? [])[i], after[i]) * order;
          if (c !== 0) return c > 0;
        }
        return false;
      });
    const wanted = body._source as string[] | undefined;
    const shown = hits.slice(0, size).map((h) => ({
      ...h,
      _source:
        wanted === undefined
          ? h._source
          : Object.fromEntries(Object.entries(h._source).filter(([key]) => wanted.includes(key))),
    }));
    return { hits: { hits: shown } };
  }
}
