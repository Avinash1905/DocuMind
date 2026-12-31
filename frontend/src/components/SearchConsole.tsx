import React, { useState } from "react";
import type { SearchHit, SearchMode } from "../types";

export interface SearchConsoleProps {
  hits: SearchHit[];
  latencyMs?: number;
  onSearch: (query: string, mode: SearchMode) => Promise<void>;
  onOpenDocument?: (documentId: string) => void;
}

export const SearchConsole: React.FC<SearchConsoleProps> = ({
  hits,
  latencyMs,
  onSearch,
  onOpenDocument,
}) => {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [searching, setSearching] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      await onSearch(query.trim(), mode);
    } finally {
      setSearching(false);
    }
  };

  return (
    <section aria-label="Search console" className="panel search-console">
      <h2>Hybrid Search</h2>
      <form onSubmit={handleSubmit}>
        <input
          type="search"
          aria-label="Search query"
          placeholder="Search clauses, metrics, or concepts..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          aria-label="Search mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as SearchMode)}
        >
          <option value="hybrid">Hybrid</option>
          <option value="bm25">BM25</option>
          <option value="vector">Vector</option>
        </select>
        <button type="submit" disabled={searching}>
          {searching ? "Searching..." : "Search"}
        </button>
      </form>

      {typeof latencyMs === "number" && (
        <p className="meta">
          {hits.length} results ({latencyMs.toFixed(1)} ms)
        </p>
      )}

      <ul className="search-hits">
        {hits.map((hit) => (
          <li key={hit.chunk_id}>
            <div>
              <strong>{String(hit.metadata.filename ?? hit.document_id)}</strong>
              <span>score {hit.score.toFixed(3)}</span>
            </div>
            <p>{hit.snippet}</p>
            {onOpenDocument && (
              <button type="button" onClick={() => onOpenDocument(hit.document_id)}>
                Open document
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
};
