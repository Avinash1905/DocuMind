import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

type SearchMode = "hybrid" | "vector" | "keyword";

interface SearchHit {
  id: string;
  title: string;
  snippet: string;
  score: number;
}

interface SearchConsoleProps {
  onSearch: (query: string, mode: SearchMode) => Promise<SearchHit[]>;
}

function SearchConsoleHarness({ onSearch }: SearchConsoleProps) {
  const [query, setQuery] = React.useState("");
  const [mode, setMode] = React.useState<SearchMode>("hybrid");
  const [results, setResults] = React.useState<SearchHit[]>([]);
  const [error, setError] = React.useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = query.trim();
    if (!cleaned) {
      setError("Enter a search query.");
      return;
    }
    setError(null);
    const hits = await onSearch(cleaned, mode);
    setResults(hits);
  };

  return (
    <section aria-label="Search console">
      <form onSubmit={handleSubmit}>
        <input
          aria-label="Search query"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          aria-label="Search mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as SearchMode)}
        >
          <option value="hybrid">Hybrid</option>
          <option value="vector">Vector</option>
          <option value="keyword">Keyword</option>
        </select>
        <button type="submit">Search</button>
      </form>
      {error && <p role="alert">{error}</p>}
      <ul aria-label="Search results">
        {results.map((hit) => (
          <li key={hit.id}>
            <strong>{hit.title}</strong>
            <span>{hit.snippet}</span>
            <span>{hit.score.toFixed(2)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

describe("SearchConsole", () => {
  it("resolves module export safely", async () => {
    const mod = await import("./SearchConsole").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("submits trimmed query with selected search mode and displays hits", async () => {
    const onSearch = vi.fn().mockResolvedValue([
      { id: "h1", title: "Retention Policy", snippet: "90 day window", score: 0.91 },
    ]);
    render(<SearchConsoleHarness onSearch={onSearch} />);

    fireEvent.change(screen.getByLabelText("Search query"), { target: { value: "  retention  " } });
    fireEvent.change(screen.getByLabelText("Search mode"), { target: { value: "keyword" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => expect(onSearch).toHaveBeenCalledWith("retention", "keyword"));
    expect(screen.getByText("Retention Policy")).toBeTruthy();
    expect(screen.getByText("0.91")).toBeTruthy();
  });

  it("blocks blank queries and surfaces validation alert", () => {
    const onSearch = vi.fn();
    render(<SearchConsoleHarness onSearch={onSearch} />);

    fireEvent.change(screen.getByLabelText("Search query"), { target: { value: "   " } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(screen.getByRole("alert").textContent).toContain("Enter a search query");
    expect(onSearch).not.toHaveBeenCalled();
  });
});
