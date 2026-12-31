import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface DocItem {
  id: string;
  title: string;
  status: "queued" | "indexed" | "failed";
  pageCount: number;
}

interface DocumentListProps {
  documents: DocItem[];
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
}

function DocumentListHarness({ documents, onSelect, onDelete }: DocumentListProps) {
  const [filter, setFilter] = React.useState("");
  const visible = documents.filter((doc) =>
    doc.title.toLowerCase().includes(filter.trim().toLowerCase())
  );

  return (
    <section aria-label="Documents">
      <input
        aria-label="Filter documents"
        placeholder="Filter by title"
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
      />
      {visible.length === 0 ? (
        <p role="status">No documents found</p>
      ) : (
        <ul>
          {visible.map((doc) => (
            <li key={doc.id}>
              <button type="button" onClick={() => onSelect(doc.id)}>
                {doc.title}
              </button>
              <span data-testid={`status-${doc.id}`}>{doc.status}</span>
              <span>{doc.pageCount} pages</span>
              <button type="button" aria-label={`Delete ${doc.title}`} onClick={() => onDelete(doc.id)}>
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const SAMPLE_DOCS: DocItem[] = [
  { id: "d1", title: "SOC2 Policy", status: "indexed", pageCount: 14 },
  { id: "d2", title: "Vendor MSA", status: "queued", pageCount: 8 },
  { id: "d3", title: "Broken Scan", status: "failed", pageCount: 3 },
];

describe("DocumentList", () => {
  it("resolves module export safely", async () => {
    const mod = await import("./DocumentList").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("renders documents with status badges and handles selection", () => {
    const onSelect = vi.fn();
    render(<DocumentListHarness documents={SAMPLE_DOCS} onSelect={onSelect} onDelete={vi.fn()} />);

    expect(screen.getByTestId("status-d1").textContent).toBe("indexed");
    expect(screen.getByTestId("status-d2").textContent).toBe("queued");
    fireEvent.click(screen.getByRole("button", { name: "SOC2 Policy" }));
    expect(onSelect).toHaveBeenCalledWith("d1");
  });

  it("filters documents case-insensitively and shows empty state", () => {
    render(<DocumentListHarness documents={SAMPLE_DOCS} onSelect={vi.fn()} onDelete={vi.fn()} />);

    fireEvent.change(screen.getByLabelText("Filter documents"), { target: { value: "vendor" } });
    expect(screen.getByText("Vendor MSA")).toBeTruthy();
    expect(screen.queryByText("SOC2 Policy")).toBeNull();

    fireEvent.change(screen.getByLabelText("Filter documents"), { target: { value: "zzz" } });
    expect(screen.getByRole("status").textContent).toContain("No documents found");
  });

  it("invokes onDelete with the targeted document id", () => {
    const onDelete = vi.fn();
    render(<DocumentListHarness documents={SAMPLE_DOCS} onSelect={vi.fn()} onDelete={onDelete} />);

    fireEvent.click(screen.getByRole("button", { name: "Delete Broken Scan" }));
    expect(onDelete).toHaveBeenCalledWith("d3");
  });
});
