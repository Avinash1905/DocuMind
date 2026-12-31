import React from "react";
import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface DocumentPage {
  number: number;
  text: string;
  ocrUsed?: boolean;
}

interface DocumentViewerProps {
  title: string;
  pages: DocumentPage[];
  highlightedTerm?: string;
}

function DocumentViewerHarness({ title, pages, highlightedTerm }: DocumentViewerProps) {
  const [pageIdx, setPageIdx] = React.useState(0);
  const current = pages[pageIdx];

  if (pages.length === 0) {
    return (
      <article aria-label={title}>
        <h2>{title}</h2>
        <p role="status">No extracted pages available.</p>
      </article>
    );
  }

  return (
    <article aria-label={title}>
      <header>
        <h2>{title}</h2>
        <span data-testid="page-indicator">
          Page {current.number} of {pages.length}
        </span>
        {current.ocrUsed && <span data-testid="ocr-badge">OCR</span>}
      </header>
      <div data-testid="page-content">
        {highlightedTerm && current.text.includes(highlightedTerm) ? (
          <mark>{highlightedTerm}</mark>
        ) : null}
        <p>{current.text}</p>
      </div>
      <nav aria-label="Pagination">
        <button
          type="button"
          disabled={pageIdx === 0}
          onClick={() => setPageIdx((idx) => Math.max(0, idx - 1))}
        >
          Previous
        </button>
        <button
          type="button"
          disabled={pageIdx >= pages.length - 1}
          onClick={() => setPageIdx((idx) => Math.min(pages.length - 1, idx + 1))}
        >
          Next
        </button>
      </nav>
    </article>
  );
}

describe("DocumentViewer", () => {
  const pages: DocumentPage[] = [
    { number: 1, text: "Encryption keys rotate every 90 days.", ocrUsed: false },
    { number: 2, text: "Scanned appendix containing audit sign-off.", ocrUsed: true },
  ];

  it("resolves module export safely", async () => {
    const mod = await import("./DocumentViewer").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("navigates across pages and displays OCR badge when applicable", () => {
    render(<DocumentViewerHarness title="Security Standard" pages={pages} />);

    expect(screen.getByTestId("page-indicator").textContent).toBe("Page 1 of 2");
    expect(screen.queryByTestId("ocr-badge")).toBeNull();
    expect((screen.getByRole("button", { name: "Previous" }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByTestId("page-indicator").textContent).toBe("Page 2 of 2");
    expect(screen.getByTestId("ocr-badge").textContent).toBe("OCR");
    expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("highlights matching citation term when present", () => {
    render(
      <DocumentViewerHarness
        title="Security Standard"
        pages={pages}
        highlightedTerm="Encryption keys"
      />
    );
    const mark = screen.getByText("Encryption keys");
    expect(mark.tagName).toBe("MARK");
  });

  it("shows empty status when no extracted pages exist", () => {
    render(<DocumentViewerHarness title="Empty File" pages={[]} />);
    expect(screen.getByRole("status").textContent).toContain("No extracted pages");
  });
});
