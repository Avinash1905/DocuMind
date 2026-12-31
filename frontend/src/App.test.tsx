import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import { DocuMindApiClient, parseSseChunk } from "./api";
import type { AuditResponse, DocumentRecord, QaResponse, SearchResponse } from "./types";

const sampleDoc: DocumentRecord = {
  document_id: "doc_123",
  workspace_id: "ws_default",
  filename: "security.md",
  content_type: "text/markdown",
  size_bytes: 128,
  sha256: "abcdef1234567890",
  status: "indexed",
  chunk_count: 1,
  tags: ["security"],
  metadata: {},
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
};

function createMockClient(): DocuMindApiClient {
  const client = new DocuMindApiClient({ baseUrl: "http://localhost:8000/api/v1" });
  vi.spyOn(client, "listDocuments").mockResolvedValue({ items: [sampleDoc], total: 1 });
  vi.spyOn(client, "getDocumentContent").mockResolvedValue({
    document_id: "doc_123",
    filename: "security.md",
    content: "AES-256-GCM encryption protects all documents.",
  });
  vi.spyOn(client, "search").mockResolvedValue({
    query: "encryption",
    mode: "hybrid",
    total_hits: 1,
    latency_ms: 4.2,
    hits: [
      {
        document_id: "doc_123",
        chunk_id: "doc_123_c0",
        score: 0.91,
        snippet: "AES-256-GCM encryption protects all documents.",
        page: 1,
        metadata: { filename: "security.md" },
      },
    ],
  } satisfies SearchResponse);
  vi.spyOn(client, "ask").mockResolvedValue({
    answer: "Documents are encrypted with AES-256-GCM [cit_1].",
    citations: [
      {
        citation_id: "cit_1",
        document_id: "doc_123",
        chunk_id: "doc_123_c0",
        quote: "AES-256-GCM encryption protects all documents.",
        page: 1,
        confidence: 0.92,
      },
    ],
    grounded: true,
    confidence: 0.92,
    latency_ms: 12.5,
    warnings: [],
  } satisfies QaResponse);
  vi.spyOn(client, "getAuditLog").mockResolvedValue({
    items: [
      {
        event_id: "evt_1",
        workspace_id: "ws_default",
        actor: "admin",
        action: "document.uploaded",
        resource: "doc_123",
        timestamp: "2026-01-01T00:00:00Z",
        prev_hash: "0".repeat(64),
        event_hash: "a".repeat(64),
        details: {},
      },
    ],
    total: 1,
    chain_valid: true,
    broken_index: null,
  } satisfies AuditResponse);
  return client;
}

describe("DocuMind App", () => {
  it("loads documents and previews selected content", async () => {
    const client = createMockClient();
    render(<App apiClient={client} />);

    await waitFor(() => expect(screen.getByText("security.md")).toBeTruthy());
    fireEvent.click(screen.getByText("security.md"));
    await waitFor(() =>
      expect(screen.getByText("AES-256-GCM encryption protects all documents.")).toBeTruthy(),
    );
  });

  it("executes hybrid search from the Search tab", async () => {
    const client = createMockClient();
    render(<App apiClient={client} />);

    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    fireEvent.change(screen.getByLabelText("Search query"), { target: { value: "encryption" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => expect(screen.getByText(/score 0.910/i)).toBeTruthy());
  });

  it("renders grounded citations in Q&A tab", async () => {
    const client = createMockClient();
    render(<App apiClient={client} />);

    fireEvent.click(screen.getByRole("button", { name: "Q&A" }));
    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "How are files encrypted?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    await waitFor(() => expect(screen.getByText("[cit_1]")).toBeTruthy());
  });

  it("loads audit table and shows verified chain badge", async () => {
    const client = createMockClient();
    render(<App apiClient={client} />);

    fireEvent.click(screen.getByRole("button", { name: "Audit" }));
    await waitFor(() => expect(screen.getByText("Chain verified")).toBeTruthy());
    expect(screen.getByText("document.uploaded")).toBeTruthy();
  });
});

describe("parseSseChunk", () => {
  it("parses token, citation, and done SSE frames", () => {
    const raw = [
      'data: {"type":"token","text":"Hello "}',
      'data: {"type":"done","grounded":true,"confidence":0.9}',
    ].join("\n\n");
    const events = parseSseChunk(raw);
    expect(events).toHaveLength(2);
    expect(events[0]).toEqual({ type: "token", text: "Hello " });
    expect(events[1]).toEqual({ type: "done", grounded: true, confidence: 0.9 });
  });
});
