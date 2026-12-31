import type {
  AuditResponse,
  DocumentContentResponse,
  DocumentRecord,
  QaResponse,
  QaStreamEvent,
  SearchMode,
  SearchResponse,
  UploadResponse,
} from "./types";

export interface ApiClientOptions {
  baseUrl?: string;
  workspaceId?: string;
  apiKey?: string;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function parseSseChunk(rawChunk: string): QaStreamEvent[] {
  const events: QaStreamEvent[] = [];
  const blocks = rawChunk.split(/\r?\n\r?\n/);
  for (const block of blocks) {
    const dataLines = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim());
    if (dataLines.length === 0) continue;
    const jsonText = dataLines.join("\n");
    try {
      const parsed = JSON.parse(jsonText) as QaStreamEvent;
      if (parsed && typeof parsed === "object" && "type" in parsed) {
        events.push(parsed);
      }
    } catch {
      // Ignore malformed SSE keep-alive frames.
    }
  }
  return events;
}

export class DocuMindApiClient {
  private readonly baseUrl: string;
  private readonly workspaceId: string;
  private readonly apiKey?: string;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "/api/v1").replace(/\/+$/, "");
    this.workspaceId = options.workspaceId ?? "ws_default";
    this.apiKey = options.apiKey;
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
      "X-Workspace-ID": this.workspaceId,
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: { ...this.headers(), ...(init.headers as Record<string, string> | undefined) },
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => response.statusText);
      throw new ApiError(detail || `HTTP ${response.status}`, response.status);
    }
    return (await response.json()) as T;
  }

  async listDocuments(): Promise<{ items: DocumentRecord[]; total: number }> {
    return this.request(`/documents?workspace_id=${encodeURIComponent(this.workspaceId)}`);
  }

  async uploadTextDocument(filename: string, textContent: string, tags: string[] = []): Promise<UploadResponse> {
    return this.request("/documents", {
      method: "POST",
      body: JSON.stringify({
        filename,
        text_content: textContent,
        content_type: "text/plain",
        workspace_id: this.workspaceId,
        tags,
      }),
    });
  }

  async getDocumentContent(documentId: string): Promise<DocumentContentResponse> {
    return this.request(`/documents/${encodeURIComponent(documentId)}/content`);
  }

  async deleteDocument(documentId: string): Promise<{ document_id: string; deleted: boolean }> {
    return this.request(`/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
  }

  async search(query: string, mode: SearchMode = "hybrid", topK = 10): Promise<SearchResponse> {
    return this.request("/search", {
      method: "POST",
      body: JSON.stringify({
        query,
        workspace_id: this.workspaceId,
        mode,
        top_k: topK,
      }),
    });
  }

  async ask(question: string, documentIds: string[] = [], topK = 6): Promise<QaResponse> {
    return this.request("/qa", {
      method: "POST",
      body: JSON.stringify({
        question,
        workspace_id: this.workspaceId,
        document_ids: documentIds,
        top_k: topK,
        stream: false,
      }),
    });
  }

  async streamAsk(
    question: string,
    onEvent: (event: QaStreamEvent) => void,
    documentIds: string[] = [],
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/qa`, {
      method: "POST",
      headers: { ...this.headers(), Accept: "text/event-stream" },
      body: JSON.stringify({
        question,
        workspace_id: this.workspaceId,
        document_ids: documentIds,
        stream: true,
      }),
    });
    if (!response.ok || !response.body) {
      throw new ApiError(`Stream failed with status ${response.status}`, response.status);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const boundary = buffer.lastIndexOf("\n\n");
      if (boundary !== -1) {
        const ready = buffer.slice(0, boundary + 2);
        buffer = buffer.slice(boundary + 2);
        for (const event of parseSseChunk(ready)) {
          onEvent(event);
        }
      }
    }
    if (buffer.trim()) {
      for (const event of parseSseChunk(buffer)) {
        onEvent(event);
      }
    }
  }

  async getAuditLog(limit = 50): Promise<AuditResponse> {
    return this.request(`/admin/audit?workspace_id=${encodeURIComponent(this.workspaceId)}&limit=${limit}`);
  }
}
