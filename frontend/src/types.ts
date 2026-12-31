export type DocumentStatus = "pending" | "processing" | "indexed" | "failed" | "deleted";

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export type SearchMode = "bm25" | "vector" | "hybrid";

export interface DocumentRecord {
  document_id: string;
  workspace_id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  status: DocumentStatus;
  chunk_count: number;
  tags: string[];
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface DocumentContentResponse {
  document_id: string;
  filename: string;
  content: string;
}

export interface JobRecord {
  job_id: string;
  document_id: string;
  workspace_id: string;
  status: JobStatus;
  progress: number;
  stage: string;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface UploadResponse {
  document: DocumentRecord;
  job: JobRecord;
  duplicate: boolean;
}

export interface SearchHit {
  document_id: string;
  chunk_id: string;
  score: number;
  snippet: string;
  page?: number | null;
  metadata: Record<string, unknown>;
}

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  total_hits: number;
  latency_ms: number;
  hits: SearchHit[];
}

export interface Citation {
  citation_id: string;
  document_id: string;
  chunk_id: string;
  quote: string;
  page?: number | null;
  confidence: number;
}

export interface QaResponse {
  answer: string;
  citations: Citation[];
  grounded: boolean;
  confidence: number;
  latency_ms: number;
  warnings: string[];
}

export type QaStreamEvent =
  | { type: "token"; text: string }
  | { type: "citations"; citations: Citation[] }
  | { type: "done"; grounded: boolean; confidence: number };

export interface AuditEventRecord {
  event_id: string;
  workspace_id: string;
  actor: string;
  action: string;
  resource: string;
  timestamp: string;
  prev_hash: string;
  event_hash: string;
  details: Record<string, unknown>;
}

export interface AuditResponse {
  items: AuditEventRecord[];
  total: number;
  chain_valid: boolean;
  broken_index: number | null;
}

export interface WorkspaceRecord {
  workspace_id: string;
  name: string;
  retention_days: number;
  max_upload_mb: number;
  members: Array<{ user_id: string; email: string; role: string }>;
}
