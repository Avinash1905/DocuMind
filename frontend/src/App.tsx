import React, { useEffect, useMemo, useState } from "react";
import { DocuMindApiClient } from "./api";
import { AuditTable } from "./components/AuditTable";
import { DocumentList } from "./components/DocumentList";
import { DocumentViewer } from "./components/DocumentViewer";
import { QaChat, type QaMessage } from "./components/QaChat";
import { SearchConsole } from "./components/SearchConsole";
import { UploadPanel } from "./components/UploadPanel";
import type { AuditEventRecord, DocumentRecord, SearchHit, SearchMode } from "./types";

type ActiveTab = "workspace" | "search" | "qa" | "audit";

export interface AppProps {
  apiClient?: DocuMindApiClient;
}

export const App: React.FC<AppProps> = ({ apiClient }) => {
  const client = useMemo(() => apiClient ?? new DocuMindApiClient(), [apiClient]);
  const [activeTab, setActiveTab] = useState<ActiveTab>("workspace");
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [viewerContent, setViewerContent] = useState("");
  const [viewerLoading, setViewerLoading] = useState(false);
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searchLatency, setSearchLatency] = useState<number | undefined>(undefined);
  const [qaMessages, setQaMessages] = useState<QaMessage[]>([]);
  const [auditEvents, setAuditEvents] = useState<AuditEventRecord[]>([]);
  const [chainValid, setChainValid] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const selectedDoc = documents.find((d) => d.document_id === selectedId) ?? null;

  const refreshDocuments = async () => {
    try {
      const res = await client.listDocuments();
      setDocuments(res.items);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents.");
    }
  };

  useEffect(() => {
    void refreshDocuments();
  }, [client]);

  const handleSelect = async (documentId: string) => {
    setSelectedId(documentId);
    setViewerLoading(true);
    try {
      const res = await client.getDocumentContent(documentId);
      setViewerContent(res.content);
    } catch {
      setViewerContent("");
    } finally {
      setViewerLoading(false);
    }
  };

  const handleUpload = async (filename: string, content: string, tags: string[]) => {
    const res = await client.uploadTextDocument(filename, content, tags);
    await refreshDocuments();
    setSelectedId(res.document.document_id);
    setViewerContent(content);
  };

  const handleDelete = async (documentId: string) => {
    await client.deleteDocument(documentId);
    if (selectedId === documentId) {
      setSelectedId(null);
      setViewerContent("");
    }
    await refreshDocuments();
  };

  const handleSearch = async (query: string, mode: SearchMode) => {
    const res = await client.search(query, mode);
    setSearchHits(res.hits);
    setSearchLatency(res.latency_ms);
  };

  const handleAsk = async (question: string) => {
    const response = await client.ask(question, selectedId ? [selectedId] : []);
    setQaMessages((prev) => [
      { id: `${Date.now()}`, question, response },
      ...prev,
    ]);
  };

  const loadAudit = async () => {
    setActiveTab("audit");
    try {
      const res = await client.getAuditLog();
      setAuditEvents(res.items);
      setChainValid(res.chain_valid);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load audit log.");
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>DocuMind</h1>
        <nav aria-label="Primary navigation">
          <button type="button" onClick={() => setActiveTab("workspace")}>
            Workspace
          </button>
          <button type="button" onClick={() => setActiveTab("search")}>
            Search
          </button>
          <button type="button" onClick={() => setActiveTab("qa")}>
            Q&amp;A
          </button>
          <button type="button" onClick={() => void loadAudit()}>
            Audit
          </button>
        </nav>
      </header>

      {error && (
        <div role="alert" className="banner error">
          {error}
        </div>
      )}

      <main>
        {activeTab === "workspace" && (
          <div className="workspace-grid">
            <UploadPanel onUpload={handleUpload} />
            <DocumentList
              documents={documents}
              selectedId={selectedId}
              onSelect={(id) => void handleSelect(id)}
              onDelete={(id) => void handleDelete(id)}
            />
            <DocumentViewer document={selectedDoc} content={viewerContent} loading={viewerLoading} />
          </div>
        )}

        {activeTab === "search" && (
          <SearchConsole
            hits={searchHits}
            latencyMs={searchLatency}
            onSearch={handleSearch}
            onOpenDocument={(id) => {
              setActiveTab("workspace");
              void handleSelect(id);
            }}
          />
        )}

        {activeTab === "qa" && <QaChat messages={qaMessages} onAsk={handleAsk} />}

        {activeTab === "audit" && <AuditTable events={auditEvents} chainValid={chainValid} />}
      </main>
    </div>
  );
};

export default App;
