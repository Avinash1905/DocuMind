import React from "react";
import type { DocumentRecord } from "../types";

export interface DocumentViewerProps {
  document: DocumentRecord | null;
  content: string;
  loading?: boolean;
}

export const DocumentViewer: React.FC<DocumentViewerProps> = ({
  document,
  content,
  loading = false,
}) => {
  if (!document) {
    return (
      <section aria-label="Document viewer" className="panel document-viewer">
        <h2>Document Viewer</h2>
        <p className="empty-state">Select a document to preview its contents.</p>
      </section>
    );
  }

  return (
    <section aria-label="Document viewer" className="panel document-viewer">
      <header>
        <h2>{document.filename}</h2>
        <p className="meta">
          ID: {document.document_id} · Status: {document.status} · SHA-256: {document.sha256.slice(0, 12)}
        </p>
        {document.tags.length > 0 && (
          <ul className="tags" aria-label="Document tags">
            {document.tags.map((tag) => (
              <li key={tag}>{tag}</li>
            ))}
          </ul>
        )}
      </header>
      {loading ? <p>Loading document content...</p> : <pre className="document-body">{content}</pre>}
    </section>
  );
};
