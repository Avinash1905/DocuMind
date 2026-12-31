import React from "react";
import type { DocumentRecord } from "../types";

export interface DocumentListProps {
  documents: DocumentRecord[];
  selectedId: string | null;
  onSelect: (documentId: string) => void;
  onDelete: (documentId: string) => void;
}

export const DocumentList: React.FC<DocumentListProps> = ({
  documents,
  selectedId,
  onSelect,
  onDelete,
}) => {
  return (
    <section aria-label="Document library" className="panel document-list">
      <h2>Documents ({documents.length})</h2>
      {documents.length === 0 ? (
        <p className="empty-state">No documents indexed yet.</p>
      ) : (
        <ul>
          {documents.map((doc) => {
            const isSelected = doc.document_id === selectedId;
            return (
              <li key={doc.document_id} className={isSelected ? "selected" : ""}>
                <button
                  type="button"
                  onClick={() => onSelect(doc.document_id)}
                  aria-pressed={isSelected}
                >
                  <strong>{doc.filename}</strong>
                  <span>
                    {doc.status} · {doc.chunk_count} chunks · {doc.size_bytes} B
                  </span>
                </button>
                <button
                  type="button"
                  aria-label={`Delete ${doc.filename}`}
                  onClick={() => onDelete(doc.document_id)}
                >
                  Delete
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
};
