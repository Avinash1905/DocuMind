import React, { useState } from "react";

export interface UploadPanelProps {
  onUpload: (filename: string, content: string, tags: string[]) => Promise<void>;
  disabled?: boolean;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({ onUpload, disabled = false }) => {
  const [filename, setFilename] = useState("");
  const [content, setContent] = useState("");
  const [tagsInput, setTagsInput] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    const trimmedName = filename.trim();
    if (!trimmedName || !content.trim()) {
      setError("Filename and document text are required.");
      return;
    }
    const tags = tagsInput
      .split(",")
      .map((tag) => tag.trim())
      .filter(Boolean);

    setError(null);
    setSubmitting(true);
    try {
      await onUpload(trimmedName, content, tags);
      setFilename("");
      setContent("");
      setTagsInput("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section aria-label="Upload document" className="panel upload-panel">
      <h2>Upload Document</h2>
      <form onSubmit={handleSubmit}>
        <label htmlFor="doc-filename">Filename</label>
        <input
          id="doc-filename"
          type="text"
          placeholder="architecture-notes.md"
          value={filename}
          onChange={(e) => setFilename(e.target.value)}
          disabled={disabled || submitting}
        />

        <label htmlFor="doc-tags">Tags (comma-separated)</label>
        <input
          id="doc-tags"
          type="text"
          placeholder="policy, engineering"
          value={tagsInput}
          onChange={(e) => setTagsInput(e.target.value)}
          disabled={disabled || submitting}
        />

        <label htmlFor="doc-content">Content</label>
        <textarea
          id="doc-content"
          rows={4}
          placeholder="Paste document text to index..."
          value={content}
          onChange={(e) => setContent(e.target.value)}
          disabled={disabled || submitting}
        />

        {error && (
          <p role="alert" className="error-text">
            {error}
          </p>
        )}

        <button type="submit" disabled={disabled || submitting}>
          {submitting ? "Indexing..." : "Upload & Index"}
        </button>
      </form>
    </section>
  );
};
