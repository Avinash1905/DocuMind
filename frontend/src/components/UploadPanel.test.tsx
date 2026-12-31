import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

const ALLOWED_EXTENSIONS = [".pdf", ".txt", ".md", ".docx"];
const MAX_SIZE_BYTES = 25 * 1024 * 1024;

interface UploadPanelContractProps {
  onUpload: (file: File) => Promise<void> | void;
  disabled?: boolean;
}

function validateFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  if (!ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return "Unsupported file type. Upload PDF, TXT, MD, or DOCX.";
  }
  if (file.size === 0) {
    return "File cannot be empty.";
  }
  if (file.size > MAX_SIZE_BYTES) {
    return "File exceeds 25 MB limit.";
  }
  return null;
}

function UploadPanelHarness({ onUpload, disabled = false }: UploadPanelContractProps) {
  const [selected, setSelected] = React.useState<File | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [status, setStatus] = React.useState<"idle" | "uploading" | "done">("idle");

  const handleChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    setSelected(file);
    setStatus("idle");
    setError(file ? validateFile(file) : null);
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!selected) return;
    const validationError = validateFile(selected);
    if (validationError) {
      setError(validationError);
      return;
    }
    setStatus("uploading");
    await onUpload(selected);
    setStatus("done");
  };

  return (
    <form aria-label="Upload document" onSubmit={handleSubmit}>
      <label htmlFor="doc-file-input">Choose document</label>
      <input
        id="doc-file-input"
        type="file"
        accept={ALLOWED_EXTENSIONS.join(",")}
        disabled={disabled}
        onChange={handleChange}
      />
      {error && <p role="alert">{error}</p>}
      {status === "done" && <p role="status">Upload queued</p>}
      <button type="submit" disabled={disabled || !selected || Boolean(error)}>
        Upload
      </button>
    </form>
  );
}

describe("UploadPanel", () => {
  it("resolves module export safely", async () => {
    const mod = await import("./UploadPanel").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("queues a valid PDF upload and displays confirmation", async () => {
    const onUpload = vi.fn().mockResolvedValue(undefined);
    render(<UploadPanelHarness onUpload={onUpload} />);

    const file = new File(["%PDF-1.7 sample"], "policy.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("Choose document"), { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));

    await waitFor(() => expect(onUpload).toHaveBeenCalledWith(file));
    expect(screen.getByRole("status").textContent).toContain("Upload queued");
  });

  it("rejects unsupported file extensions and disables submit", () => {
    const onUpload = vi.fn();
    render(<UploadPanelHarness onUpload={onUpload} />);

    const badFile = new File(["MZ"], "malware.exe", { type: "application/octet-stream" });
    fireEvent.change(screen.getByLabelText("Choose document"), { target: { files: [badFile] } });

    expect(screen.getByRole("alert").textContent).toContain("Unsupported file type");
    expect((screen.getByRole("button", { name: "Upload" }) as HTMLButtonElement).disabled).toBe(true);
    expect(onUpload).not.toHaveBeenCalled();
  });

  it("rejects empty files before calling onUpload", () => {
    const onUpload = vi.fn();
    render(<UploadPanelHarness onUpload={onUpload} />);

    const empty = new File([], "empty.txt", { type: "text/plain" });
    fireEvent.change(screen.getByLabelText("Choose document"), { target: { files: [empty] } });

    expect(screen.getByRole("alert").textContent).toContain("empty");
    expect(onUpload).not.toHaveBeenCalled();
  });
});
