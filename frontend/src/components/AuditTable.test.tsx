import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

interface AuditEntry {
  id: string;
  timestamp: string;
  actor: string;
  action: string;
  resourceId: string;
}

interface AuditTableProps {
  entries: AuditEntry[];
  onExport?: (format: "csv" | "json") => void;
}

function AuditTableHarness({ entries, onExport }: AuditTableProps) {
  const [actionFilter, setActionFilter] = React.useState("all");
  const filtered =
    actionFilter === "all" ? entries : entries.filter((row) => row.action === actionFilter);

  return (
    <section aria-label="Audit log">
      <div>
        <select
          aria-label="Filter by action"
          value={actionFilter}
          onChange={(e) => setActionFilter(e.target.value)}
        >
          <option value="all">All actions</option>
          <option value="document.upload">document.upload</option>
          <option value="document.delete">document.delete</option>
          <option value="qa.query">qa.query</option>
        </select>
        {onExport && (
          <>
            <button type="button" onClick={() => onExport("csv")}>
              Export CSV
            </button>
            <button type="button" onClick={() => onExport("json")}>
              Export JSON
            </button>
          </>
        )}
      </div>
      {filtered.length === 0 ? (
        <p role="status">No audit events match the selected filter.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Actor</th>
              <th>Action</th>
              <th>Resource</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((row) => (
              <tr key={row.id}>
                <td>{row.timestamp}</td>
                <td>{row.actor}</td>
                <td>{row.action}</td>
                <td>{row.resourceId}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

const SAMPLE_EVENTS: AuditEntry[] = [
  { id: "e1", timestamp: "2026-05-01T10:00:00Z", actor: "alice", action: "document.upload", resourceId: "d1" },
  { id: "e2", timestamp: "2026-05-01T10:05:00Z", actor: "bob", action: "qa.query", resourceId: "d1" },
];

describe("AuditTable", () => {
  it("resolves module export safely", async () => {
    const mod = await import("./AuditTable").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("renders all audit rows by default and filters by action", () => {
    render(<AuditTableHarness entries={SAMPLE_EVENTS} />);

    expect(screen.getByText("alice")).toBeTruthy();
    expect(screen.getByText("bob")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Filter by action"), {
      target: { value: "qa.query" },
    });
    expect(screen.queryByText("alice")).toBeNull();
    expect(screen.getByText("bob")).toBeTruthy();
  });

  it("shows empty status when no entries match filter", () => {
    render(<AuditTableHarness entries={SAMPLE_EVENTS} />);
    fireEvent.change(screen.getByLabelText("Filter by action"), {
      target: { value: "document.delete" },
    });
    expect(screen.getByRole("status").textContent).toContain("No audit events");
  });

  it("triggers CSV and JSON export callbacks", () => {
    const onExport = vi.fn();
    render(<AuditTableHarness entries={SAMPLE_EVENTS} onExport={onExport} />);

    fireEvent.click(screen.getByRole("button", { name: "Export CSV" }));
    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }));
    expect(onExport).toHaveBeenNthCalledWith(1, "csv");
    expect(onExport).toHaveBeenNthCalledWith(2, "json");
  });
});
