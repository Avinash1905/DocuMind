import React from "react";
import type { AuditEventRecord } from "../types";

export interface AuditTableProps {
  events: AuditEventRecord[];
  chainValid: boolean;
}

export const AuditTable: React.FC<AuditTableProps> = ({ events, chainValid }) => {
  return (
    <section aria-label="Audit log" className="panel audit-table">
      <header>
        <h2>Audit Log</h2>
        <span className={chainValid ? "badge ok" : "badge warn"}>
          {chainValid ? "Chain verified" : "Chain integrity error"}
        </span>
      </header>
      {events.length === 0 ? (
        <p className="empty-state">No audit events recorded yet.</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Actor</th>
              <th>Action</th>
              <th>Resource</th>
              <th>Hash</th>
            </tr>
          </thead>
          <tbody>
            {events.map((event) => (
              <tr key={event.event_id}>
                <td>{event.timestamp}</td>
                <td>{event.actor}</td>
                <td>{event.action}</td>
                <td>{event.resource}</td>
                <td>
                  <code>{event.event_hash.slice(0, 10)}</code>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
};
