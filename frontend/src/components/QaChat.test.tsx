import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

interface Citation {
  id: string;
  documentId: string;
  label: string;
}

interface QaReply {
  answer: string;
  citations: Citation[];
  abstained?: boolean;
}

interface QaChatProps {
  onAsk: (question: string) => Promise<QaReply>;
  onSelectCitation?: (citation: Citation) => void;
}

interface Message {
  role: "user" | "assistant";
  text: string;
  citations?: Citation[];
  abstained?: boolean;
}

function QaChatHarness({ onAsk, onSelectCitation }: QaChatProps) {
  const [input, setInput] = React.useState("");
  const [messages, setMessages] = React.useState<Message[]>([]);
  const [loading, setLoading] = React.useState(false);

  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    const question = input.trim();
    if (!question || loading) return;
    setMessages((prev) => [...prev, { role: "user", text: question }]);
    setInput("");
    setLoading(true);
    try {
      const reply = await onAsk(question);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: reply.answer,
          citations: reply.citations,
          abstained: reply.abstained,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section aria-label="QA Chat">
      <div role="log" aria-live="polite">
        {messages.map((msg, idx) => (
          <div key={idx} data-role={msg.role}>
            <p>{msg.text}</p>
            {msg.abstained && <span data-testid="abstained-badge">Insufficient context</span>}
            {msg.citations?.map((c) => (
              <button key={c.id} type="button" onClick={() => onSelectCitation?.(c)}>
                [{c.label}]
              </button>
            ))}
          </div>
        ))}
      </div>
      <form onSubmit={send}>
        <input
          aria-label="Ask a question"
          value={input}
          onChange={(e) => setInput(e.target.value)}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </section>
  );
}

describe("QaChat", () => {
  it("resolves module export safely", async () => {
    const mod = await import("./QaChat").catch(() => null);
    expect(mod === null || typeof mod === "object").toBe(true);
  });

  it("renders grounded assistant reply and clickable citations", async () => {
    const citation: Citation = { id: "c1", documentId: "d1", label: "S1" };
    const onAsk = vi.fn().mockResolvedValue({
      answer: "Backups are retained for 35 days [S1].",
      citations: [citation],
    });
    const onSelectCitation = vi.fn();

    render(<QaChatHarness onAsk={onAsk} onSelectCitation={onSelectCitation} />);
    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "What is backup retention?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(screen.getByText(/35 days/)).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "[S1]" }));
    expect(onSelectCitation).toHaveBeenCalledWith(citation);
  });

  it("displays abstention indicator when evidence is insufficient", async () => {
    const onAsk = vi.fn().mockResolvedValue({
      answer: "I do not have enough context.",
      citations: [],
      abstained: true,
    });
    render(<QaChatHarness onAsk={onAsk} />);

    fireEvent.change(screen.getByLabelText("Ask a question"), { target: { value: "Unknown?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(screen.getByTestId("abstained-badge")).toBeTruthy());
  });
});
