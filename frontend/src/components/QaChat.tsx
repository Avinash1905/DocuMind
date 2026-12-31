import React, { useState } from "react";
import type { QaResponse } from "../types";

export interface QaMessage {
  id: string;
  question: string;
  response: QaResponse;
}

export interface QaChatProps {
  messages: QaMessage[];
  onAsk: (question: string) => Promise<void>;
}

export const QaChat: React.FC<QaChatProps> = ({ messages, onAsk }) => {
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    const cleaned = question.trim();
    if (!cleaned) return;
    setAsking(true);
    try {
      await onAsk(cleaned);
      setQuestion("");
    } finally {
      setAsking(false);
    }
  };

  return (
    <section aria-label="Grounded Q&A" className="panel qa-chat">
      <h2>Ask DocuMind</h2>
      <form onSubmit={handleSubmit}>
        <input
          type="text"
          aria-label="Ask a question"
          placeholder="Ask a question grounded in your documents..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button type="submit" disabled={asking}>
          {asking ? "Thinking..." : "Ask"}
        </button>
      </form>

      <div className="qa-history">
        {messages.map((msg) => (
          <article key={msg.id} className="qa-turn">
            <h3>{msg.question}</h3>
            <p>{msg.response.answer}</p>
            <p className="meta">
              {msg.response.grounded ? "Grounded" : "Unverified"} · Confidence{" "}
              {(msg.response.confidence * 100).toFixed(0)}%
            </p>
            {msg.response.citations.length > 0 && (
              <ul aria-label="Citations" className="citations">
                {msg.response.citations.map((cit) => (
                  <li key={cit.citation_id}>
                    <strong>[{cit.citation_id}]</strong> {cit.quote}
                    {cit.page ? ` (p. ${cit.page})` : ""}
                  </li>
                ))}
              </ul>
            )}
          </article>
        ))}
      </div>
    </section>
  );
};
