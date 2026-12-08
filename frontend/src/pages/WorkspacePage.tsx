import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  FileText,
  Send,
  SlidersHorizontal,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { aeroApi } from '../services/aeroApi';
import {
  AeroSettings,
  ChatMessage,
  EvidenceChunk,
  QueryResponse,
  RAGMode,
} from '../types/aero';

interface WorkspacePageProps {
  settings: AeroSettings;
  onQueryExecuted: (response: QueryResponse) => void;
  pendingQuery?: { question: string; mode: RAGMode } | null;
  onClearPendingQuery?: () => void;
}

const MODES: { id: RAGMode; label: string; description: string }[] = [
  {
    id: 'STANDARD_RAG',
    label: 'STANDARD_RAG',
    description:
      'Top-k chunks ranked purely by dense retrieval similarity without budget pruning or redundancy penalty.',
  },
  {
    id: 'BUDGET_MATCHED',
    label: 'BUDGET_MATCHED',
    description:
      'Greedy top-down relevance selection capped strictly at word budget B, ignoring pairwise redundancy.',
  },
  {
    id: 'GREEDY_AEOS',
    label: 'GREEDY_AEOS',
    description:
      'Iterative marginal-utility greedy selection maximizing U(S) under budget B (fast polynomial approximation; does not guarantee global optimality).',
  },
  {
    id: 'EXACT_AEOS',
    label: 'EXACT_AEOS',
    description:
      'Exhaustive subset enumeration over all 2^K combinations to guarantee global utility optimality over the retrieved candidate pool under budget B.',
  },
];

export const WorkspacePage: React.FC<WorkspacePageProps> = ({
  settings,
  onQueryExecuted,
  pendingQuery,
  onClearPendingQuery,
}) => {
  const [mode, setMode] = useState<RAGMode>('GREEDY_AEOS');
  const [input, setInput] = useState('');
  const [isRunning, setIsRunning] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content:
        'Ask a question about your indexed documents. Select STANDARD_RAG, BUDGET_MATCHED, GREEDY_AEOS, or EXACT_AEOS above to compare evidence selection and word reduction in the right panel.',
      timestamp: 'Ready',
    },
  ]);
  const [activeResponse, setActiveResponse] = useState<QueryResponse | null>(null);
  const [activeQuestion, setActiveQuestion] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length]);

  const executeQuestion = async (questionText: string, selectedMode: RAGMode) => {
    const trimmed = questionText.trim();
    if (!trimmed || isRunning) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: trimmed,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      mode: selectedMode,
    };

    setMessages((prev) => [...prev, userMsg]);
    setActiveQuestion(trimmed);
    setIsRunning(true);

    const response = await aeroApi.runQuery(trimmed, selectedMode, settings);
    const assistantMsg: ChatMessage = {
      id: `a-${Date.now()}`,
      role: 'assistant',
      content: response.answer,
      timestamp: response.timestamp,
      mode: selectedMode,
      response,
    };

    setMessages((prev) => [...prev, assistantMsg]);
    setActiveResponse(response);
    onQueryExecuted(response);
    setIsRunning(false);
  };

  useEffect(() => {
    if (pendingQuery) {
      setMode(pendingQuery.mode);
      void executeQuestion(pendingQuery.question, pendingQuery.mode);
      onClearPendingQuery?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingQuery]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isRunning) return;
    setInput('');
    await executeQuestion(trimmed, mode);
  };

  const activeModeInfo = MODES.find((m) => m.id === mode) ?? MODES[2];

  const renderStatusBadge = (chunk: EvidenceChunk) => {
    if (chunk.selected) {
      return (
        <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 shrink-0">
          <CheckCircle2 className="h-3 w-3" />
          Selected
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full bg-rose-500/10 text-rose-400 border border-rose-500/25 shrink-0">
        <XCircle className="h-3 w-3" />
        {chunk.status === 'rejected_non_positive_utility' ? 'Pruned (Redundant)' : 'Pruned (Budget)'}
      </span>
    );
  };

  return (
    <div className="h-full min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* Central Chat Interface */}
      <div className="flex-1 min-h-0 flex flex-col min-w-0 lg:border-r border-slate-800/80">
        {/* Top Mode Selector Bar */}
        <header className="px-5 py-3 border-b border-slate-800/80 bg-[#090F1E]/70 space-y-1.5 shrink-0">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-blue-400" />
              <h1 className="text-sm font-semibold text-slate-100">AI Workspace</h1>
            </div>

            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
              <label htmlFor="mode-select" className="text-xs text-slate-400">
                Selection Mode:
              </label>
              <select
                id="mode-select"
                value={mode}
                onChange={(e) => setMode(e.target.value as RAGMode)}
                className="bg-[#0D1528] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-blue-300 focus:outline-none focus:border-blue-500 cursor-pointer"
              >
                {MODES.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <p className="text-[11px] text-slate-400 leading-snug">
            <span className="font-mono text-blue-400/90 mr-1.5">{activeModeInfo.label}:</span>
            {activeModeInfo.description}
          </p>
        </header>

        {/* Prominent Question & Answer Section (bounded height so chat history stays scrollable) */}
        <section className="px-5 py-3 border-b border-slate-800/80 bg-[#0B1222] shrink-0 max-h-48 sm:max-h-56 overflow-y-auto">
          <div className="max-w-3xl mx-auto rounded-xl bg-[#0D1528] border border-slate-800/90 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Active Question &amp; Answer
              </span>
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-blue-500/10 text-blue-300 border border-blue-500/25">
                  {activeResponse ? activeResponse.mode : mode}
                </span>
                {activeResponse?.isMock && (
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                    Mock UI (No LLM)
                  </span>
                )}
                {isRunning ? (
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
                    Generating...
                  </span>
                ) : activeResponse ? (
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    Answered · {activeResponse.latencyMs} ms
                  </span>
                ) : (
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700">
                    Awaiting Query
                  </span>
                )}
              </div>
            </div>

            {activeQuestion || activeResponse ? (
              <div className="space-y-2.5">
                <div>
                  <div className="text-[11px] text-slate-400 mb-0.5">Question</div>
                  <p className="text-sm font-medium text-slate-100">
                    {activeResponse ? activeResponse.question : activeQuestion}
                  </p>
                </div>
                <div className="pt-2 border-t border-slate-800/70">
                  <div className="text-[11px] text-slate-400 mb-0.5">AERO Answer</div>
                  <p className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
                    {isRunning && (!activeResponse || activeResponse.question !== activeQuestion)
                      ? 'Retrieving candidate chunks and running selection...'
                      : activeResponse?.answer}
                  </p>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Submit a question below to view the full question, AERO&apos;s grounded answer, status, and active retrieval mode here.
              </p>
            )}
          </div>
        </section>

        {/* Messages */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                onClick={() => {
                  if (msg.response) {
                    setActiveResponse(msg.response);
                    setActiveQuestion(msg.response.question);
                  }
                }}
                className={`max-w-2xl rounded-xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === 'user'
                    ? 'bg-blue-600 text-white'
                    : `bg-[#0D1528] border border-slate-800/90 text-slate-200 ${
                        msg.response ? 'cursor-pointer hover:border-blue-500/40' : ''
                      }`
                }`}
              >
                <div className="flex items-center justify-between gap-4 mb-1 text-[11px] opacity-75">
                  <span className="font-medium">
                    {msg.role === 'user' ? 'You' : `AERO (${msg.mode ?? 'System'})`}
                  </span>
                  <span>{msg.timestamp}</span>
                </div>
                <p className="whitespace-pre-wrap">{msg.content}</p>
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Bar */}
        <form
          onSubmit={handleSend}
          className="p-4 border-t border-slate-800/80 bg-[#090F1E]/70 shrink-0"
        >
          <div className="flex items-center gap-2.5 max-w-3xl mx-auto">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask a question across your indexed PDF & TXT documents..."
              className="flex-1 bg-[#0D1528] border border-slate-700/80 rounded-xl px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-blue-500"
            />
            <button
              type="submit"
              disabled={!input.trim() || isRunning}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed text-sm font-medium text-white transition-colors cursor-pointer"
            >
              <Send className="h-4 w-4" />
              Send
            </button>
          </div>
        </form>
      </div>

      {/* Right Evidence Panel */}
      <aside className="w-full lg:w-[420px] xl:w-[460px] h-[42vh] lg:h-full min-h-0 shrink-0 border-t lg:border-t-0 border-slate-800/80 bg-[#080E1C] flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800/80 shrink-0 space-y-2">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Evidence &amp; Budget Panel</h2>
              <p className="text-[11px] text-slate-400">
                {activeResponse
                  ? `${activeResponse.mode} · Showing ${activeResponse.evidence.length} of ${activeResponse.evidence.length} candidates`
                  : 'Submit a query to inspect retrieved evidence'}
              </p>
            </div>
          </div>

          {/* Typographic AEOS Objective Formula */}
          <div className="rounded-lg bg-[#0D1528] border border-slate-800/90 px-3 py-2 text-xs text-slate-200 font-serif tracking-wide">
            <span className="italic">U</span>(
            <span className="italic">S</span>) = ∑<sub>i∈S</sub>{' '}
            <span className="italic">r</span>
            <sub>i</sub> − λ ∑<sub>i&lt;j∈S</sub> max(0, cos(
            <span className="italic">e</span>
            <sub>i</sub>, <span className="italic">e</span>
            <sub>j</sub>))
            <span className="text-[11px] text-slate-400 font-sans ml-2">
              (s.t. ∑ cost<sub>i</sub> ≤ B)
            </span>
          </div>
        </div>

        {activeResponse ? (
          <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4">
            {/* Word Reduction Metrics */}
            <div className="grid grid-cols-3 gap-2.5">
              <div className="rounded-lg bg-[#0D1528] border border-slate-800/80 p-3">
                <div className="text-[11px] text-slate-400">Input Words</div>
                <div className="text-lg font-mono font-semibold text-slate-100 mt-0.5">
                  {activeResponse.inputWordCount}
                </div>
              </div>
              <div className="rounded-lg bg-[#0D1528] border border-slate-800/80 p-3">
                <div className="text-[11px] text-slate-400">Selected Words</div>
                <div className="text-lg font-mono font-semibold text-blue-400 mt-0.5">
                  {activeResponse.selectedWordCount}
                </div>
              </div>
              <div className="rounded-lg bg-[#0D1528] border border-slate-800/80 p-3">
                <div className="text-[11px] text-slate-400">Reduction</div>
                <div className="text-lg font-mono font-semibold text-emerald-400 mt-0.5">
                  {activeResponse.reductionPercentage.toFixed(1)}%
                </div>
              </div>
            </div>

            {/* All K Candidate Cards */}
            <div className="space-y-3 pb-2">
              {activeResponse.evidence.map((chunk, idx) => (
                <div
                  key={chunk.id}
                  className={`rounded-xl p-3.5 border transition-colors ${
                    chunk.selected
                      ? 'bg-[#0D1528] border-blue-500/30'
                      : 'bg-[#0A101F] border-slate-800/70 opacity-80'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2 mb-2">
                    <div className="flex items-start gap-1.5 min-w-0">
                      <FileText className="h-3.5 w-3.5 text-blue-400 shrink-0 mt-0.5" />
                      <div className="text-xs font-medium text-slate-200 break-words leading-snug">
                        <span className="font-mono text-blue-300 mr-1">[{idx + 1}]</span>
                        <span>{chunk.source}</span>
                        <span className="text-[11px] font-mono text-slate-400 ml-1.5">
                          {chunk.page !== undefined ? `(p. ${chunk.page}) · #${chunk.id}` : `#${chunk.id}`}
                        </span>
                      </div>
                    </div>
                    {renderStatusBadge(chunk)}
                  </div>

                  <p className="text-xs text-slate-300 leading-relaxed mb-2.5">{chunk.text}</p>

                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 pt-2 border-t border-slate-800/70">
                    <span>rel: {chunk.relevance.toFixed(3)}</span>
                    <span>red: {chunk.redundancy.toFixed(3)}</span>
                    <span>util: {chunk.utility.toFixed(3)}</span>
                    <span>{chunk.wordCount}w</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="flex-1 flex items-center justify-center p-6 text-center text-xs text-slate-500">
            No query executed yet. Ask a question in the chat to inspect all K retrieved candidates, full source filenames, page provenance, scores, and AEOS selection decisions.
          </div>
        )}
      </aside>
    </div>
  );
};
