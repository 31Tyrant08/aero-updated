import React, { useMemo, useState } from 'react';
import { FileSearch, Filter } from 'lucide-react';
import { MOCK_EVIDENCE_POOL } from '../data/mockData';

export const EvidenceExplorerPage: React.FC = () => {
  const [sourceFilter, setSourceFilter] = useState<string>('ALL');
  const [onlySelected, setOnlySelected] = useState(false);

  const sources = useMemo(
    () => ['ALL', ...Array.from(new Set(MOCK_EVIDENCE_POOL.map((c) => c.source)))],
    [],
  );

  const filtered = useMemo(
    () =>
      MOCK_EVIDENCE_POOL.filter((c) => {
        if (sourceFilter !== 'ALL' && c.source !== sourceFilter) return false;
        if (onlySelected && !c.selected) return false;
        return true;
      }),
    [sourceFilter, onlySelected],
  );

  return (
    <div className="p-6 lg:p-8 space-y-6 max-w-6xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">Evidence Explorer</h1>
          <p className="text-sm text-slate-400 mt-1">
            Inspect chunk-level relevance, pairwise redundancy, and marginal utility scores.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 bg-[#0D1528] border border-slate-800 rounded-lg px-3 py-1.5">
            <Filter className="h-3.5 w-3.5 text-slate-400" />
            <select
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value)}
              className="bg-transparent text-xs text-slate-200 focus:outline-none cursor-pointer"
            >
              {sources.map((s) => (
                <option key={s} value={s} className="bg-[#0D1528]">
                  {s === 'ALL' ? 'All Sources' : s}
                </option>
              ))}
            </select>
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-slate-300 bg-[#0D1528] border border-slate-800 rounded-lg px-3 py-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={onlySelected}
              onChange={(e) => setOnlySelected(e.target.checked)}
              className="accent-blue-500"
            />
            Selected only
          </label>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4">
        {filtered.map((chunk) => (
          <div
            key={chunk.id}
            className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-5 space-y-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
                <FileSearch className="h-4 w-4 text-blue-400" />
                <span>Chunk #{chunk.id}</span>
                <span className="text-slate-500">·</span>
                <span className="text-blue-300">{chunk.source}</span>
                {chunk.page !== undefined && (
                  <span className="text-xs font-mono text-slate-400">(p. {chunk.page})</span>
                )}
              </div>
              <span
                className={`text-xs font-mono px-2.5 py-0.5 rounded-full border ${
                  chunk.selected
                    ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                    : 'bg-rose-500/10 text-rose-400 border-rose-500/25'
                }`}
              >
                {chunk.status}
              </span>
            </div>

            <p className="text-sm text-slate-300 leading-relaxed">{chunk.text}</p>

            <div className="flex flex-wrap items-center gap-6 pt-2 border-t border-slate-800/70 text-xs font-mono text-slate-400">
              <span>Relevance: <strong className="text-slate-200">{chunk.relevance.toFixed(3)}</strong></span>
              <span>Redundancy: <strong className="text-slate-200">{chunk.redundancy.toFixed(3)}</strong></span>
              <span>Marginal Utility: <strong className="text-blue-400">{chunk.utility.toFixed(3)}</strong></span>
              <span>Word Cost: <strong className="text-slate-200">{chunk.wordCount}</strong></span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
