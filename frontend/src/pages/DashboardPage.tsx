import React from 'react';
import {
  ArrowRight,
  Clock,
  Cpu,
  Database,
  FileText,
  Layers,
  Sparkles,
} from 'lucide-react';
import {
  AeroSettings,
  DocumentRecord,
  NavPage,
  RAGMode,
  RecentQueryActivity,
} from '../types/aero';

interface DashboardPageProps {
  documents: DocumentRecord[];
  recentQueries: RecentQueryActivity[];
  settings: AeroSettings;
  onNavigate: (page: NavPage) => void;
  onOpenActivityInWorkspace: (question: string, mode: RAGMode) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  documents,
  recentQueries,
  settings,
  onNavigate,
  onOpenActivityInWorkspace,
}) => {
  const indexedDocs = documents.filter((d) => d.status === 'Indexed');
  const totalChunks = indexedDocs.reduce((sum, d) => sum + d.chunks, 0);

  return (
    <div className="p-6 lg:p-8 space-y-6 max-w-6xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">System Overview</h1>
          <p className="text-sm text-slate-400 mt-1">
            Adaptive Evidence Retrieval &amp; Optimization status, corpus metrics, and recent activity.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('workspace')}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-medium text-white transition-colors cursor-pointer self-start"
        >
          <Sparkles className="h-4 w-4" />
          Open AI Workspace
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Indexed Documents</span>
            <FileText className="h-4 w-4 text-blue-400" />
          </div>
          <div className="text-2xl font-semibold text-slate-100 mt-2">{indexedDocs.length}</div>
          <div className="text-xs text-slate-500 mt-1">
            {documents.length - indexedDocs.length} skipped / inactive
          </div>
        </div>

        <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Total Chunks (FAISS)</span>
            <Layers className="h-4 w-4 text-blue-400" />
          </div>
          <div className="text-2xl font-semibold text-slate-100 mt-2">{totalChunks}</div>
          <div className="text-xs text-slate-500 mt-1">80-word window / 20-word overlap</div>
        </div>

        <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Active LLM &amp; Embedder</span>
            <Cpu className="h-4 w-4 text-blue-400" />
          </div>
          <div
            className="text-xs sm:text-[13px] font-mono font-semibold text-slate-100 mt-2 break-all leading-snug"
            title={settings.llmModel}
          >
            {settings.llmModel}
          </div>
          <div className="text-xs text-slate-500 mt-1">{settings.embeddingModel}</div>
        </div>

        <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>System Status</span>
            <Database className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="flex items-center gap-2 mt-2">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
            <span className="text-lg font-semibold text-slate-100">Ready (Local Mock)</span>
          </div>
          <div className="text-xs text-slate-500 mt-1">
            B={settings.maxWords}w · top_k={settings.topK} · λ={settings.redundancyWeight}
          </div>
        </div>
      </div>

      {/* Recent Query Activity */}
      <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800/80 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-100">Recent Query Activity</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Click any query row to open and inspect it in AI Workspace
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('evidence')}
            className="text-xs text-blue-400 hover:text-blue-300 font-medium cursor-pointer"
          >
            Inspect Evidence Pool →
          </button>
        </div>

        <div className="divide-y divide-slate-800/60">
          {recentQueries.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onOpenActivityInWorkspace(item.question, item.mode)}
              className="w-full text-left px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 hover:bg-slate-800/35 transition-colors cursor-pointer"
            >
              <div className="min-w-0">
                <div className="text-sm text-slate-200 font-medium truncate">{item.question}</div>
                <div className="flex items-center gap-3 mt-1 text-xs text-slate-500">
                  <span className="font-mono text-blue-400 bg-blue-500/10 border border-blue-500/20 px-1.5 py-0.5 rounded">
                    {item.mode}
                  </span>
                  <span>{item.selectedSources} sources selected</span>
                  <span className="inline-flex items-center gap-1">
                    <Clock className="h-3 w-3" />
                    {item.timestamp}
                  </span>
                </div>
              </div>
              <div className="flex items-center gap-4 shrink-0 text-xs">
                <div className="text-right">
                  <div className="text-emerald-400 font-mono font-medium">
                    -{item.reductionPercentage.toFixed(1)}% words
                  </div>
                  <div className="text-slate-500 font-mono">{item.latencyMs} ms</div>
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
