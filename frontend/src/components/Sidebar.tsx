import React from 'react';
import {
  Activity,
  Cpu,
  FileSearch,
  Files,
  LayoutDashboard,
  MessageSquareText,
  Settings as SettingsIcon,
  ShieldCheck,
} from 'lucide-react';
import { NavPage } from '../types/aero';

interface SidebarProps {
  activePage: NavPage;
  onNavigate: (page: NavPage) => void;
  indexedDocsCount: number;
  modelName: string;
}

const NAV_ITEMS: { id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'workspace', label: 'AI Workspace', icon: MessageSquareText },
  { id: 'documents', label: 'Documents', icon: Files },
  { id: 'evidence', label: 'Evidence Explorer', icon: FileSearch },
  { id: 'settings', label: 'Settings', icon: SettingsIcon },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onNavigate,
  indexedDocsCount,
  modelName,
}) => {
  return (
    <aside className="w-64 shrink-0 border-r border-slate-800/80 bg-[#090F1E] flex flex-col justify-between">
      <div>
        <div className="px-5 py-5 border-b border-slate-800/80 flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center text-blue-400">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-wide text-slate-100">AERO</div>
            <div className="text-[11px] text-slate-400">Enterprise RAG Suite</div>
          </div>
        </div>

        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-blue-600/15 text-blue-400 border border-blue-500/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4" />
                  {item.label}
                </span>
                {item.id === 'documents' && (
                  <span className="text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                    {indexedDocsCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="p-4 border-t border-slate-800/80 space-y-2.5">
        <div className="rounded-lg bg-[#0D1528] border border-slate-800/80 p-3">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
            <span className="flex items-center gap-1.5">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              Engine Mode
            </span>
            <span className="text-emerald-400 font-medium">Mock UI</span>
          </div>
          <div className="text-[11px] font-mono text-slate-300 truncate" title={modelName}>
            {modelName}
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-500 px-1">
          <ShieldCheck className="h-3.5 w-3.5 text-blue-400/80 shrink-0" />
          <span>Zero gold-label leakage</span>
        </div>
      </div>
    </aside>
  );
};
