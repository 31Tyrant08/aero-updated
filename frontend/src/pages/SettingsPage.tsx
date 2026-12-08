import React, { useState } from 'react';
import { Save } from 'lucide-react';
import { AeroSettings } from '../types/aero';

interface SettingsPageProps {
  settings: AeroSettings;
  onSave: (next: AeroSettings) => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ settings, onSave }) => {
  const [draft, setDraft] = useState<AeroSettings>(settings);
  const [saved, setSaved] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave(draft);
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  return (
    <div className="p-6 lg:p-8 space-y-6 max-w-3xl mx-auto">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Pipeline & LLM Settings</h1>
        <p className="text-sm text-slate-400 mt-1">
          Configure retrieval pool size, AEOS budget, redundancy penalty, and local Ollama parameters.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-xl bg-[#0D1528] border border-slate-800/80 p-6 space-y-5"
      >
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Top-K Candidates
            </label>
            <input
              type="number"
              min={1}
              max={20}
              value={draft.topK}
              onChange={(e) => setDraft({ ...draft, topK: Number(e.target.value) })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Word Budget (B)
            </label>
            <input
              type="number"
              min={40}
              max={1000}
              step={10}
              value={draft.maxWords}
              onChange={(e) => setDraft({ ...draft, maxWords: Number(e.target.value) })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Redundancy Weight (λ)
            </label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={draft.redundancyWeight}
              onChange={(e) => setDraft({ ...draft, redundancyWeight: Number(e.target.value) })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-slate-800/80">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              LLM Provider
            </label>
            <select
              value={draft.llmProvider}
              onChange={(e) =>
                setDraft({ ...draft, llmProvider: e.target.value as 'openai' | 'extractive' })
              }
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-blue-500"
            >
              <option value="openai">openai (Local Ollama Compatible)</option>
              <option value="extractive">extractive (Deterministic Fallback)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              LLM Model
            </label>
            <input
              type="text"
              value={draft.llmModel}
              onChange={(e) => setDraft({ ...draft, llmModel: e.target.value })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm font-mono text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Ollama Base URL
            </label>
            <input
              type="text"
              value={draft.ollamaBaseUrl}
              onChange={(e) => setDraft({ ...draft, ollamaBaseUrl: e.target.value })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm font-mono text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Embedding Model
            </label>
            <input
              type="text"
              value={draft.embeddingModel}
              onChange={(e) => setDraft({ ...draft, embeddingModel: e.target.value })}
              className="w-full bg-[#090F1E] border border-slate-700 rounded-lg px-3 py-2 text-sm font-mono text-slate-100 focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        <div className="flex items-center justify-between pt-3 border-t border-slate-800/80">
          <span className="text-xs text-emerald-400">
            {saved ? 'Settings saved locally.' : ''}
          </span>
          <button
            type="submit"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-medium text-white transition-colors cursor-pointer"
          >
            <Save className="h-4 w-4" />
            Save Settings
          </button>
        </div>
      </form>
    </div>
  );
};
