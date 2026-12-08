import React, { useState } from 'react';
import { Sidebar } from './components/Sidebar';
import {
  INITIAL_DOCUMENTS,
  INITIAL_RECENT_QUERIES,
  INITIAL_SETTINGS,
} from './data/mockData';
import { DashboardPage } from './pages/DashboardPage';
import { DocumentsPage } from './pages/DocumentsPage';
import { EvidenceExplorerPage } from './pages/EvidenceExplorerPage';
import { SettingsPage } from './pages/SettingsPage';
import { WorkspacePage } from './pages/WorkspacePage';
import {
  AeroSettings,
  DocumentRecord,
  NavPage,
  QueryResponse,
  RAGMode,
  RecentQueryActivity,
} from './types/aero';

export const App: React.FC = () => {
  const [activePage, setActivePage] = useState<NavPage>('dashboard');
  const [documents, setDocuments] = useState<DocumentRecord[]>(INITIAL_DOCUMENTS);
  const [recentQueries, setRecentQueries] = useState<RecentQueryActivity[]>(
    INITIAL_RECENT_QUERIES,
  );
  const [settings, setSettings] = useState<AeroSettings>(INITIAL_SETTINGS);
  const [pendingQuery, setPendingQuery] = useState<{ question: string; mode: RAGMode } | null>(
    null,
  );

  const handleQueryExecuted = (response: QueryResponse) => {
    const selectedSources = new Set(
      response.evidence.filter((c) => c.selected).map((c) => c.source),
    ).size;

    const activity: RecentQueryActivity = {
      id: response.id,
      question: response.question,
      mode: response.mode,
      reductionPercentage: response.reductionPercentage,
      selectedSources,
      latencyMs: response.latencyMs,
      timestamp: response.timestamp,
    };
    setRecentQueries((prev) => [activity, ...prev.slice(0, 9)]);
  };

  const handleOpenActivityInWorkspace = (question: string, mode: RAGMode) => {
    setPendingQuery({ question, mode });
    setActivePage('workspace');
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex bg-[#060B17] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        indexedDocsCount={documents.filter((d) => d.status === 'Indexed').length}
        modelName={settings.llmModel}
      />

      <main
        className={`flex-1 min-h-0 ${
          activePage === 'workspace' ? 'overflow-hidden flex flex-col' : 'overflow-y-auto'
        }`}
      >
        {activePage === 'dashboard' && (
          <DashboardPage
            documents={documents}
            recentQueries={recentQueries}
            settings={settings}
            onNavigate={setActivePage}
            onOpenActivityInWorkspace={handleOpenActivityInWorkspace}
          />
        )}
        {activePage === 'workspace' && (
          <WorkspacePage
            settings={settings}
            onQueryExecuted={handleQueryExecuted}
            pendingQuery={pendingQuery}
            onClearPendingQuery={() => setPendingQuery(null)}
          />
        )}
        {activePage === 'documents' && (
          <DocumentsPage
            documents={documents}
            onAddDocuments={(newDocs) => setDocuments((prev) => [...newDocs, ...prev])}
            onRemoveDocument={(id) =>
              setDocuments((prev) => prev.filter((doc) => doc.id !== id))
            }
          />
        )}
        {activePage === 'evidence' && <EvidenceExplorerPage />}
        {activePage === 'settings' && (
          <SettingsPage settings={settings} onSave={setSettings} />
        )}
      </main>
    </div>
  );
};

export default App;
