import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { aeroApi } from '../services/aeroApi';
import { DocumentRecord } from '../types/aero';

interface DocumentsPageProps {
  documents: DocumentRecord[];
  onAddDocuments: (newDocs: DocumentRecord[]) => void;
  onRemoveDocument: (id: string) => void;
}

export const DocumentsPage: React.FC<DocumentsPageProps> = ({
  documents,
  onAddDocuments,
  onRemoveDocument,
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const accepted: DocumentRecord[] = [];
    const rejected: string[] = [];

    Array.from(fileList).forEach((file) => {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.pdf') || lower.endsWith('.txt')) {
        accepted.push(aeroApi.createDocumentRecord(file));
      } else {
        rejected.push(file.name);
      }
    });

    if (accepted.length > 0) {
      onAddDocuments(accepted);
    }
    if (rejected.length > 0) {
      setNotice(`Skipped unsupported file(s): ${rejected.join(', ')}. Only .pdf and .txt are supported.`);
    } else if (accepted.length > 0) {
      setNotice(`Added ${accepted.length} document(s) to local mock corpus.`);
    }
  };

  return (
    <div className="p-6 lg:p-8 space-y-6 max-w-6xl mx-auto">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Document Corpus</h1>
        <p className="text-sm text-slate-400 mt-1">
          Manage UTF-8 TXT and PDF sources for FAISS indexing (mock state until FastAPI is connected).
        </p>
      </div>

      {/* Drag & Drop Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors cursor-pointer ${
          isDragging
            ? 'border-blue-400 bg-blue-500/10'
            : 'border-slate-700/80 bg-[#0D1528]/60 hover:border-blue-500/50 hover:bg-[#0D1528]'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.txt"
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />
        <UploadCloud className="h-10 w-10 text-blue-400 mx-auto mb-3" />
        <div className="text-sm font-medium text-slate-200">
          Drag and drop PDF or TXT files here, or click to browse
        </div>
        <div className="text-xs text-slate-500 mt-1">
          Page-level provenance preserved as filename.pdf (p. N) · Scanned PDFs without text layer are skipped
        </div>
      </div>

      {notice && (
        <div className="rounded-lg bg-blue-500/10 border border-blue-500/30 px-4 py-2.5 text-xs text-blue-300 flex items-center justify-between">
          <span>{notice}</span>
          <button
            type="button"
            onClick={() => setNotice(null)}
            className="text-blue-400 hover:text-blue-200 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Document Table */}
      <div className="rounded-xl bg-[#0D1528] border border-slate-800/80 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800/80 text-[11px] uppercase tracking-wider text-slate-400 bg-[#090F1E]/60">
                <th className="py-3 px-4">Filename</th>
                <th className="py-3 px-4">Type</th>
                <th className="py-3 px-4">Pages / Chunks</th>
                <th className="py-3 px-4">Size</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 text-sm">
              {documents.map((doc) => (
                <tr key={doc.id} className="hover:bg-slate-800/20">
                  <td className="py-3 px-4 font-medium text-slate-200 flex items-center gap-2.5">
                    <FileText className="h-4 w-4 text-blue-400 shrink-0" />
                    <span>{doc.filename}</span>
                  </td>
                  <td className="py-3 px-4">
                    <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                      {doc.type}
                    </span>
                  </td>
                  <td className="py-3 px-4 text-xs font-mono text-slate-400">
                    {doc.pages ? `${doc.pages}p / ` : ''}
                    {doc.chunks} chunks
                  </td>
                  <td className="py-3 px-4 text-xs text-slate-400">{doc.sizeLabel}</td>
                  <td className="py-3 px-4">
                    {doc.status === 'Indexed' ? (
                      <span className="inline-flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/25 px-2 py-0.5 rounded-full">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {doc.status}
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 text-xs text-amber-400 bg-amber-500/10 border border-amber-500/25 px-2 py-0.5 rounded-full">
                        <AlertTriangle className="h-3.5 w-3.5" />
                        {doc.status}
                      </span>
                    )}
                  </td>
                  <td className="py-3 px-4 text-right">
                    <button
                      type="button"
                      onClick={() => onRemoveDocument(doc.id)}
                      className="text-slate-500 hover:text-rose-400 p-1 rounded transition-colors cursor-pointer"
                      title="Remove from list"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
