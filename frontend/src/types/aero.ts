export type NavPage = 'dashboard' | 'workspace' | 'documents' | 'evidence' | 'settings';

export type RAGMode = 'STANDARD_RAG' | 'BUDGET_MATCHED' | 'GREEDY_AEOS' | 'EXACT_AEOS';

export type SelectionStatus =
  | 'selected'
  | 'rejected_word_budget'
  | 'rejected_non_positive_utility'
  | 'selected_standard_rag';

export interface EvidenceChunk {
  id: number;
  source: string;
  page?: number;
  text: string;
  wordCount: number;
  relevance: number;
  redundancy: number;
  utility: number;
  selected: boolean;
  status: SelectionStatus;
}

export interface QueryResponse {
  id: string;
  question: string;
  answer: string;
  mode: RAGMode;
  inputWordCount: number;
  selectedWordCount: number;
  reductionPercentage: number;
  latencyMs: number;
  timestamp: string;
  evidence: EvidenceChunk[];
  isMock?: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  mode?: RAGMode;
  response?: QueryResponse;
}

export type DocumentStatus = 'Indexed' | 'Processing' | 'Skipped (Encrypted)' | 'Skipped (Blank)';

export interface DocumentRecord {
  id: string;
  filename: string;
  type: 'PDF' | 'TXT';
  pages?: number;
  chunks: number;
  sizeLabel: string;
  uploadedAt: string;
  status: DocumentStatus;
}

export interface AeroSettings {
  topK: number;
  maxWords: number;
  redundancyWeight: number;
  llmProvider: 'openai' | 'extractive';
  llmModel: string;
  ollamaBaseUrl: string;
  embeddingModel: string;
}

export interface RecentQueryActivity {
  id: string;
  question: string;
  mode: RAGMode;
  reductionPercentage: number;
  selectedSources: number;
  latencyMs: number;
  timestamp: string;
}
