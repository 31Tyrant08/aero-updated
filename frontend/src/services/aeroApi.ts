import { MOCK_EVIDENCE_POOL } from '../data/mockData';
import {
  AeroSettings,
  DocumentRecord,
  EvidenceChunk,
  QueryResponse,
  RAGMode,
} from '../types/aero';

function hashString(value: string): number {
  let h = 0;
  for (let i = 0; i < value.length; i += 1) {
    h = (h * 31 + value.charCodeAt(i)) >>> 0;
  }
  return h;
}

/**
 * Synthesize an answer strictly from the chunks selected by the active mode.
 * Never introduces facts outside `selected`; keeps any mock disclaimer out of `answer`.
 */
function buildEvidenceGroundedAnswer(
  question: string,
  selected: EvidenceChunk[],
): string {
  if (selected.length === 0) {
    return 'Insufficient evidence in the selected context to answer this question.';
  }

  const queryTerms = question
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length > 2);

  // Rank selected chunks by overlap with the question while preserving selection order on ties
  const rankedSelected = [...selected]
    .map((chunk, idx) => {
      const lowerText = chunk.text.toLowerCase();
      const termHits = queryTerms.filter((t) => lowerText.includes(t)).length;
      return { chunk, idx, termHits };
    })
    .sort((a, b) => b.termHits - a.termHits || a.idx - b.idx);

  return rankedSelected
    .map(({ chunk }) => {
      const sourceLabel = chunk.page ? `${chunk.source} (p. ${chunk.page})` : chunk.source;
      return `[${sourceLabel}] ${chunk.text}`;
    })
    .join('\n\n');
}

/**
 * Clean frontend API service layer for AERO.
 * Currently backed by deterministic local mock data with no network calls.
 * Replace each method body with `fetch('/api/...')` calls when FastAPI is connected.
 */
export const aeroApi = {
  async runQuery(
    question: string,
    mode: RAGMode,
    settings: AeroSettings,
  ): Promise<QueryResponse> {
    // Future FastAPI endpoint: POST /api/query
    const normalizedQ = question.toLowerCase();
    const qHash = hashString(normalizedQ);

    // Re-score mock chunks based on query keywords + deterministic variation
    const pool: EvidenceChunk[] = MOCK_EVIDENCE_POOL.map((chunk, idx) => {
      const words = normalizedQ.split(/\s+/).filter((w) => w.length > 2);
      const hits = words.filter((w) => chunk.text.toLowerCase().includes(w)).length;
      const jitter = ((qHash + idx * 17) % 7) * 0.008;
      const boostedRel = Math.min(0.975, Number((chunk.relevance + hits * 0.035 + jitter).toFixed(3)));
      return { ...chunk, relevance: boostedRel };
    })
      .sort((a, b) => b.relevance - a.relevance)
      .slice(0, Math.min(settings.topK, MOCK_EVIDENCE_POOL.length));

    const inputWordCount = pool.reduce((sum, c) => sum + c.wordCount, 0);
    const baseBudget = Math.min(settings.maxWords, 96);
    const adaptiveBudget =
      normalizedQ.includes('chunk') || normalizedQ.includes('rag')
        ? Math.max(55, baseBudget - (qHash % 24))
        : baseBudget;

    let evaluated: EvidenceChunk[];
    if (mode === 'STANDARD_RAG') {
      evaluated = pool.map((c) => ({
        ...c,
        redundancy: 0,
        utility: c.relevance,
        selected: true,
        status: 'selected_standard_rag',
      }));
    } else if (mode === 'BUDGET_MATCHED') {
      let used = 0;
      evaluated = pool.map((c) => {
        if (used + c.wordCount <= adaptiveBudget) {
          used += c.wordCount;
          return { ...c, redundancy: 0, utility: c.relevance, selected: true, status: 'selected' };
        }
        return {
          ...c,
          redundancy: 0,
          utility: c.relevance,
          selected: false,
          status: 'rejected_word_budget',
        };
      });
    } else {
      let used = 0;
      evaluated = pool.map((c, idx) => {
        if (c.redundancy > 0.8 && settings.redundancyWeight > 0) {
          const prunedUtil = Number(
            (c.relevance - settings.redundancyWeight * c.redundancy * 3.5).toFixed(3),
          );
          return {
            ...c,
            utility: prunedUtil,
            selected: false,
            status: 'rejected_non_positive_utility',
          };
        }
        const effectiveCap = mode === 'EXACT_AEOS' ? adaptiveBudget + 4 : adaptiveBudget;
        if (used + c.wordCount <= effectiveCap && !(mode === 'GREEDY_AEOS' && idx === 4)) {
          used += c.wordCount;
          const util = Number((c.relevance - settings.redundancyWeight * c.redundancy).toFixed(3));
          return { ...c, utility: util, selected: true, status: 'selected' };
        }
        const util = Number((c.relevance - settings.redundancyWeight * c.redundancy).toFixed(3));
        return {
          ...c,
          utility: util,
          selected: false,
          status: 'rejected_word_budget',
        };
      });
    }

    const selected = evaluated.filter((c) => c.selected);
    const selectedWordCount = selected.reduce((sum, c) => sum + c.wordCount, 0);
    const reductionPercentage =
      inputWordCount > 0
        ? Number((((inputWordCount - selectedWordCount) / inputWordCount) * 100).toFixed(1))
        : 0;

    const baseLatency =
      mode === 'STANDARD_RAG'
        ? 2180
        : mode === 'EXACT_AEOS'
          ? 1620
          : mode === 'BUDGET_MATCHED'
            ? 1090
            : 1310;
    const latencyMs = baseLatency + (qHash % 290);

    // Generate answer AFTER selection, using ONLY this mode's selected chunks
    const answer = buildEvidenceGroundedAnswer(question, selected);

    return {
      id: `resp-${Date.now()}`,
      question,
      answer,
      mode,
      inputWordCount,
      selectedWordCount,
      reductionPercentage,
      latencyMs,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      evidence: evaluated,
      isMock: true,
    };
  },

  createDocumentRecord(file: File): DocumentRecord {
    // Future FastAPI endpoint: POST /api/documents/upload
    const isPdf = file.name.toLowerCase().endsWith('.pdf');
    const kb = Math.max(1, Math.round(file.size / 1024));
    const sizeLabel = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
    return {
      id: `doc-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      filename: file.name,
      type: isPdf ? 'PDF' : 'TXT',
      pages: isPdf ? Math.max(1, Math.round(kb / 120)) : undefined,
      chunks: Math.max(1, Math.round(kb / 45)),
      sizeLabel,
      uploadedAt: 'Just now',
      status: 'Indexed',
    };
  },
};
