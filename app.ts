import type { Result, TypeScriptAnswer, TypeScriptSources } from './app.contract.d.ts';

export const grants = [
  'device.microphone purpose.microphone',
  'device.speech-recognition purpose.transcribe',
  'net.fetch https:',
  'net.fetch http:',
].join('\n');

type SummaryReply = Result<'summarize_note'>;
type AskReply = Result<'ask_my_notes'>;

type ChatResponse = {
  choices?: Array<{
    message?: {
      content?: string | null;
    };
  }>;
};

function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  return trimmed || 'https://generativelanguage.googleapis.com/v1beta/openai';
}

function isLocalOllama(baseUrl: string): boolean {
  const lower = baseUrl.toLowerCase();
  return lower.includes('localhost') || lower.includes('127.0.0.1') || lower.includes('10.0.2.2');
}

function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim().replace(/^[-*•\d.)\s]+/, '').trim())
    .filter((s) => s.length > 2);
}

function mockSummarize(title: string, content: string, tags: string, reason: string): SummaryReply {
  const sentences = splitSentences(content);
  const tldr =
    sentences.length > 0
      ? sentences.slice(0, 2).join(' ')
      : title.trim()
        ? `Note "${title.trim()}" has no body details yet.`
        : 'Empty note — add content to generate a detailed summary.';

  const actionPattern =
    /\b(todo|action|need to|must|should|follow up|schedule|migrate|verify|benchmark|finalize|send|review|fix|create|update|test|ship|write|prepare)\b/i;
  const checkboxPattern = /^-\s*\[\s*\]\s*(.+)$/i;

  const items: string[] = [];
  for (const rawLine of content.split('\n')) {
    const line = rawLine.trim();
    const box = checkboxPattern.exec(line);
    if (box && box[1]) {
      items.push(box[1].trim());
      continue;
    }
    const clean = line.replace(/^[-*•]\s*/, '').trim();
    if (clean.length > 4 && actionPattern.test(clean) && !items.includes(clean)) {
      items.push(clean);
    }
  }
  if (items.length === 0) {
    for (const s of sentences) {
      if (actionPattern.test(s) && !items.includes(s)) {
        items.push(s);
      }
      if (items.length >= 4) break;
    }
  }
  if (items.length === 0) {
    items.push(
      `Review "${title.trim() || 'this note'}" and break down next milestones`,
      tags.trim() ? `Organize related notes under tags: ${tags.trim()}` : 'Add tags to improve Rust BM25 search recall',
    );
  }

  return {
    ok: true,
    mode: reason,
    tldr,
    actionItems: items.slice(0, 5),
    error: '',
  };
}

function parseNoteBlocks(contextText: string): Array<{ title: string; body: string }> {
  if (!contextText.trim()) return [];
  return contextText
    .split(/\n\n---\n\n/)
    .map((block) => {
      const lines = block.split('\n');
      const header = lines[0] ?? '';
      const titleMatch = /^\[Note\s+\d+[^\]]*\]\s*(.+)$/.exec(header);
      const title = titleMatch ? titleMatch[1].trim() : 'Note';
      const contentIdx = lines.findIndex((l) => l.trim() === 'Content:');
      const body = contentIdx >= 0 ? lines.slice(contentIdx + 1).join(' ').trim() : lines.slice(1).join(' ').trim();
      return { title, body };
    })
    .filter((b) => b.body.length > 0 || b.title.length > 0);
}

function mockAskNotes(question: string, contextText: string, sources: string[], reason: string): AskReply {
  const blocks = parseNoteBlocks(contextText);
  if (blocks.length === 0) {
    return {
      ok: true,
      mode: reason,
      answer:
        'No notes matched your question yet. Create a note or load the sample notes so the Rust BM25 engine can retrieve grounded context.',
      citations: [],
      error: '',
    };
  }

  const qTerms = question
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length > 2);

  const highlights: string[] = [];
  for (const b of blocks) {
    const sentences = splitSentences(b.body);
    const ranked = sentences
      .map((s) => {
        const low = s.toLowerCase();
        const hits = qTerms.reduce((acc, term) => (low.includes(term) ? acc + 1 : acc), 0);
        return { s, hits };
      })
      .sort((a, b2) => b2.hits - a.hits);
    const best = ranked[0]?.s ?? b.body.slice(0, 160);
    highlights.push(`• From "${b.title}": ${best}`);
  }

  const answer = `Grounded summary for "${question.trim()}":\n\n${highlights.join('\n')}`;
  return {
    ok: true,
    mode: reason,
    answer,
    citations: sources.slice(0, 3),
    error: '',
  };
}

async function callChatCompletion(
  baseUrl: string,
  apiKey: string,
  model: string,
  systemPrompt: string,
  userPrompt: string,
): Promise<string> {
  const endpoint = `${normalizeBaseUrl(baseUrl)}/chat/completions`;
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  };
  if (apiKey.trim()) {
    headers.Authorization = `Bearer ${apiKey.trim()}`;
  }
  const response = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model: model.trim() || 'gemini-2.5-flash',
      temperature: 0.2,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPrompt },
      ],
    }),
  });
  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    throw new Error(`HTTP ${response.status}${errText ? `: ${errText.slice(0, 120)}` : ''}`);
  }
  const payload = (await response.json()) as ChatResponse;
  const content = payload.choices?.[0]?.message?.content?.trim();
  if (!content) {
    throw new Error('Empty completion response');
  }
  return content;
}

function extractSummaryJson(raw: string): { tldr: string; actionItems: string[] } {
  const fenced = raw.replace(/^```(?:json)?\s*/i, '').replace(/```$/i, '').trim();
  try {
    const parsed = JSON.parse(fenced) as { tldr?: unknown; action_items?: unknown; actionItems?: unknown };
    const tldr = typeof parsed.tldr === 'string' ? parsed.tldr.trim() : '';
    const rawItems = Array.isArray(parsed.actionItems)
      ? parsed.actionItems
      : Array.isArray(parsed.action_items)
        ? parsed.action_items
        : [];
    const actionItems = rawItems
      .filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
      .map((x) => x.trim());
    if (tldr) {
      return { tldr, actionItems: actionItems.length ? actionItems : ['Review summary and confirm next step'] };
    }
  } catch {
    // Fall back to line-based parsing when model replies in plain markdown.
  }

  const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean);
  const tldr = lines[0]?.replace(/^(TL;DR|Summary):?\s*/i, '') || raw.slice(0, 220);
  const actionItems = lines
    .slice(1)
    .map((l) => l.replace(/^[-*•\d.)\[\]\s]+/, '').trim())
    .filter((l) => l.length > 2)
    .slice(0, 6);
  return { tldr, actionItems: actionItems.length ? actionItems : ['Follow up on key points above'] };
}

async function summarizeNote(
  title: string,
  content: string,
  tags: string,
  apiKey: string,
  baseUrl: string,
  model: string,
): Promise<SummaryReply> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const canCallLive = apiKey.trim().length > 0 || isLocalOllama(cleanUrl);
  if (!canCallLive) {
    return mockSummarize(title, content, tags, 'Mock / Offline AI');
  }

  try {
    const systemPrompt =
      'You summarize personal notes accurately. Respond strictly as JSON: {"tldr": "concise 1-2 sentence summary", "actionItems": ["action 1", "action 2"]}.';
    const userPrompt = `Title: ${title || 'Untitled'}\nTags: ${tags || 'none'}\n\nContent:\n${content}`;
    const raw = await callChatCompletion(cleanUrl, apiKey, model, systemPrompt, userPrompt);
    const parsed = extractSummaryJson(raw);
    return {
      ok: true,
      mode: `Live AI (${model.trim() || 'default'})`,
      tldr: parsed.tldr,
      actionItems: parsed.actionItems,
      error: '',
    };
  } catch {
    return mockSummarize(title, content, tags, 'Offline Fallback (API unreachable)');
  }
}

async function askMyNotes(
  question: string,
  contextText: string,
  sources: string[],
  apiKey: string,
  baseUrl: string,
  model: string,
): Promise<AskReply> {
  if (!question.trim()) {
    return {
      ok: false,
      mode: 'Validation',
      answer: '',
      citations: [],
      error: 'Enter a question to search and ask your notes.',
    };
  }
  if (!contextText.trim()) {
    return mockAskNotes(question, '', [], 'Mock / Offline AI');
  }

  const cleanUrl = normalizeBaseUrl(baseUrl);
  const canCallLive = apiKey.trim().length > 0 || isLocalOllama(cleanUrl);
  if (!canCallLive) {
    return mockAskNotes(question, contextText, sources, 'Mock / Offline RAG');
  }

  try {
    const systemPrompt =
      'You are LocalMind, a private RAG assistant. Answer the user question grounded STRICTLY in the provided retrieved notes. Cite note titles inline. If the notes do not contain the answer, say so clearly.';
    const userPrompt = `Retrieved Notes:\n${contextText}\n\nUser Question: ${question}`;
    const answer = await callChatCompletion(cleanUrl, apiKey, model, systemPrompt, userPrompt);
    return {
      ok: true,
      mode: `Live RAG (${model.trim() || 'default'})`,
      answer,
      citations: sources.slice(0, 3),
      error: '',
    };
  } catch {
    return mockAskNotes(question, contextText, sources, 'Offline RAG Fallback');
  }
}

const sources: TypeScriptSources = {
  summarize_note: ([title, content, tags, apiKey, baseUrl, model]) =>
    summarizeNote(title, content, tags, apiKey, baseUrl, model),
  ask_my_notes: ([question, contextText, sourcesList, apiKey, baseUrl, model]) =>
    askMyNotes(question, contextText, sourcesList, apiKey, baseUrl, model),
};

export const answer: TypeScriptAnswer = (source, args, store, storage, native) =>
  sources[source](args, store, storage, native);
