//! Sub-millisecond TF-IDF / BM25 keyword + semantic search engine in Rust.
//!
//! Architecture:
//! 1. Pre-built inverted index (`term -> Vec<Posting>`) for O(postings) BM25 + TF-IDF scoring
//! 2. Field-weighted term frequency (`title` 3.0x, `tags` 2.5x, `content` 1.0x) with IDF
//! 3. Domain semantic concept cluster expansion + 64-bit trigram Bloom signature for fuzzy recall
//! 4. O(N) top-K selection and lazy snippet extraction computed only for the final `limit` winners

use std::collections::{HashMap, HashSet};

use crate::model::{make_snippet, NoteRecord, SearchHit};

const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
    "this", "these", "those", "my", "your", "our", "what", "when", "where", "who", "how", "why",
    "about", "into", "can", "do", "does", "did",
];

/// Curated semantic concept groups so queries match closely related terms offline in <1ms.
const CONCEPT_CLUSTERS: &[&[&str]] = &[
    &[
        "meet", "meeting", "sync", "standup", "agenda", "retro", "call", "discuss",
    ],
    &[
        "architectur",
        "design",
        "system",
        "structur",
        "diagram",
        "blueprint",
        "schema",
    ],
    &[
        "rust",
        "cargo",
        "wasm",
        "ffi",
        "memori",
        "borrow",
        "ownership",
        "crate",
    ],
    &[
        "ai", "llm", "rag", "prompt", "model", "gemini", "openai", "ollama", "embed", "vector",
        "context",
    ],
    &[
        "voic",
        "audio",
        "speech",
        "mic",
        "microphon",
        "dictat",
        "transcrib",
        "record",
    ],
    &[
        "task",
        "todo",
        "action",
        "checklist",
        "follow",
        "next",
        "assign",
        "owner",
    ],
    &[
        "deadlin", "schedul", "due", "mileston", "launch", "ship", "timeline", "date",
    ],
    &[
        "bug", "issu", "error", "fix", "crash", "fail", "debug", "patch",
    ],
    &[
        "note", "memo", "draft", "journal", "summari", "tldr", "doc", "document",
    ],
    &[
        "perform",
        "fast",
        "latenc",
        "speed",
        "millisecond",
        "benchmark",
        "cache",
        "index",
    ],
    &[
        "secur", "auth", "key", "token", "grant", "permiss", "encrypt", "local",
    ],
];

/// Lightweight suffix stemmer for fast English morphological normalization.
fn stem(word: &str) -> String {
    let mut s = word.to_string();
    if s.len() <= 3 {
        return s;
    }
    for suffix in [
        "ations", "ation", "ments", "ment", "ness", "ing", "ied", "ies", "ed", "es", "ly", "s",
    ] {
        if s.len() > suffix.len() + 2 && s.ends_with(suffix) {
            if suffix == "ies" || suffix == "ied" {
                s.truncate(s.len() - 3);
                s.push('y');
            } else {
                s.truncate(s.len() - suffix.len());
            }
            break;
        }
    }
    s
}

/// Tokenizes text into normalized stems while filtering common stop words.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            if !STOP_WORDS.contains(&current.as_str()) {
                out.push(stem(&current));
            }
            current.clear();
        }
    }
    if !current.is_empty() && !STOP_WORDS.contains(&current.as_str()) {
        out.push(stem(&current));
    }
    out
}

/// Expands query stems with semantically related concept-cluster stems (lower weight).
fn expand_semantic_terms(query_terms: &[String]) -> Vec<(&'static str, f64)> {
    let mut expanded: Vec<(&'static str, f64)> = Vec::new();
    let mut seen: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
    for term in query_terms {
        for cluster in CONCEPT_CLUSTERS {
            if cluster
                .iter()
                .any(|c| *c == term || term.starts_with(c) || c.starts_with(term.as_str()))
            {
                for &related in *cluster {
                    if seen.insert(related) {
                        expanded.push((related, 0.42));
                    }
                }
            }
        }
    }
    expanded
}

/// Builds a compact 64-bit character 3-gram signature for O(1) bitwise fuzzy similarity.
fn trigram_signature(lower_text: &str) -> u64 {
    let bytes = lower_text.as_bytes();
    if bytes.len() < 3 {
        return 0;
    }
    let mut sig = 0u64;
    for w in bytes.windows(3) {
        let h = ((w[0] as u64)
            .wrapping_mul(131)
            .wrapping_add(w[1] as u64)
            .wrapping_mul(131)
            .wrapping_add(w[2] as u64))
            & 63;
        sig |= 1u64 << h;
    }
    sig
}

#[derive(Clone, Copy)]
struct Posting {
    doc_idx: u32,
    bm25: f32,
}

struct IndexedDoc {
    note: NoteRecord,
    lower_title: String,
    lower_tags: String,
    trigram_sig: u64,
}

/// Pre-indexed inverted BM25 + TF-IDF + semantic search engine.
pub struct SearchEngine {
    docs: Vec<IndexedDoc>,
    postings: HashMap<String, Vec<Posting>>,
}

impl SearchEngine {
    /// Builds an inverted BM25 + TF-IDF index over a slice of notes.
    pub fn from_notes(notes: &[NoteRecord]) -> Self {
        let mut raw_postings: HashMap<String, Vec<(u32, f64)>> = HashMap::new();
        let mut doc_lens = Vec::with_capacity(notes.len());
        let mut raw_docs = Vec::with_capacity(notes.len());
        let mut total_len = 0.0f64;

        for (idx, note) in notes.iter().enumerate() {
            let mut term_weights: HashMap<String, f64> = HashMap::new();
            let mut len = 0.0f64;

            for t in tokenize(&note.title) {
                *term_weights.entry(t).or_insert(0.0) += 3.0;
                len += 2.0;
            }
            for t in tokenize(&note.tags.join(" ")) {
                *term_weights.entry(t).or_insert(0.0) += 2.5;
                len += 1.5;
            }
            for t in tokenize(&note.content) {
                *term_weights.entry(t).or_insert(0.0) += 1.0;
                len += 1.0;
            }

            let doc_len = len.max(1.0);
            total_len += doc_len;
            doc_lens.push(doc_len);

            let doc_idx = idx as u32;
            for (term, weighted_tf) in term_weights {
                raw_postings
                    .entry(term)
                    .or_default()
                    .push((doc_idx, weighted_tf));
            }

            let lower_title = note.title.to_lowercase();
            let lower_tags = note.tags.join(" ").to_lowercase();
            let trigram_sig = trigram_signature(&format!(
                "{lower_title} {lower_tags} {}",
                note.content.to_lowercase()
            ));

            raw_docs.push((note.clone(), lower_title, lower_tags, trigram_sig));
        }

        let n_docs = raw_docs.len().max(1) as f64;
        let avg_doc_len = (total_len / n_docs).max(1.0);
        let k1 = 1.5;
        let b = 0.75;
        let k1_plus_1 = k1 + 1.0;

        let norm_factors: Vec<f64> = doc_lens
            .iter()
            .map(|doc_len| k1 * (1.0 - b + b * (doc_len / avg_doc_len)))
            .collect();

        let docs = raw_docs
            .into_iter()
            .map(|(note, lower_title, lower_tags, trigram_sig)| IndexedDoc {
                note,
                lower_title,
                lower_tags,
                trigram_sig,
            })
            .collect();

        let mut postings = HashMap::with_capacity(raw_postings.len());
        for (term, list) in raw_postings {
            let df = list.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
            let scored_list = list
                .into_iter()
                .map(|(doc_idx, weighted_tf)| {
                    let norm = norm_factors[doc_idx as usize];
                    let bm25 = idf * (weighted_tf * k1_plus_1) / (weighted_tf + norm);
                    Posting {
                        doc_idx,
                        bm25: bm25 as f32,
                    }
                })
                .collect();
            postings.insert(term, scored_list);
        }

        Self { docs, postings }
    }

    /// Searches indexed notes using hybrid BM25 + TF-IDF + semantic scoring in <1ms.
    pub fn search(&self, query: &str, limit: usize) -> Vec<SearchHit> {
        let trimmed = query.trim();
        if trimmed.is_empty() || self.docs.is_empty() || limit == 0 {
            return Vec::new();
        }

        let query_lower = trimmed.to_lowercase();
        let query_terms = tokenize(trimmed);

        let mut scores = vec![0.0f32; self.docs.len()];
        let mut touched = Vec::new();

        // 1. Precomputed O(postings) BM25 lookup for exact query terms + prefix fallback.
        for term in &query_terms {
            if let Some(list) = self.postings.get(term) {
                for p in list {
                    let i = p.doc_idx as usize;
                    if scores[i] == 0.0 {
                        touched.push(i);
                    }
                    scores[i] += p.bm25;
                }
            } else if term.len() >= 3 {
                for (indexed_term, list) in &self.postings {
                    if indexed_term.starts_with(term.as_str()) {
                        for p in list {
                            let i = p.doc_idx as usize;
                            if scores[i] == 0.0 {
                                touched.push(i);
                            }
                            scores[i] += p.bm25 * 0.65;
                        }
                    }
                }
            }
        }

        // 2. Expand with semantic concept clusters when exact BM25 hits are sparse.
        if touched.len() < limit {
            for (term, weight) in expand_semantic_terms(&query_terms) {
                if let Some(list) = self.postings.get(term) {
                    let w = weight as f32;
                    for p in list {
                        let i = p.doc_idx as usize;
                        if scores[i] == 0.0 {
                            touched.push(i);
                        }
                        scores[i] += p.bm25 * w;
                    }
                }
            }
        }

        if touched.is_empty() {
            return Vec::new();
        }

        // 3. Top-K selection first, then O(K) phrase + bitwise trigram reranking.
        let pool_size = (limit * 3).min(touched.len());
        let mut pool: Vec<(usize, f32)> = touched.into_iter().map(|i| (i, scores[i])).collect();
        if pool.len() > pool_size {
            pool.select_nth_unstable_by(pool_size, |a, b| b.1.total_cmp(&a.1));
            pool.truncate(pool_size);
        }

        let q_sig = trigram_signature(&query_lower);
        let q_bits = q_sig.count_ones().max(1) as f64;
        let mut candidates: Vec<(usize, f64)> = Vec::with_capacity(pool.len());

        for (idx, base_score) in pool {
            let doc = &self.docs[idx];
            let mut s = base_score as f64;
            if doc.lower_title.contains(&query_lower) {
                s += 2.2;
            } else if doc.lower_tags.contains(&query_lower) {
                s += 1.6;
            }
            if q_sig != 0 {
                let overlap = (q_sig & doc.trigram_sig).count_ones() as f64 / q_bits;
                if overlap >= 0.45 {
                    s += overlap * 0.8;
                }
            }
            if s > 0.15 {
                candidates.push((idx, s));
            }
        }

        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| {
                self.docs[b.0]
                    .note
                    .created_at
                    .total_cmp(&self.docs[a.0].note.created_at)
            })
        });
        candidates.truncate(limit);

        // 4. Compute contextual snippets lazily only for the final `limit` winners.
        candidates
            .into_iter()
            .map(|(idx, score)| {
                let note = &self.docs[idx].note;
                let snippet = contextual_snippet(&note.content, &query_terms, &query_lower);
                SearchHit {
                    note: note.clone(),
                    score: (score * 100.0).round() / 100.0,
                    snippet,
                }
            })
            .collect()
    }
}

/// Extracts a snippet centered on the first matching term or phrase in the note body.
fn contextual_snippet(content: &str, query_terms: &[String], query_lower: &str) -> String {
    let collapsed = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= 140 {
        return make_snippet(content, 140);
    }
    let lower = collapsed.to_lowercase();
    let hit_byte = lower.find(query_lower).or_else(|| {
        query_terms
            .iter()
            .filter_map(|t| lower.find(t.as_str()))
            .min()
    });
    let Some(byte_idx) = hit_byte else {
        return make_snippet(content, 140);
    };
    let char_pos = lower[..byte_idx].chars().count();
    let start_char = char_pos.saturating_sub(36);
    let chars: Vec<char> = collapsed.chars().collect();
    let end_char = (start_char + 136).min(chars.len());
    let slice: String = chars[start_char..end_char].iter().collect();
    let prefix = if start_char > 0 { "…" } else { "" };
    let suffix = if end_char < chars.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", slice.trim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn sample_notes() -> Vec<NoteRecord> {
        vec![
            NoteRecord {
                id: "1".into(),
                title: "Q4 Architecture Review".into(),
                content: "Migrate core indexing to Rust and WebAssembly for sub-millisecond local search. Follow up with Maya on Friday.".into(),
                tags: vec!["rust".into(), "architecture".into(), "performance".into()],
                created_at: 1000.0,
            },
            NoteRecord {
                id: "2".into(),
                title: "Weekly Team Sync".into(),
                content: "Discussed onboarding timeline, voice dictation accuracy, and Android dark mode polish.".into(),
                tags: vec!["meeting".into(), "team".into()],
                created_at: 2000.0,
            },
            NoteRecord {
                id: "3".into(),
                title: "Grocery List".into(),
                content: "Oat milk, espresso beans, sourdough bread, blueberries.".into(),
                tags: vec!["personal".into()],
                created_at: 3000.0,
            },
        ]
    }

    #[test]
    fn bm25_ranks_exact_and_tagged_notes_highest() {
        let engine = SearchEngine::from_notes(&sample_notes());
        let hits = engine.search("rust architecture", 10);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].note.id, "1");
        assert!(hits[0].score > 1.0);
    }

    #[test]
    fn semantic_cluster_finds_related_meeting_notes() {
        let engine = SearchEngine::from_notes(&sample_notes());
        let hits = engine.search("standup agenda", 10);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].note.id, "2");
    }

    #[test]
    fn searches_500_notes_in_under_1ms() {
        let mut notes = Vec::with_capacity(500);
        for i in 0..500 {
            let topic = if i % 10 == 0 {
                "Rust FFI bindings, BM25 ranking, SQLite persistence"
            } else {
                "Meeting agendas, roadmap sync, sprint retrospectives"
            };
            notes.push(NoteRecord {
                id: (i + 1).to_string(),
                title: format!("Engineering Note #{i}: Distributed Cache & Local Index"),
                content: format!("Entry {i} covers {topic}, and AI RAG retrieval pipelines."),
                tags: vec![
                    "engineering".into(),
                    if i % 10 == 0 {
                        "rust".into()
                    } else {
                        "notes".into()
                    },
                ],
                created_at: (i as f64) * 1000.0,
            });
        }
        let engine = SearchEngine::from_notes(&notes);
        let _ = engine.search("rust bm25 persistence", 10);
        let started = Instant::now();
        for _ in 0..50 {
            let hits = engine.search("rust bm25 persistence", 10);
            assert_eq!(hits.len(), 10);
        }
        let avg_ms = started.elapsed().as_secs_f64() * 1000.0 / 50.0;
        println!("500-note inverted BM25 + semantic search avg: {avg_ms:.3} ms");
        assert!(
            avg_ms < 1.0,
            "expected < 1.0 ms per search, got {avg_ms:.3} ms"
        );
    }
}
