//! Core data structures and normalization helpers for LocalMind notes.

use serde::{Deserialize, Serialize};

/// A persisted note stored in the LocalMind vault.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteRecord {
    pub id: String,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at: f64,
}

/// A note paired with its relevance score and contextual snippet from the search engine.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub note: NoteRecord,
    pub score: f64,
    pub snippet: String,
}

/// Parses comma- or whitespace-separated tag text (e.g. `"rust, #ai, architecture"`)
/// into deduplicated, trimmed tag names without leading `#`.
pub fn parse_tags(raw: &str) -> Vec<String> {
    let mut tags = Vec::new();
    for piece in raw.split([',', ';']) {
        let trimmed = piece.trim().trim_start_matches('#').trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if !tags
            .iter()
            .any(|existing: &String| existing.to_lowercase() == lower)
        {
            tags.push(trimmed.to_string());
        }
    }
    tags
}

/// Formats tags as a clean comma-separated string for display and editing.
pub fn format_tags(tags: &[String]) -> String {
    tags.join(", ")
}

/// Builds a compact single-line preview snippet from note content.
pub fn make_snippet(content: &str, max_chars: usize) -> String {
    let collapsed = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return "Empty note".to_string();
    }
    let char_count = collapsed.chars().count();
    if char_count <= max_chars {
        return collapsed;
    }
    let truncated: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    format!("{}…", truncated.trim_end())
}
