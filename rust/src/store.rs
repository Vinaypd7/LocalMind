//! SQLite persistence requests and JSON vault helpers for LocalMind.

use exact_data::storage;
use exact_runner::{Outcome, Request};
use serde_json::{json, Value as Json};

use crate::model::{make_snippet, parse_tags, NoteRecord};
use crate::search::SearchEngine;

pub const DB_PATH: &str = "app:/data/localmind.db";

const CREATE_TABLE_SQL: &str = "CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, content TEXT NOT NULL, tags_json TEXT NOT NULL, created_at TEXT NOT NULL)";
const SELECT_NOTES_SQL: &str = "SELECT id, title, content, tags_json, created_at FROM notes ORDER BY CAST(created_at AS REAL) DESC, id DESC";

/// Builds a SQLite request that initializes the schema and returns all persisted notes.
pub fn req_list_notes() -> Request {
    storage::request(
        "sqlite",
        json!({
            "path": DB_PATH,
            "commands": [
                { "kind": "execute", "sql": CREATE_TABLE_SQL, "params": [] },
                { "kind": "query", "sql": SELECT_NOTES_SQL, "params": [] }
            ]
        }),
    )
}

/// Builds a SQLite request that inserts a new note and queries its assigned row id.
pub fn req_create_note(title: &str, content: &str, tags: &[String], created_at: f64) -> Request {
    let tags_json = serde_json::to_string(tags).unwrap_or_else(|_| "[]".to_string());
    let created_str = format!("{}", created_at.round() as i64);
    storage::request(
        "sqlite",
        json!({
            "path": DB_PATH,
            "commands": [
                { "kind": "execute", "sql": CREATE_TABLE_SQL, "params": [] },
                {
                    "kind": "execute",
                    "sql": "INSERT INTO notes (title, content, tags_json, created_at) VALUES (?, ?, ?, ?)",
                    "params": [title, content, tags_json, created_str]
                },
                { "kind": "query", "sql": "SELECT id FROM notes WHERE rowid = last_insert_rowid()", "params": [] }
            ]
        }),
    )
}

/// Builds a SQLite request that updates an existing note by id.
pub fn req_update_note(id: i64, title: &str, content: &str, tags: &[String]) -> Request {
    let tags_json = serde_json::to_string(tags).unwrap_or_else(|_| "[]".to_string());
    storage::request(
        "sqlite",
        json!({
            "path": DB_PATH,
            "commands": [
                { "kind": "execute", "sql": CREATE_TABLE_SQL, "params": [] },
                {
                    "kind": "execute",
                    "sql": "UPDATE notes SET title = ?, content = ?, tags_json = ? WHERE id = ?",
                    "params": [title, content, tags_json, id.to_string()]
                }
            ]
        }),
    )
}

/// Builds a SQLite request that deletes a note by id.
pub fn req_delete_note(id: i64) -> Request {
    storage::request(
        "sqlite",
        json!({
            "path": DB_PATH,
            "commands": [
                { "kind": "execute", "sql": CREATE_TABLE_SQL, "params": [] },
                { "kind": "execute", "sql": "DELETE FROM notes WHERE id = ?", "params": [id.to_string()] }
            ]
        }),
    )
}

/// Builds a SQLite request that inserts curated sample notes if the vault is empty.
pub fn req_seed_sample_notes(now_ms: f64) -> Request {
    let samples = [
        (
            "LocalMind Architecture & Rust Engine",
            "LocalMind uses Expo Exact for declarative cross-platform UI and a Rust core crate for SQLite persistence plus sub-millisecond BM25 / TF-IDF and semantic search. Next: benchmark 500 notes under 1ms and verify dark mode contrast.",
            vec!["rust", "architecture", "exact"],
            now_ms - 3_600_000.0,
        ),
        (
            "Product Sync — Q4 Voice Assistant Roadmap",
            "Team agreed to prioritize hands-free voice capture, grounded Ask My Notes RAG with top-3 citations, and offline mock mode so users can test workflows before entering an API key. Action: Maya to finalize Android tab layout by Friday.",
            vec!["meeting", "roadmap", "voice"],
            now_ms - 1_800_000.0,
        ),
        (
            "RAG Prompting & Citation Checklist",
            "Always retrieve the top 3 relevant notes from the Rust search engine before calling the chat completions endpoint. Support Gemini OpenAI-compatible URL, OpenAI, and local Ollama. Ground answers strictly in note excerpts and cite titles.",
            vec!["ai", "rag", "prompts"],
            now_ms - 600_000.0,
        ),
    ];

    let mut commands = vec![json!({ "kind": "execute", "sql": CREATE_TABLE_SQL, "params": [] })];
    for (title, content, tags, ts) in samples {
        let tags_json = serde_json::to_string(&tags).unwrap_or_else(|_| "[]".to_string());
        commands.push(json!({
            "kind": "execute",
            "sql": "INSERT INTO notes (title, content, tags_json, created_at) VALUES (?, ?, ?, ?)",
            "params": [title, content, tags_json, format!("{}", ts.round() as i64)]
        }));
    }

    storage::request("sqlite", json!({ "path": DB_PATH, "commands": commands }))
}

/// Decodes notes from the last command's `rows` array in a SQLite storage outcome.
pub fn decode_notes_outcome(outcome: Outcome) -> Result<Vec<NoteRecord>, String> {
    let value = storage::response(outcome)?;
    let result = value
        .as_array()
        .and_then(|arr| arr.last())
        .ok_or_else(|| "Invalid SQLite response".to_string())?;
    let rows = result["rows"]
        .as_array()
        .ok_or_else(|| "Missing rows in SQLite response".to_string())?;

    let mut notes = Vec::with_capacity(rows.len());
    for row in rows {
        let id = row[0]["integer"]
            .as_str()
            .or_else(|| row[0].as_str())
            .ok_or_else(|| "Invalid note id".to_string())?
            .to_string();
        let title = row[1].as_str().unwrap_or("Untitled").to_string();
        let content = row[2].as_str().unwrap_or("").to_string();
        let tags_raw = row[3].as_str().unwrap_or("[]");
        let tags: Vec<String> =
            serde_json::from_str(tags_raw).unwrap_or_else(|_| parse_tags(tags_raw));
        let created_at = row[4]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok())
            .or_else(|| {
                row[4]["integer"]
                    .as_str()
                    .and_then(|s| s.parse::<f64>().ok())
            })
            .unwrap_or(0.0);
        notes.push(NoteRecord {
            id,
            title,
            content,
            tags,
            created_at,
        });
    }
    Ok(notes)
}

/// Decodes the newly inserted note id from `req_create_note`'s outcome.
pub fn decode_created_id(outcome: Outcome) -> Result<String, String> {
    let value = storage::response(outcome)?;
    let rows = value
        .as_array()
        .and_then(|arr| arr.last())
        .and_then(|res| res["rows"].as_array())
        .ok_or_else(|| "Missing created note id".to_string())?;
    let first = rows
        .first()
        .ok_or_else(|| "Insert returned no id".to_string())?;
    first[0]["integer"]
        .as_str()
        .or_else(|| first[0].as_str())
        .map(ToString::to_string)
        .ok_or_else(|| "Invalid created note id".to_string())
}

/// Decodes the `changes` count from an update/delete outcome.
pub fn decode_changes(outcome: Outcome) -> Result<u64, String> {
    let value = storage::response(outcome)?;
    let last = value
        .as_array()
        .and_then(|arr| arr.last())
        .ok_or_else(|| "Invalid SQLite mutation response".to_string())?;
    let count = last["changes"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| last["changes"].as_u64())
        .unwrap_or(0);
    Ok(count)
}

/// Serializes the vault to JSON for portable export/backup.
pub fn export_notes_json(notes: &[NoteRecord]) -> Result<String, String> {
    serde_json::to_string_pretty(&json!({ "version": 1, "notes": notes }))
        .map_err(|e| format!("JSON serialize failed: {e}"))
}

/// Deserializes a JSON vault snapshot back into note records.
pub fn import_notes_json(raw: &str) -> Result<Vec<NoteRecord>, String> {
    let val: Json = serde_json::from_str(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let arr = val["notes"]
        .as_array()
        .ok_or_else(|| "JSON missing notes array".to_string())?;
    arr.iter()
        .map(|item| serde_json::from_value::<NoteRecord>(item.clone()).map_err(|e| e.to_string()))
        .collect()
}

/// In-memory vault used for direct native Rust callers and unit tests.
#[derive(Default)]
pub struct NoteVault {
    notes: Vec<NoteRecord>,
    next_id: u64,
}

impl NoteVault {
    pub fn create_note(
        &mut self,
        title: &str,
        content: &str,
        tags_raw: &str,
        created_at: f64,
    ) -> Result<NoteRecord, String> {
        let clean_title = title.trim();
        let clean_content = content.trim();
        if clean_title.is_empty() && clean_content.is_empty() {
            return Err("Enter a title or note content before saving.".to_string());
        }
        self.next_id += 1;
        let note = NoteRecord {
            id: self.next_id.to_string(),
            title: if clean_title.is_empty() {
                "Untitled Note".to_string()
            } else {
                clean_title.to_string()
            },
            content: content.to_string(),
            tags: parse_tags(tags_raw),
            created_at,
        };
        self.notes.insert(0, note.clone());
        Ok(note)
    }

    pub fn list_notes(&self) -> Vec<NoteRecord> {
        self.notes.clone()
    }

    pub fn search_notes(&self, query: &str, limit: usize) -> Vec<crate::model::SearchHit> {
        if query.trim().is_empty() {
            return self
                .notes
                .iter()
                .take(limit)
                .map(|n| crate::model::SearchHit {
                    snippet: make_snippet(&n.content, 140),
                    note: n.clone(),
                    score: 1.0,
                })
                .collect();
        }
        let engine = SearchEngine::from_notes(&self.notes);
        engine.search(query, limit)
    }

    pub fn delete_note(&mut self, id: &str) -> bool {
        let before = self.notes.len();
        self.notes.retain(|n| n.id != id);
        self.notes.len() < before
    }

    pub fn get_context_for_ai(&self, question: &str) -> (String, Vec<String>) {
        let hits = self.search_notes(question, 3);
        build_ai_context(&hits)
    }
}

/// Formats top search hits into a structured RAG context block and source titles.
pub fn build_ai_context(hits: &[crate::model::SearchHit]) -> (String, Vec<String>) {
    if hits.is_empty() {
        return (String::new(), Vec::new());
    }
    let mut blocks = Vec::with_capacity(hits.len());
    let mut sources = Vec::with_capacity(hits.len());
    for (idx, hit) in hits.iter().enumerate() {
        let tags = if hit.note.tags.is_empty() {
            "none".to_string()
        } else {
            hit.note.tags.join(", ")
        };
        blocks.push(format!(
            "[Note {} | id={} | score={:.2}] {}\nTags: {}\nContent:\n{}",
            idx + 1,
            hit.note.id,
            hit.score,
            hit.note.title,
            tags,
            hit.note.content.trim()
        ));
        sources.push(hit.note.title.clone());
    }
    (blocks.join("\n\n---\n\n"), sources)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_crud_json_roundtrip_and_rag_context() {
        let mut vault = NoteVault::default();
        let n1 = vault
            .create_note(
                "Rust Engine",
                "BM25 search runs in sub-millisecond time.",
                "rust, search",
                100.0,
            )
            .unwrap();
        let _n2 = vault
            .create_note("Coffee", "Buy whole beans.", "personal", 200.0)
            .unwrap();

        assert_eq!(vault.list_notes().len(), 2);
        let json = export_notes_json(&vault.list_notes()).unwrap();
        let parsed = import_notes_json(&json).unwrap();
        assert_eq!(parsed.len(), 2);

        let (ctx, sources) = vault.get_context_for_ai("How fast is Rust search?");
        assert!(ctx.contains("BM25 search runs in sub-millisecond time."));
        assert_eq!(sources, vec!["Rust Engine".to_string()]);

        assert!(vault.delete_note(&n1.id));
        assert_eq!(vault.list_notes().len(), 1);
    }
}
