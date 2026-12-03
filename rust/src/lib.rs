//! LocalMind Rust Core Engine: local note storage (SQLite + JSON) and sub-millisecond
//! TF-IDF / BM25 + semantic search exposed to Exact's Contract layer.

pub mod model;
pub mod search;
pub mod store;

use exact_data::time::unix_ms;
use exact_runner::{Answer, DataError, DataSource, Outcome, Store, Value};

use crate::model::{format_tags, make_snippet, parse_tags, NoteRecord, SearchHit};
use crate::search::SearchEngine;
use crate::store::{
    build_ai_context, decode_changes, decode_created_id, decode_notes_outcome, req_create_note,
    req_delete_note, req_list_notes, req_seed_sample_notes, req_update_note, NoteVault,
};

#[allow(dead_code, clippy::all)]
mod shapes {
    include!(concat!(env!("OUT_DIR"), "/shapes.rs"));
}
use shapes::{AiContext, ContractValue, Note, NoteMutationReply};

/// Storage grant required by the Rust core engine across web and native hosts.
pub const GRANTS: &str = "sqlite.open app:/data/localmind.db";

/// Contract source names owned by Rust; `app.ts` answers the AI completion sources.
pub const RUST_SOURCES: &[&str] = &[
    "create_note",
    "list_notes",
    "search_notes",
    "delete_note",
    "update_note",
    "get_context_for_ai",
    "seed_sample_notes",
];

/// Native Rust API: creates a note in a [`NoteVault`].
pub fn create_note(
    vault: &mut NoteVault,
    title: &str,
    content: &str,
    tags: &str,
    created_at: f64,
) -> Result<NoteRecord, String> {
    vault.create_note(title, content, tags, created_at)
}

/// Native Rust API: lists all notes in a [`NoteVault`].
pub fn list_notes(vault: &NoteVault) -> Vec<NoteRecord> {
    vault.list_notes()
}

/// Native Rust API: searches notes using TF-IDF / BM25 + semantic scoring in <1ms.
pub fn search_notes(vault: &NoteVault, query: &str, limit: usize) -> Vec<SearchHit> {
    vault.search_notes(query, limit)
}

/// Native Rust API: deletes a note by id.
pub fn delete_note(vault: &mut NoteVault, id: &str) -> bool {
    vault.delete_note(id)
}

/// Native Rust API: retrieves top-3 relevant notes formatted as grounded RAG context.
pub fn get_context_for_ai(vault: &NoteVault, question: &str) -> (String, Vec<String>) {
    vault.get_context_for_ai(question)
}

/// Exact [`DataSource`] implementation wired into Web WASM and Native hosts via `rust.data`.
#[derive(Default)]
pub struct LocalMindEngine;

fn to_contract_note(note: &NoteRecord, score: f64, snippet: String) -> Note {
    Note {
        id: note.id.clone(),
        title: note.title.clone(),
        content: note.content.clone(),
        tags: note.tags.clone(),
        tags_text: format_tags(&note.tags),
        created_at: note.created_at,
        score,
        snippet,
    }
}

fn reply_ok(id: String) -> Answer {
    Answer::Now(
        NoteMutationReply {
            ok: true,
            id,
            error: String::new(),
        }
        .to_value(),
    )
}

fn reply_err(error: impl Into<String>) -> Answer {
    Answer::Now(
        NoteMutationReply {
            ok: false,
            id: String::new(),
            error: error.into(),
        }
        .to_value(),
    )
}

fn arg_str(args: &[Value], index: usize) -> &str {
    args.get(index).and_then(Value::as_str).unwrap_or("")
}

fn parse_note_id(raw: &str) -> Result<i64, String> {
    raw.trim()
        .parse::<i64>()
        .ok()
        .filter(|id| *id > 0)
        .ok_or_else(|| "Invalid note id.".to_string())
}

impl DataSource for LocalMindEngine {
    fn grants(&self) -> &str {
        GRANTS
    }

    fn query(&mut self, source: &str, _: &[Value]) -> Result<Value, DataError> {
        if RUST_SOURCES.contains(&source) {
            Err(DataError::Unavailable(
                "SQLite storage is unavailable during static bake".into(),
            ))
        } else {
            Err(DataError::UnknownSource(source.into()))
        }
    }

    fn answer(
        &mut self,
        store: &mut Store,
        source: &str,
        args: &[Value],
    ) -> Result<Answer, DataError> {
        match source {
            "list_notes" | "search_notes" | "get_context_for_ai" => {
                store.observe_external_read();
                Ok(Answer::Later(req_list_notes()))
            }
            "create_note" => {
                let title = arg_str(args, 0).trim();
                let content = arg_str(args, 1);
                let tags = parse_tags(arg_str(args, 2));
                if title.is_empty() && content.trim().is_empty() {
                    return Ok(reply_err("Write a title or note body before saving."));
                }
                let final_title = if title.is_empty() {
                    "Untitled Note"
                } else {
                    title
                };
                let now = unix_ms(store);
                Ok(Answer::Later(req_create_note(
                    final_title,
                    content,
                    &tags,
                    now,
                )))
            }
            "update_note" => {
                let id_raw = arg_str(args, 0);
                let title = arg_str(args, 1).trim();
                let content = arg_str(args, 2);
                let tags = parse_tags(arg_str(args, 3));
                if title.is_empty() && content.trim().is_empty() {
                    return Ok(reply_err("Note cannot be completely empty."));
                }
                let id = match parse_note_id(id_raw) {
                    Ok(id) => id,
                    Err(e) => return Ok(reply_err(e)),
                };
                let final_title = if title.is_empty() {
                    "Untitled Note"
                } else {
                    title
                };
                Ok(Answer::Later(req_update_note(
                    id,
                    final_title,
                    content,
                    &tags,
                )))
            }
            "delete_note" => {
                let id = match parse_note_id(arg_str(args, 0)) {
                    Ok(id) => id,
                    Err(e) => return Ok(reply_err(e)),
                };
                Ok(Answer::Later(req_delete_note(id)))
            }
            "seed_sample_notes" => {
                let now = unix_ms(store);
                Ok(Answer::Later(req_seed_sample_notes(now)))
            }
            _ => Err(DataError::UnknownSource(source.into())),
        }
    }

    fn parse(
        &mut self,
        _: &mut Store,
        source: &str,
        args: &[Value],
        outcome: Outcome,
    ) -> Result<Answer, DataError> {
        match source {
            "list_notes" => match decode_notes_outcome(outcome) {
                Ok(notes) => {
                    let values: Vec<Value> = notes
                        .iter()
                        .map(|n| to_contract_note(n, 0.0, make_snippet(&n.content, 120)).to_value())
                        .collect();
                    Ok(Answer::Now(Value::list(values)))
                }
                Err(err) => Err(DataError::Unavailable(err)),
            },
            "search_notes" => {
                let query = arg_str(args, 0);
                match decode_notes_outcome(outcome) {
                    Ok(notes) => {
                        let hits = if query.trim().is_empty() {
                            notes
                                .iter()
                                .map(|n| SearchHit {
                                    snippet: make_snippet(&n.content, 120),
                                    note: n.clone(),
                                    score: 0.0,
                                })
                                .collect()
                        } else {
                            SearchEngine::from_notes(&notes).search(query, 50)
                        };
                        let values: Vec<Value> = hits
                            .into_iter()
                            .map(|h| to_contract_note(&h.note, h.score, h.snippet).to_value())
                            .collect();
                        Ok(Answer::Now(Value::list(values)))
                    }
                    Err(err) => Err(DataError::Unavailable(err)),
                }
            }
            "get_context_for_ai" => {
                let question = arg_str(args, 0).trim();
                match decode_notes_outcome(outcome) {
                    Ok(notes) => {
                        let engine = SearchEngine::from_notes(&notes);
                        let mut hits = engine.search(question, 3);
                        // If a question uses generic wording with zero keyword hits, fall back to most recent notes.
                        if hits.is_empty() && !notes.is_empty() {
                            hits = notes
                                .iter()
                                .take(3)
                                .map(|n| SearchHit {
                                    snippet: make_snippet(&n.content, 120),
                                    note: n.clone(),
                                    score: 0.1,
                                })
                                .collect();
                        }
                        let (context_text, sources) = build_ai_context(&hits);
                        let matched_count = sources.len() as f64;
                        Ok(Answer::Now(
                            AiContext {
                                question: question.to_string(),
                                context_text,
                                sources,
                                matched_count,
                            }
                            .to_value(),
                        ))
                    }
                    Err(err) => Err(DataError::Unavailable(err)),
                }
            }
            "create_note" => match decode_created_id(outcome) {
                Ok(id) => Ok(reply_ok(id)),
                Err(err) => Ok(reply_err(err)),
            },
            "update_note" | "delete_note" => match decode_changes(outcome) {
                Ok(0) => Ok(reply_err("Note was not found.")),
                Ok(_) => Ok(reply_ok(arg_str(args, 0).to_string())),
                Err(err) => Ok(reply_err(err)),
            },
            "seed_sample_notes" => match decode_changes(outcome) {
                Ok(_) => Ok(reply_ok("seeded".to_string())),
                Err(err) => Ok(reply_err(err)),
            },
            _ => Err(DataError::UnknownSource(source.into())),
        }
    }
}
