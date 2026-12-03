# LocalMind

**Cross-platform AI Voice & Note Assistant built with [Expo Exact](https://github.com/expo/exact), Rust, and OpenAI-compatible RAG.**

LocalMind combines a memory-safe Rust local storage & inverted search engine (`< 1 ms` across 500 notes), an OpenAI-compatible AI & RAG pipeline with graceful offline fallback, native `@exact/speech-recognition` voice capture, and a responsive declarative `.contract` UI targeting Web, Desktop, and Android.

---

## Screenshots

### Desktop / Web — 3-Pane Split Workspace (Light & Dark)

| Summarize & Action Items (Light) | Ask My Notes RAG (Dark) |
|---|---|
| ![Desktop Summarize Light](docs/screenshots/desktop-summarize-light.png) | ![Desktop Ask My Notes Dark](docs/screenshots/desktop-rag-dark.png) |

### Mobile — Bottom Navigation Tabs (`390×844`)

| Notes Vault | Ask My Notes (RAG) |
|---|---|
| ![Mobile Notes Light](docs/screenshots/mobile-notes-light.png) | ![Mobile Ask AI Light](docs/screenshots/mobile-ask-light.png) |

---

## Architecture

LocalMind uses Exact's mixed Rust + TypeScript `DataSource` architecture (`app.json` → `rust.data`), compiling the Rust core to WebAssembly for Web and native libraries for Desktop/Android:

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Declarative Contract UI (app.contract + app.forma)                  │
│  • Desktop/Web (>= 820px): Sidebar + Editor + AI Assistant Panel     │
│  • Mobile (< 820px): Bottom Tabs (Notes, Ask AI, Settings)           │
│  • Native Speech Capture: @exact/speech-recognition + text fallback  │
└───────────────┬──────────────────────────────────┬───────────────────┘
                │ RUST_SOURCES                     │ TypeScriptSources
                ▼                                  ▼
┌───────────────────────────────┐  ┌───────────────────────────────────┐
│  Rust Core Engine (rust/)     │  │  AI Integration Layer (app.ts)    │
│  • LocalMindEngine DataSource │  │  • OpenAI-compatible /chat/compl. │
│  • SQLite (app:/data/         │  │  • Presets: Gemini, OpenAI, Ollama│
│    localmind.db) + JSON       │  │  • Mock / Offline AI fallback     │
│  • Inverted BM25 + TF-IDF +   │  │  • summarize_note (TL;DR + TODOs) │
│    Semantic Concept Search    │  │  • ask_my_notes (Top-3 RAG)       │
└───────────────────────────────┘  └───────────────────────────────────┘
```

### 1. Rust Core Engine (`rust/`)
- **`rust/src/model.rs`**: `NoteRecord` (`id`, `title`, `content`, `tags`, `created_at`), tag parsing/formatting, and snippet generation.
- **`rust/src/search.rs`**: Pre-indexed inverted BM25 (`title` 3.0×, `tags` 2.5×, `content` 1.0×) + IDF + semantic concept cluster expansion + 64-bit character trigram Bloom similarity, with O(N) top-K selection. Benchmarked at **0.235 ms** average per query across 500 notes in debug tests.
- **`rust/src/store.rs`**: Portable SQLite queries/mutations (`app:/data/localmind.db`) + JSON snapshot serialization (`export_notes_json`, `import_notes_json`) + in-memory `NoteVault`.
- **`rust/src/lib.rs`**: Exposes `LocalMindEngine` (`exact_runner::DataSource`) and native functions (`create_note`, `list_notes`, `search_notes`, `delete_note`, `update_note`, `get_context_for_ai`, `seed_sample_notes`).

### 2. AI Integration Layer (`app.ts`)
- **Configurable OpenAI-compatible client**: Persisted settings for `API_KEY`, `BASE_URL`, and `MODEL` with one-tap presets for **Gemini** (`https://generativelanguage.googleapis.com/v1beta/openai`), **OpenAI** (`https://api.openai.com/v1`), and **Local Ollama** (`http://localhost:11434/v1`).
- **Graceful Offline / Mock Mode**: Works out of the box with zero API key or network connectivity, extracting TL;DR summaries, action-item checklists, and grounded top-3 citations locally.
- **Three AI Workflows**:
  1. **Summarize & Extract Action Items** (`summarize_note`)
  2. **Ask My Notes (RAG)** (`get_context_for_ai` in Rust → `ask_my_notes` in TypeScript with clickable citations)
  3. **Voice-to-Note Capture** (`@exact/speech-recognition` live dictation + quick transcript text fallback)

### 3. Declarative Contract UI (`app.contract` & `app.forma`)
- Responsive breakpoint via `exactViewport().width >= 820`.
- Adaptive Light, Dark, and System color schemes (`setScheme`) with accessible contrast tokens in `app.forma`.
- Deterministic `testId` and `aria-label` attributes on all interactive controls and inputs.

---

## Setup & Commands

### Prerequisites
- [Bun](https://bun.sh/) (`>= 1.4.2`)
- [Rustup](https://rustup.rs/) (`1.99.1` stable + `nightly-2026-08-21` via Exact setup)
- `expo/exact` cloned in `../exact` with `bun scripts/exact.mjs setup` completed

### Run & Verify

```bash
cd localmind

# Run Rust unit tests & 500-note <1ms search benchmark
cargo test --manifest-path .exact/shells/Cargo.toml -p localmind-data -- --nocapture

# Compile Contract + TypeScript + Forma check
bun exact.mjs contract build app.contract --json --errors-only
bun exact.mjs forma check .

# Launch live Web dev server
bun exact.mjs web

# Run End-to-End Contract tests (Desktop + Mobile)
bun exact.mjs test web

# Run full Exact verification pipeline (tests, Light/Dark, tree --ax, relaunch, 53px text scaling)
bun exact.mjs verify

# Run on Android (when an emulator/device is connected and Android SDK 37.2 is installed)
bun exact.mjs verify android
```
