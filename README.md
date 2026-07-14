# NEURO — Local AI Companion

A fully offline, personality-driven AI companion (snarky "Neuro-sama"-style)
that runs on your own machine via **llama.cpp** (`llama-cpp-python`). It swaps
between several small quantized GGUF models for different jobs, and keeps
persistent memory, mood state, a knowledge base, and tool access across sessions.

The repo has two halves:

- **Runtime** — the live companion you talk to (`main.py` + subsystems).
- **Training** — how the personality model is built from datasets (SFT + DPO).

---

## Runtime

Start it:

```bash
python main.py
```

You get a REPL (`[Waldo] >`). Type `status` for system stats, `exit`/`quit` to leave.
On shutdown the "librarian" model archives and summarizes the session.

### How a turn flows

```
user input
   -> VADReflex        # reads emotional tone (valence/arousal/dominance)
   -> Orchestrator     # routes: casual chat vs. multi-step task
   -> ModelManager     # loads the right GGUF, one at a time (VRAM-aware)
   -> Memory + KB      # pulls relevant history / knowledge for context
   -> response
```

### The models (`config.json`)

Only one is loaded at a time; `ModelManager` swaps them as needed.

| Role         | Purpose                                   | Notes                    |
|--------------|-------------------------------------------|--------------------------|
| `soul`       | Personality / conversation (fine-tuned)   | Stays loaded, temp 1.1   |
| `classifier` | Intent routing (CHAT / SIMPLE / COMPLEX)  | Loaded on demand         |
| `planner`    | Multi-step workflow planning              | Qwen2.5-3B               |
| `librarian`  | Memory consolidation + session summaries  | Qwen2.5-3B               |

Edit `config.json` to point `path` at your local `.gguf` files, tune personality
traits (sass, curiosity, patience...), memory limits, and toggle TTS.

### Subsystems

| Area                  | What it does                                              |
|-----------------------|----------------------------------------------------------|
| `orchestrator/`       | Turn routing, task vs. chat decisions, concurrency       |
| `model_manager/`      | Loads/unloads GGUF models, manages VRAM                   |
| `memory_management/`  | Short/long-term memory, user bio, knowledge base, context |
| `reasoning/`          | Reasoning engine (v2 is current)                         |
| `vad/`                | Voice activity detection + emotional (VAD) reflex        |
| `graph/`              | Knowledge-graph build / ingest / query / viz             |
| `vector_brain.py`     | Vector store / embeddings (`all-MiniLM-L6-v2`)           |
| `tools/`              | Tool registry: web, system, media, dev actions           |
| `system_pulse.py`     | Live host telemetry (CPU, active window, etc.)           |

---

## Training

The personality (`soul`) model is a **Qwen2.5-1.5B-Instruct** base, fine-tuned
with **QLoRA (4-bit)** via `peft` + `trl`, then merged and quantized to GGUF for
llama.cpp inference.

### Pipeline

1. **Prep data** — `prep_*.py`, `prepare_dataset.py`, `clean_dataset.py`,
   `filter_dataset.py`, `merge_dataset.py` build the training `.jsonl` from raw sources.
2. **Loss masking** — `soul_masking.py` masks non-assistant tokens so only the
   personality's replies contribute to loss.
3. **SFT** — `train.py` (base fine-tune) / `train_skills.py` (continue from a prior adapter).
4. **DPO** (`dpo/`) — preference tuning: `generate_pair.py` / `self_play.py` create
   pairs, `prep_dpo_dataset.py` + `merge_dpo.py` assemble them, `dpo_train.py` trains.
5. **Merge + export** — `merge_model*.py`, `merge_finalize.py`, `merge_executor_model.py`
   fold the adapter into the base, then quantize to `.gguf` (q4_k_m) for the runtime.

Key config lives at the top of each training script (`MODEL_NAME`, `OUTPUT_DIR`,
`DATASET_FILE`). Outputs are written under `D:/AI_Training/`.

### Dataset formats

**SFT — `neuro_complete_training.jsonl`** (single-turn; an intermediate, not the final set).
Instruction carries the VAD tag + a persona note; `input` is the user line, `output` is Neuro's reply:

```json
{"instruction": "[VAD: 0.4, 0.2, 0.7] [Neuro-sama being sassy and confident about writing]",
 "input": "Well, I'll be waiting for you, just come up when you're done.",
 "output": "Oh, you'll be waiting? Well, *I'll* be busy crafting literary masterpieces..."}
```

**DPO — `dpo/dpo_output/neuro_deep_conversation.jsonl`** (multi-turn preference pairs).
`prompt` embeds a persona header + `=== CONVERSATION HISTORY ===` + `=== CURRENT TURN ===`,
with a `chosen` (deep) vs. `rejected` (shallow) reply and rich metadata for filtering/analysis:

```json
{"prompt": "You are Neuro (...). ... === CURRENT TURN === \nUser: ...\nNeuro:",
 "chosen": "...deep, in-character reply...", "rejected": "...shallow reply...",
 "chosen_score": 0.535, "rejected_score": 0.36,
 "chosen_type": "deep", "rejected_type": "shallow",
 "depth_metrics": {"chosen_depth": 0.55, "rejected_depth": 0.3, ...},
 "neuro_vad": {"V": 0.5, "A": 0.4, "D": 0.6},
 "conversation_id": 1, "turn_number": 2, "user_message": "..."}
```

**TTS — `metadata.csv`** (Piper voice training, LJSpeech-style `wav|transcript`).
Built by `prep_audio_csv.py` from isolated Neuro vocal clips:

```
1_full_neuro_only_(Vocals)_1.wav|Give me a new piece you want to know so you have to do that.
1_full_neuro_only_(Vocals)_10.wav|Ladies and gentlemen, please cast your votes.
```

### ⚠️ Lost data / known gaps

The `D:/` drive holding `D:/AI_Training/` **failed and is unrecoverable** (dead in BIOS),
lost around the time of the Colab voice-training attempt. As a result:

- **`soul_train_ready_v3.jsonl`** — the *finalized* SFT dataset (the masked, chat-formatted
  version consumed by `train.py` / `soul_masking.py`) is **gone**. `neuro_complete_training.jsonl`
  in this repo is an earlier single-turn version, not the final one.
- The trained artifacts under `D:/AI_Training/` (adapters, merged models, the `.gguf` files
  referenced in `config.json`, the Chroma/memory DBs, the Piper voice `.onnx`) are **gone** too.
- To run again you'll need to **re-prepare datasets and re-train**, then repoint the absolute
  paths in `config.json` and the training scripts. The DPO deep-conversation set and
  `metadata.csv` in this repo survived and are reusable starting points.

---

## Revival runbook (rebuild from scratch)

Everything below was reconstructed from the path constants hard-coded at the top of each
script. All I/O currently lives under `D:/AI_Training/` — **create that folder (or edit the
constants to a new location) before starting.** Steps assume the `soul` (personality) model;
the classifier/planner/librarian in `config.json` are off-the-shelf Qwen GGUFs you can just
re-download.

### Stage 1 — Rebuild the SFT dataset (`soul_train_ready_v3.jsonl`)

| # | Script | In → Out |
|---|--------|----------|
| 1 | `prepare_dataset.py` | raw MELD/PELD/parquet under `raw_data/` → `master_dataset.jsonl` |
| 2 | *(missing step — see note)* | `master_dataset.jsonl` → `neuro_vad_train_v2.jsonl` |
| 3 | `clean_dataset.py` | `neuro_vad_train_v2.jsonl` → `..._v2_cleaned.jsonl` |
| 4 | `filter_dataset.py` | cleaned → `soul_v3_ready.jsonl` (dedup, target ~7500) |
| 5 | `prep_additional_dataset.py` | (generated) → `proactive_nudges.jsonl` |
| 6 | `merge_finalize.py` | `soul_v3_ready.jsonl` + `proactive_nudges.jsonl` → `NEURO_JARVIS_SOUL_FINAL.jsonl` |
| 7 | `prep_new_dataset.py` | `NEURO_JARVIS_SOUL_FINAL.jsonl` → `neuro_vad_train_multi_turn_v2.jsonl` (rewrites to `<|system|>/<|user|>/<|assistant|>` chat text) |
| 8 | `soul_masking.py` | `neuro_vad_train_multi_turn_v2.jsonl` → **`soul_train_ready_v3.jsonl`** (masks non-assistant tokens) |

> ⚠️ **Gap at step 2:** no script in the repo maps `master_dataset.jsonl` →
> `neuro_vad_train_v2.jsonl` (the VAD-tagging / persona-rewrite pass). That generator lived on
> the lost drive. You'll need to recreate it — likely an LLM rewrite pass that adds the
> `[VAD: v,a,d]` + persona tags, matching the `neuro_complete_training.jsonl` shape that
> survived. Steps 5 and 7 (`prep_*`) also call an external LLM API (Gemini) — set that key.

### Stage 2 — SFT train + export to GGUF

1. `python train.py` — QLoRA 4-bit on `Qwen/Qwen2.5-1.5B-Instruct` using
   `soul_train_ready_v3.jsonl`; writes the adapter to `checkpoints_v3/` (rename/point to
   `final_adapter` for the next step).
2. `python merge_model.py` — folds `final_adapter` into the base → `merged_jarvis_model_v2/`.
3. **Convert to GGUF with llama.cpp** (not a repo script):
   ```bash
   python llama.cpp/convert_hf_to_gguf.py D:/AI_Training/merged_jarvis_model_v2 \
     --outfile D:/AI_Training/neuro_v2-f16.gguf --outtype f16
   ./llama-quantize D:/AI_Training/neuro_v2-f16.gguf \
     D:/AI_Training/neuro_v2-q4_k_m.gguf Q4_K_M
   ```

### Stage 3 — DPO polish (produces the `soul` model in `config.json`)

1. `python dpo/self_play.py` — uses the Stage-2 GGUF + Gemini to generate `conversations.jsonl`.
   *(You can skip regenerating and reuse the surviving
   `dpo/dpo_output/neuro_deep_conversation.jsonl`.)*
2. `python dpo/generate_pair.py` — `conversations.jsonl` → `dpo_output/neuro_deep_conversation.jsonl`
   (scored chosen/rejected pairs).
3. `python dpo/dpo_train.py` — DPO (Unsloth) on that file → `neuro_dpo_final/` adapter.
4. `python dpo/merge_dpo.py` — merge, then GGUF-quantize to **`neuro_dpo_q4_k_m.gguf`**.

### Stage 4 — Wire it back up

- Point `config.json` → `models.soul.path` at `neuro_dpo_q4_k_m.gguf`, and re-download the
  classifier/planner/librarian Qwen GGUFs to their configured paths.
- Update the `memory`/`knowledge_path` paths to a live drive (the old Chroma/SQLite DBs are gone
  — they'll rebuild empty on first run).
- `python main.py`.

> **Voice (optional):** `metadata.csv` + the Neuro vocal `.wav` clips retrain the Piper voice
> (the Colab attempt). Re-run that to regenerate `piper_neuro_voice.onnx`, then set
> `tts.enabled: true`.

---

## Requirements

- Python 3.10+ (Windows; paths assume a `D:/AI_Training/` model directory)
- `llama-cpp-python` (GPU build recommended) for runtime
- `torch`, `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes` for training
- `chromadb`, `sentence-transformers` for memory/knowledge
- Your quantized `.gguf` models placed where `config.json` points

> Paths in `config.json` and the training scripts are absolute (`D:/AI_Training/...`).
> Update them for your machine before running.

---

## Layout

```
main.py              # runtime entry point (async REPL)
config.json          # models, personality, memory, TTS, system settings
orchestrator/        # turn routing
model_manager/       # GGUF load/unload
memory_management/   # memory, bio, knowledge base, context optimizer
reasoning/ vad/ graph/ tools/
train.py train_skills.py soul_masking.py   # SFT
dpo/                 # preference tuning
prep_*.py clean_*.py filter_*.py merge_*.py  # dataset tooling
```
