# Environment Reset Guide

This project exports a Llama 3.2 3B ONNX model and builds a Chroma vector store from PDFs for Retrieval-Augmented Generation. Use this guide (or `agents/reset_env.py`) to reset everything cleanly.

## Artifacts
| Artifact | Path | How it's produced |
|----------|------|-------------------|
| Vector DB | `./agents/db` | `agents/ingestion.py` (Chroma persist) |
| ONNX Model | `./agents/onnx_llama_3b` | `agents/load_model.py` (optimum export) |
| HF Cache | `~/.cache/huggingface` | Automatic when downloading models/tokenizers |

## Quick Automated Reset
Dry run first:
```
python agents/reset_env.py --all --dry-run --verbose
```
Full wipe + re-export model + re-ingest:
```
python agents/reset_env.py --full --yes --verbose
```
Selective examples:
```
# Only rebuild vector DB
python agents/reset_env.py --db --reingest --yes

# Delete ONNX and rebuild it (keep DB)
python agents/reset_env.py --onnx --export-model --yes

# Prune HF cache but keep 3 most recent repos
python agents/reset_env.py --prune-cache --keep-large 3 --yes
```

## Manual Step-by-Step (PowerShell)
```
# 1. Optional: recreate virtual env
python -m venv .venv
./.venv/Scripts/Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# 2. Stop any running processes using the model/DB
# (Close Python shells running retrieval)

# 3. Remove artifacts
Remove-Item -Recurse -Force agents/db -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force agents/onnx_llama_3b -ErrorAction SilentlyContinue
# (Optional) Clear HF cache
Remove-Item -Recurse -Force "$HOME/.cache/huggingface" -ErrorAction SilentlyContinue

# 4. Recreate ONNX model
python agents/load_model.py

# 5. Re-ingest PDFs
python agents/ingestion.py

# 6. Test retrieval
python agents/retrieval.py
```

## Validation Checklist
- `agents/onnx_llama_3b/model.onnx` exists and size > 0
- `agents/db/chroma.sqlite3` recreated
- Retrieval script prints an answer and source docs

## Tips
- If GPU OOM, export with lower precision (add `--fp16` style adjustments; see optimum docs) or change device to CPU.
- For reproducibility, pin model revision: `model_id = "meta-llama/Llama-3.2-3B@<commit_sha>"`.
- To avoid repeated downloads in CI, set `HF_HOME` env to a cached volume.

## Troubleshooting
| Symptom | Fix |
|---------|-----|
| CUDA provider missing | Ensure onnxruntime-gpu installed and compatible CUDA toolkit / drivers. |
| Tokenizer not found offline | Run once online; then `--cache` deletion removes it, so re-download will require connectivity. |
| Empty retrieval results | Confirm PDFs loaded (print count) and embeddings model same in ingestion & retrieval. |
| Slow first query | Warm-up ONNX session: run a dummy generation after loading. |

## Warm-up Example
Add after pipeline creation:
```python
_ = text_gen_pipeline("Hello", max_new_tokens=1)
```

---
Use `python agents/reset_env.py -h` for the live flag list.
