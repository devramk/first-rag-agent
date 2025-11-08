#!/usr/bin/env python
"""Environment / artifact reset utility for local RAG + ONNX Llama setup.

Usage examples:
  python agents/reset_env.py --all --yes --export-model --reingest
  python agents/reset_env.py --db --onnx --yes
  python agents/reset_env.py --cache --dry-run

Key artifacts:
  - Chroma vector DB: ./db
  - Exported ONNX model: ./onnx_llama_3b
  - Hugging Face cache: (user cache dir) e.g. %USERPROFILE%/.cache/huggingface

Flags:
  --db            Remove Chroma vector store directory
  --onnx          Remove ONNX model export directory
  --cache         Clear (or prune) local Hugging Face cache
  --all           Shorthand for --db --onnx
  --full          Shorthand for --all --cache --export-model --reingest
  --export-model  Re-run agents/load_model.py after deletions
  --reingest      Re-run agents/ingestion.py after deletions
  --dry-run       Show what would be deleted without doing it
  --yes           Skip interactive confirmations
  --prune-cache   Use huggingface_hub scan + delete unused (safer than full wipe)
  --keep-large N  Keep the N most recently accessed HF repos when pruning
  --verbose       Extra logging

Exit codes:
  0 success, 1 failure.
"""
from __future__ import annotations
import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import List

try:
    from huggingface_hub import scan_cache_dir  # type: ignore
except Exception:  # pragma: no cover
    scan_cache_dir = None

DB_DIR = Path('./db')
ONNX_DIR = Path('./onnx_llama_3b')

# Hugging Face default cache locations (Windows / cross platform)
HF_CACHE = Path.home() / '.cache' / 'huggingface'

BANNER = '=' * 70

def log(msg: str, *, verbose: bool = True):
    if verbose:
        print(msg)

def confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N]: ").strip().lower() in {'y','yes'}
    except EOFError:
        return False

class DeletionPlan:
    def __init__(self):
        self.paths: List[Path] = []
        self.cache_entries: List[str] = []  # textual descriptions for pruning

    def describe(self):
        if not self.paths and not self.cache_entries:
            print("Nothing scheduled for deletion.")
            return
        print("Planned deletions:")
        for p in self.paths:
            print(f"  DIR  {p}")
        for c in self.cache_entries:
            print(f"  HF   {c}")


def safe_rmtree(path: Path, dry_run: bool, verbose: bool):
    if not path.exists():
        log(f"(skip) {path} does not exist", verbose=verbose)
        return
    if dry_run:
        log(f"[dry-run] Would remove directory: {path}", verbose=verbose)
        return
    log(f"Removing directory: {path}", verbose=verbose)
    shutil.rmtree(path, ignore_errors=True)


def prune_hf_cache(keep_recent: int, dry_run: bool, verbose: bool):
    if scan_cache_dir is None:
        log("huggingface_hub.scan_cache_dir unavailable; cannot prune cache.", verbose=verbose)
        return
    if not HF_CACHE.exists():
        log("Hugging Face cache directory not found; skipping prune.", verbose=verbose)
        return
    log(f"Scanning HF cache at {HF_CACHE} ...", verbose=verbose)
    snapshot = scan_cache_dir(HF_CACHE)
    # Sort repos by last access, keep the most recent N
    repos = sorted(snapshot.repos, key=lambda r: r.last_accessed, reverse=True)
    to_delete = repos[keep_recent:]
    if not to_delete:
        log("No repos to prune.", verbose=verbose)
        return
    for repo in to_delete:
        if dry_run:
            log(f"[dry-run] Would remove repo cache: {repo.repo_id}", verbose=verbose)
            continue
        log(f"Pruning repo cache: {repo.repo_id}", verbose=verbose)
        repo.delete()
    # Optionally clean orphaned blobs
    orphans = snapshot.scan_storage().blobs
    if orphans:
        for blob in orphans:
            if dry_run:
                log(f"[dry-run] Would remove orphan blob: {blob.sha}" , verbose=verbose)
            else:
                try:
                    (HF_CACHE / 'blobs' / blob.sha[:2] / blob.sha).unlink(missing_ok=True)  # type: ignore[arg-type]
                except Exception:
                    pass


def full_cache_wipe(dry_run: bool, verbose: bool):
    if not HF_CACHE.exists():
        log("HF cache directory already absent.", verbose=verbose)
        return
    safe_rmtree(HF_CACHE, dry_run, verbose)


def run_script(path: Path, verbose: bool) -> int:
    if not path.exists():
        log(f"Cannot run missing script: {path}", verbose=verbose)
        return 1
    log(f"Executing: {path}", verbose=verbose)
    start = time.time()
    code = sys.executable
    import subprocess
    proc = subprocess.run([code, str(path)], capture_output=True, text=True)
    if verbose or proc.returncode != 0:
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
    log(f"Script finished in {time.time()-start:.1f}s (exit {proc.returncode})", verbose=verbose)
    return proc.returncode


def parse_args():
    p = argparse.ArgumentParser(description="Reset local AI agent artifacts.")
    g = p.add_mutually_exclusive_group()
    g.add_argument('--all', action='store_true', help='Reset DB + ONNX model')
    g.add_argument('--full', action='store_true', help='Full pipeline: all + cache + export + reingest')

    p.add_argument('--db', action='store_true', help='Delete Chroma DB directory')
    p.add_argument('--onnx', action='store_true', help='Delete ONNX model directory')
    p.add_argument('--cache', action='store_true', help='Delete entire Hugging Face cache directory')
    p.add_argument('--prune-cache', action='store_true', help='Prune unused HF cache entries (safer)')
    p.add_argument('--keep-large', type=int, default=2, help='When pruning, keep N most recently accessed repos')

    p.add_argument('--export-model', action='store_true', help='Re-run load_model.py after deletion')
    p.add_argument('--reingest', action='store_true', help='Re-run ingestion.py after deletion')

    p.add_argument('--dry-run', action='store_true', help='Show planned actions only')
    p.add_argument('--yes', action='store_true', help='Assume yes for confirmations')
    p.add_argument('--verbose', action='store_true', help='Verbose logging')

    return p.parse_args()


def main():
    args = parse_args()

    # Expand convenience flags
    if args.full:
        args.all = True
        args.cache = True
        args.export_model = True
        args.reingest = True

    if args.all:
        args.db = True
        args.onnx = True

    plan = DeletionPlan()

    if args.db:
        plan.paths.append(DB_DIR)
    if args.onnx:
        plan.paths.append(ONNX_DIR)
    if args.cache:
        plan.paths.append(HF_CACHE)

    print(BANNER)
    print("RESET PLAN")
    plan.describe()
    if args.prune_cache and not args.cache:
        print(f"Will prune HF cache (keeping {args.keep_large} most recent repos).")
    print(BANNER)

    if not args.yes and not args.dry_run:
        if not confirm("Proceed with deletions?"):
            print("Aborted by user.")
            return 0

    # Perform deletions
    for p in plan.paths:
        if p == HF_CACHE and args.cache:
            full_cache_wipe(args.dry_run, args.verbose)
        else:
            safe_rmtree(p, args.dry_run, args.verbose)

    if args.prune_cache and not args.cache:
        prune_hf_cache(args.keep_large, args.dry_run, args.verbose)

    # Post steps
    if args.export_model:
        rc = run_script(Path('agents') / 'load_model.py', args.verbose)
        if rc != 0:
            print("Model export failed; aborting further steps.", file=sys.stderr)
            return rc

    if args.reingest:
        rc = run_script(Path('agents') / 'ingestion.py', args.verbose)
        if rc != 0:
            print("Ingestion failed.", file=sys.stderr)
            return rc

    print("Done.")
    return 0

if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
