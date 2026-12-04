"""Environment self-check.

Run `python -m contract_checker.doctor` after installing. The Streamlit app
shows the same checks in its sidebar so a missing piece is obvious.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import subprocess
import sys
from dataclasses import dataclass

from .config import settings


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    required: bool = True  # False = only needed for a later pipeline step


def _check_python() -> Check:
    v = sys.version_info
    ok = (3, 11) <= (v.major, v.minor) < (3, 14)
    return Check("Python", ok, f"{v.major}.{v.minor}.{v.micro}", "Use Python 3.11–3.13")


def _check_tesseract() -> Check:
    cmd = settings.tesseract_cmd or shutil.which("tesseract")
    if not cmd:
        return Check(
            "Tesseract OCR",
            False,
            "binary not found",
            "brew install tesseract tesseract-lang  (or set TESSERACT_CMD in .env)",
        )
    try:
        out = subprocess.run(
            [cmd, "--list-langs"], capture_output=True, text=True, timeout=20, check=False
        )
        langs = {ln.strip() for ln in (out.stdout + out.stderr).splitlines()}
    except Exception as exc:  # noqa: BLE001
        return Check("Tesseract OCR", False, f"could not run {cmd}: {exc}")
    lang = settings.tesseract_lang
    if lang not in langs:
        return Check(
            "Tesseract OCR",
            False,
            f"found {cmd}, but language pack '{lang}' is missing",
            "brew install tesseract-lang",
        )
    return Check("Tesseract OCR", True, f"{cmd} with '{lang}'")


def _check_import(module: str, label: str, fix: str, dist: str | None = None) -> Check:
    try:
        importlib.import_module(module)
        try:
            version = importlib.metadata.version(dist or module)
        except importlib.metadata.PackageNotFoundError:
            version = ""
        return Check(label, True, version)
    except Exception as exc:  # noqa: BLE001
        return Check(label, False, str(exc).splitlines()[0], fix)


def _check_spacy_model() -> Check:
    try:
        import spacy

        name = settings.spacy_model
        if spacy.util.is_package(name):
            return Check("spaCy German model", True, name)
        return Check(
            "spaCy German model",
            False,
            f"{name} not installed",
            "uv sync  (the model wheel is a project dependency)",
        )
    except Exception as exc:  # noqa: BLE001
        return Check("spaCy German model", False, str(exc).splitlines()[0])


def _check_embedding_model() -> Check:
    name = settings.embedding_model
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(name, "config.json")
        if isinstance(cached, str):
            return Check("Embedding model (local)", True, f"{name} cached", required=False)
        return Check(
            "Embedding model (local)",
            False,
            f"{name} not downloaded yet",
            "make index  (downloads the model on first use)",
            required=False,
        )
    except Exception as exc:  # noqa: BLE001
        return Check("Embedding model (local)", False, str(exc).splitlines()[0], required=False)


def _check_openrouter_key() -> Check:
    key = settings.openrouter_api_key
    if not key:
        return Check(
            "OpenRouter API key",
            False,
            "OPENROUTER_API_KEY is empty",
            "cp .env.example .env and paste your key",
        )
    masked = key[:6] + "…" + key[-4:] if len(key) > 12 else "set"
    return Check("OpenRouter API key", True, f"{masked}, model {settings.openrouter_model}")


def _check_corpus() -> Check:
    files = list(settings.laws_processed_dir.glob("*.jsonl"))
    if not files:
        return Check(
            "Law corpus",
            False,
            "no processed statutes yet",
            "make laws",
            required=False,
        )
    return Check("Law corpus", True, f"{len(files)} statute file(s)", required=False)


def _check_index() -> Check:
    try:
        import chromadb

        from .rag.store import collection_name

        name = collection_name(settings.chroma_collection, settings.contract_type)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        if not any(c.name == name for c in client.list_collections()):
            return Check("Vector index", False, "empty", "make index", required=False)
        col = client.get_collection(name, embedding_function=None)
        emb = (col.metadata or {}).get("embedder", "?")
        return Check("Vector index", True, f"{col.count()} chunks ({emb})", required=False)
    except Exception as exc:  # noqa: BLE001
        return Check("Vector index", False, str(exc).splitlines()[0], required=False)


def run_checks() -> list[Check]:
    settings.ensure_dirs()
    return [
        _check_python(),
        _check_tesseract(),
        _check_import("pymupdf", "PyMuPDF", "uv sync"),
        _check_import("presidio_analyzer", "Presidio", "uv sync", dist="presidio-analyzer"),
        _check_spacy_model(),
        _check_import("chromadb", "ChromaDB", "uv sync"),
        _check_import(
            "sentence_transformers",
            "sentence-transformers",
            "uv sync",
            dist="sentence-transformers",
        ),
        _check_embedding_model(),
        _check_openrouter_key(),
        _check_corpus(),
        _check_index(),
    ]


def main() -> int:
    checks = run_checks()
    width = max(len(c.name) for c in checks)
    failures = 0
    for c in checks:
        mark = "OK " if c.ok else ("!! " if c.required else "-- ")
        line = f"{mark} {c.name.ljust(width)}  {c.detail}"
        if not c.ok and c.fix:
            line += f"\n       fix: {c.fix}"
        print(line)
        failures += int(not c.ok and c.required)
    print()
    if failures:
        print(f"{failures} required check(s) failed.")
        return 1
    print("Environment ready. Optional items (--) are produced by later steps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
