"""Central configuration.

Everything is read from environment variables or the project's `.env` file.
Only the OpenRouter settings concern a remote service; every other component
(OCR, redaction, embeddings, vector store) runs on this machine.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Remote LLM (OpenRouter). This is the ONLY network call that ever
    # carries contract text, and it only ever receives redacted text.
    # ------------------------------------------------------------------
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4.1-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2500
    # Optional: shown on openrouter.ai dashboards, not required.
    openrouter_app_name: str = "contract-checker"
    # Language of the model's reasoning ('en' or 'de'); statute quotes stay German.
    answer_language: str = "en"
    # Safety valve for the tool-calling loop (LLM round-trips per clause).
    max_tool_iterations: int = 14  # was 10; the read-first rules add steps
    # Clauses analysed at the same time (each is one model conversation).
    max_parallel_clauses: int = 4
    # Start the UI with developer details (environment, tokens, tool traces) visible.
    dev_mode: bool = False

    # ------------------------------------------------------------------
    # Optional tracing (Langfuse). Off while the keys are empty. Only redacted text is
    # traced. LANGFUSE_HOST points at a self-hosted server; empty means Langfuse cloud.
    # ------------------------------------------------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # ------------------------------------------------------------------
    # Local models
    # ------------------------------------------------------------------
    embedding_model: str = "BAAI/bge-m3"
    spacy_model: str = "de_core_news_lg"
    tesseract_lang: str = "deu"
    # Set if the tesseract binary is not on PATH (e.g. /opt/homebrew/bin/tesseract).
    tesseract_cmd: str | None = None
    # Render scanned PDF pages at this DPI before OCR.
    ocr_dpi: int = 300

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    contract_type: str = "tenancy"  # which law corpus to search
    top_k: int = 8  # provisions retrieved per clause
    chroma_collection: str = "german_law"

    # Derived paths ------------------------------------------------------
    @property
    def laws_raw_dir(self) -> Path:
        return self.data_dir / "laws" / "raw"

    @property
    def laws_processed_dir(self) -> Path:
        return self.data_dir / "laws" / "processed"

    @property
    def caselaw_raw_dir(self) -> Path:
        return self.data_dir / "caselaw" / "raw"

    @property
    def caselaw_processed_dir(self) -> Path:
        return self.data_dir / "caselaw" / "processed"

    @property
    def sessions_db(self) -> Path:
        """LangGraph checkpoints (saved analyses and chats). Redacted text only."""
        return self.data_dir / "sessions.sqlite"

    @property
    def memory_db(self) -> Path:
        """Long-term memory: settings, summaries of past contracts, feedback. Redacted only."""
        return self.data_dir / "memory.sqlite"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    def ensure_dirs(self) -> None:
        for d in (self.laws_raw_dir, self.laws_processed_dir, self.chroma_dir, self.samples_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
