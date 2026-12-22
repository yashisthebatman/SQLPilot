"""Minimal FastAPI demo server for SQLPilot.

Endpoints:
  * ``GET  /health``    liveness + whether a model is loaded
  * ``POST /validate``  AST safety + schema grounding for arbitrary SQL
                        (works with no model loaded -- pure verifier)
  * ``POST /generate``  question + DDL -> completion + extracted SQL,
                        with latency telemetry (503 until a model is set)

Model loading is lazy: set ``SQLPILOT_MODEL_PATH`` to a merged checkpoint
(or adapter dir + ``SQLPILOT_BASE_MODEL``) and the app loads on startup.
Generation is serialized behind a lock -- one demo GPU serves one request
at a time rather than accepting work it cannot bound.

Run:
    pip install -e ".[serve,train]"
    SQLPILOT_MODEL_PATH=outputs/merged-best-fp16 \
        uvicorn sqlpilot.serving.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from sqlpilot.data.prompt_templates import build_prompt_text
from sqlpilot.verifier.ast_checks import is_readonly, parse_sql, validate_against_schema
from sqlpilot.verifier.rewards import extract_sql


class GenerateRequest(BaseModel):
    question: str
    ddl: str
    max_new_tokens: int = Field(default=256, ge=16, le=1024)


class GenerateResponse(BaseModel):
    completion: str
    sql: str | None
    latency_ms: float
    model_loaded: bool


class ValidateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    sql: str
    # JSON key stays "schema"; the attribute avoids shadowing BaseModel.schema.
    db_schema: dict[str, list[str]] | None = Field(default=None, alias="schema")


class ValidateResponse(BaseModel):
    parses: bool
    parse_error: str | None
    readonly: bool
    schema_ok: bool | None
    hallucinated_tables: list[str]
    hallucinated_columns: list[str]


class _ServerState:
    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.model_path: str | None = None
        self.lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self, model_path: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        from sqlpilot.training.common import load_tokenizer

        print(f"[sqlpilot-serve] loading {model_path}")
        self.tokenizer = load_tokenizer(model_path)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        self.model.eval()
        self.model_path = model_path

    def generate(self, question: str, ddl: str, max_new_tokens: int) -> tuple[str, float]:
        import torch

        prompt = build_prompt_text(question, ddl)
        device = next(self.model.parameters()).device
        encoded = self.tokenizer([prompt], return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        latency_ms = 1000.0 * (time.perf_counter() - start)
        generated = out[0][encoded["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text, latency_ms


def validate_sql(sql: str, schema: dict[str, list[str]] | None) -> ValidateResponse:
    """Pure verifier check shared by the endpoint and tests."""
    parsed = parse_sql(sql)
    readonly = bool(parsed.ok and is_readonly(parsed))
    schema_ok: bool | None = None
    hallucinated_tables: list[str] = []
    hallucinated_columns: list[str] = []
    if schema is not None and parsed.ok:
        check = validate_against_schema(parsed, schema)
        schema_ok = check.ok
        hallucinated_tables = list(check.hallucinated_tables)
        hallucinated_columns = list(check.hallucinated_columns)
    return ValidateResponse(
        parses=parsed.ok,
        parse_error=parsed.error,
        readonly=readonly,
        schema_ok=schema_ok,
        hallucinated_tables=hallucinated_tables,
        hallucinated_columns=hallucinated_columns,
    )


def create_app(model_path: str | None = None) -> FastAPI:
    """Build the app; model loads on startup if a path is configured."""
    state = _ServerState()
    resolved_path = model_path or os.environ.get("SQLPILOT_MODEL_PATH") or None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if resolved_path:
            state.load(resolved_path)
        yield

    app = FastAPI(title="SQLPilot", version="0.1.0", lifespan=lifespan)
    app.state.server = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": state.loaded,
            "model_path": state.model_path,
        }

    @app.post("/validate", response_model=ValidateResponse)
    def validate(request: ValidateRequest) -> ValidateResponse:
        return validate_sql(request.sql, request.db_schema)

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        if not state.loaded:
            raise HTTPException(
                status_code=503,
                detail="No model loaded. Set SQLPILOT_MODEL_PATH to a merged checkpoint.",
            )
        with state.lock:
            completion, latency_ms = state.generate(
                request.question, request.ddl, request.max_new_tokens
            )
        return GenerateResponse(
            completion=completion,
            sql=extract_sql(completion),
            latency_ms=round(latency_ms, 2),
            model_loaded=True,
        )

    return app


app = create_app()
