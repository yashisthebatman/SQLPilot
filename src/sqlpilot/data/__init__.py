"""Data preparation: Spider loading, db_id-disjoint splits, DDL serialization."""

from sqlpilot.data.prompt_templates import build_prompt_text, format_target
from sqlpilot.data.schema_utils import build_ddl, load_schema

__all__ = ["build_ddl", "build_prompt_text", "format_target", "load_schema"]
