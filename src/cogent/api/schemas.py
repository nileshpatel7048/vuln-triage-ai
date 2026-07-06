"""Request/response schemas for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class RetrieveRequest(BaseModel):
    query: str
    k: int = 5
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")


class RemediateRequest(BaseModel):
    cve_id: str | None = None
    query: str | None = None
    top_k: int = 5
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")
    use_llm: bool = True

    @model_validator(mode="after")
    def _need_one(self):
        if not self.cve_id and not self.query:
            raise ValueError("provide either cve_id or query")
        return self


class MitigateAssetRequest(BaseModel):
    asset_id: str
    top_vulns: int = 5
    use_llm: bool = True
