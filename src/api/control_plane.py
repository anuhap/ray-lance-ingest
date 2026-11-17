import uuid
from typing import Dict, List, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.coordinator.scheduler import DistributedIngestionCoordinator

app = FastAPI(
    title="Ray-Lance-Ingest Control Plane",
    description="Distributed AI data curation, server-side filtering, and self-healing ingestion API",
    version="1.0.0",
)

# Active coordinator & job state registry
COORDINATOR: Optional[DistributedIngestionCoordinator] = None
JOB_HISTORY: Dict[str, Dict[str, Any]] = {}


class DocumentPayload(BaseModel):
    doc_id: str
    text: str
    source: str = "api"
    timestamp: Optional[int] = None


class IngestionJobRequest(BaseModel):
    records: List[DocumentPayload]
    min_words: int = Field(default=20, ge=1)
    inject_transient_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class SafeguardUpdateRequest(BaseModel):
    max_failure_rate: float = Field(..., gt=0.0, le=1.0)
    reset_if_healthy: bool = True


def get_coordinator() -> DistributedIngestionCoordinator:
    global COORDINATOR
    if COORDINATOR is None:
        COORDINATOR = DistributedIngestionCoordinator(
            db_uri="./data/api_lancedb_store",
            num_workers=2,
            batch_size=100,
            lsh_threshold=0.85,
            max_failure_rate=0.15,
        )
    return COORDINATOR


@app.post("/jobs/submit")
def submit_ingestion_job(request: IngestionJobRequest) -> Dict[str, Any]:
    coord = get_coordinator()
    if coord.circuit_breaker.state == "OPEN":
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Rollout halted by circuit breaker safeguard",
                "circuit_breaker": coord.circuit_breaker.get_status(),
            },
        )

    job_id = str(uuid.uuid4())[:8]
    raw_dicts = [rec.model_dump(exclude_none=True) for rec in request.records]
    summary = coord.run_ingestion_stream(
        raw_dicts,
        min_words=request.min_words,
        inject_transient_rate=request.inject_transient_rate,
    )
    JOB_HISTORY[job_id] = summary
    return {"job_id": job_id, "summary": summary}


@app.get("/health/rollout")
def get_rollout_health() -> Dict[str, Any]:
    coord = get_coordinator()
    return {
        "circuit_breaker": coord.circuit_breaker.get_status(),
        "total_jobs_executed": len(JOB_HISTORY),
    }


@app.patch("/health/safeguards")
def update_rollout_safeguards(request: SafeguardUpdateRequest) -> Dict[str, Any]:
    """
    Dynamically updates the rollout failure threshold and recalculates circuit breaker
    health status when safeguards are modified.
    """
    coord = get_coordinator()
    updated_status = coord.circuit_breaker.update_safeguard(
        new_max_failure_rate=request.max_failure_rate,
        reset_if_healthy=request.reset_if_healthy,
    )
    return {
        "message": "Safeguard threshold updated and health status recalculated",
        "circuit_breaker": updated_status,
    }