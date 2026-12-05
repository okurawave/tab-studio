from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.domain.models import AnalysisJob
from app.routers.deps import get_jobs

router = APIRouter(prefix="/projects/{project_id}/jobs/{job_id}", tags=["jobs"])


@router.get("", response_model=AnalysisJob)
def get_job(project_id: str, job_id: str, request: Request) -> AnalysisJob:
    job = get_jobs(request).get(project_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
    return job


@router.get("/events")
async def job_events(project_id: str, job_id: str, request: Request) -> StreamingResponse:
    jobs = get_jobs(request)
    if jobs.get(project_id, job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")

    async def stream():
        cursor = 0
        while True:
            if await request.is_disconnected():
                break
            fresh, cursor, done = await asyncio.to_thread(jobs.board.wait_from, job_id, cursor, 15.0)
            for job in fresh:
                payload = job.model_dump_json(by_alias=True)
                yield f"event: progress\ndata: {payload}\n\n"
            if done:
                break

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/cancel", response_model=AnalysisJob)
def cancel_job(project_id: str, job_id: str, request: Request) -> AnalysisJob:
    job = get_jobs(request).cancel(project_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
    return job
