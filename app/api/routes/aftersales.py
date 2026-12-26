"""Preview structured or natural-language aftersales requests."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sse_starlette import JSONServerSentEvent

from app.aftersales.schemas import (
    NodeProgress,
    PreviewRequest,
    PreviewResponse,
    ResumeWorkflow,
    WorkflowRevision,
    WorkflowSnapshot,
)
from app.aftersales.service import ProgressObserver
from app.api.dependencies import get_container
from app.core.exceptions import AppError
from app.services.container import AppContainer

router = APIRouter(prefix="/aftersales", tags=["aftersales"])
logger = logging.getLogger(__name__)


@router.post("/preview", response_model=PreviewResponse)
async def preview(
    payload: PreviewRequest, container: AppContainer = Depends(get_container)
) -> PreviewResponse:
    return await container.aftersale_preview_service.preview(payload)


@router.post("/workflows", response_model=WorkflowSnapshot, status_code=201)
async def start_workflow(
    payload: PreviewRequest, container: AppContainer = Depends(get_container)
) -> WorkflowSnapshot:
    return await container.aftersale_workflow_service.start(payload)


def _stream_workflow(
    run: Callable[[ProgressObserver], Awaitable[WorkflowSnapshot]],
) -> StreamingResponse:
    async def events() -> AsyncIterator[bytes]:
        updates: asyncio.Queue[NodeProgress | WorkflowSnapshot | str] = asyncio.Queue()

        async def worker() -> None:
            try:
                updates.put_nowait(await run(updates.put_nowait))
            except AppError as exc:
                updates.put_nowait(exc.message)
            except Exception:
                logger.exception("aftersales_workflow_failed")
                updates.put_nowait("售后任务暂时无法执行，请稍后重试。")

        task = asyncio.create_task(worker())
        try:
            while True:
                try:
                    update = await asyncio.wait_for(updates.get(), timeout=15)
                except TimeoutError:
                    yield b": keep-alive\r\n\r\n"
                    continue
                if isinstance(update, NodeProgress):
                    yield JSONServerSentEvent(
                        {"event": "progress", "data": update.model_dump()}
                    ).encode()
                elif isinstance(update, WorkflowSnapshot):
                    yield JSONServerSentEvent(
                        {"event": "workflow", "data": update.model_dump(mode="json")}
                    ).encode()
                    return
                else:
                    yield JSONServerSentEvent({"event": "error", "message": update}).encode()
                    return
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/workflows/stream")
async def stream_workflow(
    payload: PreviewRequest, container: AppContainer = Depends(get_container)
) -> StreamingResponse:
    return _stream_workflow(
        lambda observe: container.aftersale_workflow_service.start(payload, observe)
    )


@router.get("/workflows/{workflow_id}", response_model=WorkflowSnapshot)
async def get_workflow(
    workflow_id: str,
    user_id: str = Query(min_length=1, max_length=64),
    container: AppContainer = Depends(get_container),
) -> WorkflowSnapshot:
    return await container.aftersale_workflow_service.get(workflow_id, user_id)


@router.post("/workflows/{workflow_id}/resume", response_model=WorkflowSnapshot)
async def resume_workflow(
    workflow_id: str, payload: ResumeWorkflow, container: AppContainer = Depends(get_container)
) -> WorkflowSnapshot:
    return await container.aftersale_workflow_service.resume(workflow_id, payload)


@router.post("/workflows/{workflow_id}/resume/stream")
async def stream_resume_workflow(
    workflow_id: str, payload: ResumeWorkflow, container: AppContainer = Depends(get_container)
) -> StreamingResponse:
    return _stream_workflow(
        lambda observe: container.aftersale_workflow_service.resume(workflow_id, payload, observe)
    )


@router.post("/workflows/{workflow_id}/confirm", response_model=WorkflowSnapshot)
async def confirm_workflow(
    workflow_id: str, payload: WorkflowRevision, container: AppContainer = Depends(get_container)
) -> WorkflowSnapshot:
    return await container.aftersale_workflow_service.confirm(workflow_id, payload)
