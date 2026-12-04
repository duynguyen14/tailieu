from fastapi import APIRouter, HTTPException, Query, Request, Response
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.grounded_kie_review import GroundedReviewRequest
from app.services.grounded_kie_review import GroundedConflictError, GroundedNotFoundError
from app.services.grounded_kie_validation import GroundedValidationError

router = APIRouter(prefix="/grounded-kie-review", tags=["grounded-kie-review"])


def _call(fn):
    try:
        return fn()
    except GroundedNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except GroundedConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except GroundedValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(
            503,
            "Grounded review DB unavailable. Check DB settings and run "
            "python -m tools.init_grounded_kie_review_db.",
        ) from exc


@router.get("/catalogs")
def catalogs(request: Request):
    return _call(request.app.state.grounded_kie_review_service.catalogs)


@router.get("/batches")
def batches(request: Request):
    return _call(request.app.state.grounded_kie_review_service.batches)


@router.get("/review-queues")
def review_queues(request: Request):
    return _call(request.app.state.grounded_kie_review_service.review_queues)


@router.get("/records")
def records_by_queue(
    request: Request,
    review_queue: str = Query(..., min_length=1),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
):
    return _call(
        lambda: request.app.state.grounded_kie_review_service.records_by_queue(
            review_queue, offset, limit
        )
    )


@router.get("/batches/{batch_id}/records")
def records(
    request: Request,
    batch_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
):
    return _call(
        lambda: request.app.state.grounded_kie_review_service.records(batch_id, offset, limit)
    )


@router.get("/batches/{batch_id}/approved.jsonl")
def export(request: Request, batch_id: str):
    body = _call(lambda: request.app.state.grounded_kie_review_service.approved_export(batch_id))
    return Response(
        body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="grounded-approved.jsonl"'},
    )


@router.get("/records/{record_id}")
def detail(request: Request, record_id: str):
    return _call(lambda: request.app.state.grounded_kie_review_service.detail(record_id))


@router.get("/records/{record_id}/revisions/{revision_id}")
def revision(request: Request, record_id: str, revision_id: str):
    return _call(
        lambda: request.app.state.grounded_kie_review_service.revision(record_id, revision_id)
    )


@router.get("/records/{record_id}/proposal")
def proposal(request: Request, record_id: str):
    return _call(lambda: request.app.state.grounded_kie_review_service.proposal(record_id))


@router.get("/records/{record_id}/pages/{page_id}/image")
def image(request: Request, record_id: str, page_id: str):
    data, mime, sha = _call(
        lambda: request.app.state.grounded_kie_review_service.image(record_id, page_id)
    )
    return Response(
        data,
        media_type=mime,
        headers={"ETag": f'"{sha}"', "Cache-Control": "private, max-age=3600"},
    )


@router.post("/records/{record_id}/reviews")
def save(request: Request, record_id: str, payload: GroundedReviewRequest):
    return _call(lambda: request.app.state.grounded_kie_review_service.save(record_id, payload))
