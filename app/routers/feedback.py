"""User feedback capture, referenced by trace_id against whatever /ask
(/ask/stream, /ask/agentic) call produced it (app.feedback_store)."""
from fastapi import APIRouter, Depends, HTTPException

from app.auth import get_current_principal
from app.feedback_store import lookup_qa, record_feedback
from app.schemas import FeedbackRequest

router = APIRouter()


@router.post("/feedback", dependencies=[Depends(get_current_principal)])
def feedback(request: FeedbackRequest):
    if lookup_qa(request.trace_id) is None:
        raise HTTPException(status_code=404, detail="Unknown or expired trace_id")
    record_feedback(request.trace_id, request.rating, request.comment)
    return {"status": "recorded"}
