"""
External Model Server Integration Endpoints
- Register external model server endpoint
- Health check for external server
- Reload external model
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from src.infra.db_config import get_db
from src.infra.url_guard import assert_public_http_url
from src.ml.models_registry import ModelRegistry
from src.infra.models_user import User
from src.infra.auth_helpers import admin_required
import requests

router = APIRouter(prefix="/models/external", tags=["External Model Server"])


def _validated_external_endpoint(endpoint: str) -> str:
    cleaned = str(endpoint or "").strip().rstrip("/")
    try:
        assert_public_http_url(cleaned, purpose="external model endpoint")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return cleaned


@router.post("/register")
def register_external(
    model_id: int,
    endpoint: str,
    db: Session = Depends(get_db),
    _current_user: User = Depends(admin_required),
):
    model = db.query(ModelRegistry).filter(ModelRegistry.id == model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    model.external_endpoint = _validated_external_endpoint(endpoint)
    db.commit()
    return {"message": f"External endpoint set for model {model_id}"}


@router.get("/health/{model_id}")
def check_external_health(model_id: int, db: Session = Depends(get_db)):
    model = db.query(ModelRegistry).filter(ModelRegistry.id == model_id).first()
    if not model or not model.external_endpoint:
        raise HTTPException(status_code=404, detail="External endpoint not set")
    endpoint = _validated_external_endpoint(model.external_endpoint)
    try:
        resp = requests.get(f"{endpoint}/health", timeout=3)
        return {"status": resp.status_code, "response": resp.json()}
    except (requests.RequestException, ConnectionError, OSError) as e:
        return {"status": "error", "detail": str(e)}


@router.post("/reload/{model_id}")
def reload_external_model(
    model_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(admin_required),
):
    model = db.query(ModelRegistry).filter(ModelRegistry.id == model_id).first()
    if not model or not model.external_endpoint:
        raise HTTPException(status_code=404, detail="External endpoint not set")
    endpoint = _validated_external_endpoint(model.external_endpoint)
    try:
        resp = requests.post(f"{endpoint}/reload", timeout=5)
        return {"status": resp.status_code, "response": resp.json()}
    except (requests.RequestException, ConnectionError, OSError) as e:
        return {"status": "error", "detail": str(e)}
