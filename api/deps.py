"""Dependency FastAPI: mengubah header Authorization jadi user."""
from __future__ import annotations

from fastapi import Depends, Header, HTTPException

from api.schemas.auth import UserOut
from api.services.auth import AuthError, user_from_token


def current_user(authorization: str = Header(default="")) -> UserOut:
    """Header: `Authorization: Bearer <token>`."""
    skema, _, token = authorization.partition(" ")
    if skema.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Butuh header Authorization: Bearer <token>")
    try:
        return user_from_token(token)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


def bearer_token(authorization: str = Header(default="")) -> str:
    skema, _, token = authorization.partition(" ")
    if skema.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Butuh header Authorization: Bearer <token>")
    return token


CurrentUser = Depends(current_user)
BearerToken = Depends(bearer_token)
