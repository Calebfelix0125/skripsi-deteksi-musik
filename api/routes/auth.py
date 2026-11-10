from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.deps import BearerToken, CurrentUser
from api.schemas.auth import LoginInput, LoginOut, RegisterInput, UserOut
from api.services import auth as svc

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterInput):
    try:
        return svc.register(body.email, body.password, body.display_name)
    except svc.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("/login", response_model=LoginOut)
def login(body: LoginInput):
    try:
        return svc.login(body.email, body.password)
    except svc.AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.get("/me", response_model=UserOut)
def me(user: UserOut = CurrentUser):
    """Dipanggil Streamlit setiap halaman dimuat, untuk memulihkan sesi
    dari cookie. Inilah yang membuat login bertahan saat refresh."""
    return user


@router.post("/logout", status_code=204)
def logout(token: str = BearerToken):
    svc.logout(token)
