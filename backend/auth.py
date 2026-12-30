"""Sign-in, sessions and brand access."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import secrets

import jwt
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import delete, func, select

from . import settings
from .db import LoginAttempt, Member, Session, User, Workflow, now

COOKIE = "beacon_session"


def db():
    with Session() as s:
        yield s


def hash_password(p: str) -> str:
    if len(p) < 10:
        raise HTTPException(422, "Use a password of at least 10 characters.")
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(p.encode(), salt=salt, n=2 ** 14, r=8, p=1)
    return base64.b64encode(salt).decode() + "$" + base64.b64encode(h).decode()


def check_password(p: str, stored: str) -> bool:
    salt, h = (base64.b64decode(x) for x in stored.split("$"))
    return hmac.compare_digest(hashlib.scrypt(p.encode(), salt=salt, n=2 ** 14, r=8, p=1), h)


_DUMMY = hash_password("not-a-real-password")


def login(s, email: str, password: str, ip: str) -> User:
    email = email.strip().lower()
    keys = [f"e:{email}", f"i:{ip}"]
    since = now() - dt.timedelta(minutes=15)
    s.execute(delete(LoginAttempt).where(LoginAttempt.created_at < since))
    for k, limit in zip(keys, (8, 40)):
        if s.scalar(select(func.count()).select_from(LoginAttempt).where(LoginAttempt.key == k)) >= limit:
            s.commit()
            raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
    u = s.scalar(select(User).where(User.email == email))
    ok = check_password(password, u.password if u else _DUMMY)
    if not (u and ok and u.active):
        s.add_all([LoginAttempt(key=k) for k in keys]); s.commit()
        raise HTTPException(401, "The email or password is not right.")
    s.execute(delete(LoginAttempt).where(LoginAttempt.key == keys[0])); s.commit()
    return u


def set_cookie(r: Response, u: User):
    exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=settings.SESSION_HOURS)
    t = jwt.encode({"sub": u.id, "v": u.token_version, "exp": exp}, settings.JWT_SECRET, "HS256")
    r.set_cookie(COOKIE, t, httponly=True, samesite="lax", secure=settings.PRODUCTION, max_age=settings.SESSION_HOURS * 3600)


def user(request: Request, s=Depends(db)) -> User:
    if request.method not in ("GET", "HEAD") and request.headers.get("x-beacon") != "1":
        raise HTTPException(403, "Missing request header.")
    try:
        c = jwt.decode(request.cookies.get(COOKIE, ""), settings.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Please sign in.")
    u = s.get(User, c.get("sub"))
    if not u or not u.active or u.token_version != c.get("v"):
        raise HTTPException(401, "Please sign in.")
    return u


def admin(u: User = Depends(user)) -> User:
    if not u.admin:
        raise HTTPException(403, "Only an administrator can do this.")
    return u


def brand_ids(s, u: User) -> set[str] | None:
    """None means every brand."""
    return None if u.admin else set(s.scalars(select(Member.brand_id).where(Member.user_id == u.id)))


def check_brand(s, u: User, brand_id: str):
    ids = brand_ids(s, u)
    if ids is not None and brand_id not in ids:
        raise HTTPException(404, "Not found.")


def workflow(wid: str, u: User = Depends(user), s=Depends(db)) -> Workflow:
    w = s.get(Workflow, wid)
    if not w:
        raise HTTPException(404, "Not found.")
    check_brand(s, u, w.brand_id)
    return w
