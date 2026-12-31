from __future__ import annotations

import datetime as dt
import uuid

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, UniqueConstraint, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, deferred, mapped_column, sessionmaker

from . import settings

_sqlite = settings.DATABASE_URL.startswith("sqlite")
engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, connect_args={"check_same_thread": False, "timeout": 30} if _sqlite else {})
if _sqlite:
    @event.listens_for(engine, "connect")
    def _pragma(c, _):
        c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA foreign_keys=ON")
Session = sessionmaker(engine, expire_on_commit=False)


def now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def uid():
    return uuid.uuid4().hex[:16]


class Base(DeclarativeBase):
    type_annotation_map = {dict: JSON, list: JSON}


class Row:
    id: Mapped[str] = mapped_column(String(16), primary_key=True, default=uid)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now)


WF = lambda: mapped_column(ForeignKey("workflows.id", ondelete="CASCADE"), index=True)


class User(Row, Base):
    __tablename__ = "users"
    email: Mapped[str] = mapped_column(String(254), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    password: Mapped[str] = mapped_column(String(300))
    admin: Mapped[bool] = mapped_column(Boolean, default=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    token_version: Mapped[int] = mapped_column(Integer, default=0)


class LoginAttempt(Row, Base):
    __tablename__ = "login_attempts"
    key: Mapped[str] = mapped_column(String(300), index=True)


class Brand(Row, Base):
    __tablename__ = "brands"
    name: Mapped[str] = mapped_column(String(160), unique=True)


class Member(Row, Base):
    __tablename__ = "members"
    __table_args__ = (UniqueConstraint("brand_id", "user_id"),)
    brand_id: Mapped[str] = mapped_column(ForeignKey("brands.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))


class Workflow(Row, Base):
    __tablename__ = "workflows"
    brand_id: Mapped[str] = mapped_column(ForeignKey("brands.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(default=dict)
    status: Mapped[dict] = mapped_column(default=dict)
    rev: Mapped[int] = mapped_column(Integer, default=1)
    build_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    final_run_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[str] = mapped_column(String(120), default="")
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=now, onupdate=now)
    __mapper_args__ = {"version_id_col": rev}


class File(Row, Base):
    __tablename__ = "files"
    workflow_id: Mapped[str] = WF()
    name: Mapped[str] = mapped_column(String(300))
    source_name: Mapped[str] = mapped_column(String(300))
    rows: Mapped[int] = mapped_column(Integer)
    config: Mapped[dict] = mapped_column()
    profile: Mapped[dict] = mapped_column()
    blob: Mapped[bytes] = deferred(mapped_column(LargeBinary))


class Build(Row, Base):
    """One set of joined datasets. Old builds are kept because runs and versions refer to them."""
    __tablename__ = "builds"
    workflow_id: Mapped[str] = WF()
    info: Mapped[dict] = mapped_column()                       # reconciliation, steps, notes, meta per level
    hcp: Mapped[bytes | None] = deferred(mapped_column(LargeBinary, nullable=True))
    dma: Mapped[bytes | None] = deferred(mapped_column(LargeBinary, nullable=True))


class Run(Row, Base):
    __tablename__ = "runs"
    workflow_id: Mapped[str] = WF()
    build_id: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(20), default="manual")     # manual | agent | search
    author: Mapped[str] = mapped_column(String(120), default="")
    why: Mapped[str] = mapped_column(Text, default="")
    recipe: Mapped[dict] = mapped_column()                      # {stages: [spec], features: {...treatments}}
    results: Mapped[list | None] = deferred(mapped_column(JSON, nullable=True))
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    overrides: Mapped[dict] = mapped_column(default=dict)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)


class Version(Row, Base):
    __tablename__ = "versions"
    workflow_id: Mapped[str] = WF()
    name: Mapped[str] = mapped_column(String(200))
    note: Mapped[str] = mapped_column(Text, default="")
    author: Mapped[str] = mapped_column(String(120))
    snapshot: Mapped[dict] = mapped_column()


class Log(Row, Base):
    __tablename__ = "log"
    workflow_id: Mapped[str] = WF()
    actor: Mapped[str] = mapped_column(String(120))
    by_agent: Mapped[bool] = mapped_column(Boolean, default=False)
    stage: Mapped[str] = mapped_column(String(20))
    action: Mapped[str] = mapped_column(String(300))
    changes: Mapped[list] = mapped_column(default=list)
    reason: Mapped[str] = mapped_column(Text, default="")


class Proposal(Row, Base):
    __tablename__ = "proposals"
    workflow_id: Mapped[str] = WF()
    stage: Mapped[str] = mapped_column(String(20))
    agent: Mapped[str] = mapped_column(String(80))
    engine: Mapped[str] = mapped_column(String(20))            # provider name | rules
    summary: Mapped[str] = mapped_column(Text, default="")
    items: Mapped[list] = mapped_column()                       # {id,path,label,from,to,reason,evidence,status}
    open: Mapped[bool] = mapped_column(Boolean, default=True)


class Message(Row, Base):
    __tablename__ = "messages"
    workflow_id: Mapped[str] = WF()
    stage: Mapped[str] = mapped_column(String(20))
    role: Mapped[str] = mapped_column(String(20))
    author: Mapped[str] = mapped_column(String(120), default="")
    text: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict] = mapped_column(default=dict)


class Job(Row, Base):
    __tablename__ = "jobs"
    workflow_id: Mapped[str] = WF()
    kind: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(String(300), default="")
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    author: Mapped[str] = mapped_column(String(120), default="")


class Benchmark(Row, Base):
    __tablename__ = "benchmarks"
    name: Mapped[str] = mapped_column(String(200))
    author: Mapped[str] = mapped_column(String(120))
    rows: Mapped[list] = mapped_column()


def init():
    Base.metadata.create_all(engine)


class DataConnection(Row, Base):
    __tablename__ = "data_connections"
    workflow_id: Mapped[str] = WF()
    provider: Mapped[str] = mapped_column(String(30))
    name: Mapped[str] = mapped_column(String(160))
    config_ciphertext: Mapped[bytes] = mapped_column(LargeBinary)
    created_by: Mapped[str] = mapped_column(String(120), default="")
