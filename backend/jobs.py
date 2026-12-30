"""Background jobs with progress, stored in the database."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import update
from sqlalchemy.orm.exc import StaleDataError

from . import settings
from .db import Job, Run, Session

log = logging.getLogger("beacon")
live: dict[str, tuple[float, str]] = {}        # progress of jobs in this process; the outcome goes to the database
pool = ThreadPoolExecutor(settings.WORKERS, thread_name_prefix="job")


def start(workflow_id: str, kind: str, author: str, fn) -> str:
    """fn(session, progress) -> dict result. progress(fraction, message)."""
    with Session() as s:
        j = Job(workflow_id=workflow_id, kind=kind, author=author, message="Waiting to start")
        s.add(j); s.commit()
        jid = j.id

    def work():
        def progress(f, msg=""):
            live[jid] = (float(min(max(f, 0), 1)), msg[:300])
        vals = {}
        try:
            progress(0.0, "Starting")
            with Session() as s2:
                res = fn(s2, progress)
                s2.commit()
            vals = {"status": "done", "progress": 1.0, "message": "Done", "result": res or {}}
        except ValueError as e:
            vals = {"status": "failed", "error": str(e)[:2000]}
        except StaleDataError:
            vals = {"status": "failed", "error": "The workflow was changed while this was running, so its result was not saved. Run it again."}
        except Exception as e:                                       # noqa: BLE001
            log.exception("job %s failed", kind)
            vals = {"status": "failed", "error": f"Something went wrong inside the app ({type(e).__name__}). The details are in the server log."}
        with Session() as q:
            q.execute(update(Job).where(Job.id == jid).values(**vals)); q.commit()
        live.pop(jid, None)
    pool.submit(work)
    return jid


def recover():
    """After a restart, nothing is still running."""
    with Session() as s:
        msg = "The server restarted before this finished. Run it again."
        s.execute(update(Job).where(Job.status.in_(["queued", "running"])).values(status="failed", error=msg))
        s.execute(update(Run).where(Run.status.in_(["queued", "running"])).values(status="failed", error=msg))
        s.commit()
