"""SQLite is the local boundary between stateless MCP requests and workers."""

import hashlib
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import TypeAdapter

from .models import MD, Job, Relax
from .structures import Crystal

JOB = TypeAdapter(Job)
STALE_SECONDS = 900


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


class Store:
    def __init__(self, directory: Path | None = None):
        root = directory or Path(os.environ.get("MATMCP_DATA", ".materials-mcp"))
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "research.sqlite3"
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS structures (
                id TEXT PRIMARY KEY, geometry TEXT NOT NULL, provenance TEXT NOT NULL, created REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, structure_id TEXT NOT NULL REFERENCES structures(id),
                spec TEXT NOT NULL, state TEXT NOT NULL, step INTEGER DEFAULT 0,
                created REAL NOT NULL, updated REAL NOT NULL,
                result TEXT, error TEXT, trace TEXT
            );
            CREATE INDEX IF NOT EXISTS pending ON jobs(state, created);
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("PRAGMA foreign_keys=ON")
                yield db
        finally:
            db.close()

    def save(self, crystal: Crystal, provenance: dict) -> dict:
        geometry = encode(crystal.model_dump())
        source = encode(provenance)
        sid = "s_" + hashlib.sha256((geometry + "\n" + source).encode()).hexdigest()[:32]
        with self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO structures VALUES (?,?,?,?)",
                (sid, geometry, source, time.time()),
            )
        return {"structure_id": sid, **crystal.summary()}

    def load(self, sid: str) -> tuple[Crystal, dict]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM structures WHERE id=?", (sid,)).fetchone()
        if not row:
            raise ValueError("Unknown structure_id")
        return Crystal.model_validate_json(row["geometry"]), {
            "structure_id": sid,
            "created_unix": row["created"],
            "provenance": json.loads(row["provenance"]),
        }

    def submit(self, sid: str, spec: Job) -> dict:
        return self.submit_many(sid, [spec])[0]

    def submit_many(self, sid: str, specs: list[Job], *, preview=False) -> list[dict]:
        crystal, _ = self.load(sid)
        jobs = []
        for spec in specs:
            if crystal.slab != (spec.task != "omat"):
                raise ValueError("Use omat for bulk, oc20/oc22/oc25 with fixed cell for slabs")
            if isinstance(spec, MD) and len(crystal.symbols) < 2:
                raise ValueError("Build a supercell before MD")
            steps = spec.max_steps if isinstance(spec, Relax) else spec.steps
            jobs.append({"max_atom_steps": len(crystal.symbols) * steps})
        if preview:
            return jobs
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            waiting = db.execute("SELECT count(*) FROM jobs WHERE state='queued'").fetchone()[0]
            if waiting + len(specs) > 100:
                raise ValueError("Queue would exceed 100 waiting jobs. No jobs added.")
            for job, spec in zip(jobs, specs, strict=True):
                jid = "j_" + uuid.uuid4().hex
                db.execute(
                    """INSERT INTO jobs(id,structure_id,spec,state,created,updated)
                              VALUES(?,?,?,'queued',?,?)""",
                    (jid, sid, spec.model_dump_json(), now, now),
                )
                job.update(job_id=jid, state="queued", poll="get_job_status", worker_required=True)
        return jobs

    def claim(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.expire(db)
            row = db.execute(
                "SELECT * FROM jobs WHERE state='queued' ORDER BY created, rowid LIMIT 1"
            ).fetchone()
            if not row:
                return None
            db.execute(
                "UPDATE jobs SET state='running', updated=? WHERE id=?", (time.time(), row["id"])
            )
            return row["id"], row["structure_id"], JOB.validate_json(row["spec"])

    @staticmethod
    def expire(db):
        now = time.time()
        db.execute(
            """UPDATE jobs SET state='failed', error='Worker heartbeat expired',updated=?
                      WHERE state='running' AND updated<?""",
            (now, now - STALE_SECONDS),
        )

    def heartbeat(self, jid: str, step: int) -> bool:
        with self.connect() as db:
            return bool(
                db.execute(
                    """UPDATE jobs SET updated=?,step=? WHERE id=? AND state='running'""",
                    (time.time(), step, jid),
                ).rowcount
            )

    def finish(self, jid, *, result=None, error=None, trace=None):
        with self.connect() as db:
            db.execute(
                """UPDATE jobs SET state=?,updated=?,result=?,error=?,trace=?
                          WHERE id=? AND state='running'""",
                (
                    "failed" if error else "completed",
                    time.time(),
                    encode(result),
                    error,
                    encode(trace) if trace else None,
                    jid,
                ),
            )

    def cancel(self, jid):
        with self.connect() as db:
            db.execute(
                """UPDATE jobs SET state='cancelled',updated=? WHERE id=?
                          AND state IN ('queued','running')""",
                (time.time(), jid),
            )
        return self.status(jid)

    def status(self, jid):
        with self.connect() as db:
            self.expire(db)
            row = db.execute(
                """SELECT id AS job_id,structure_id,state,step,spec,created AS created_unix,
                             updated AS updated_unix,result,error FROM jobs WHERE id=?""",
                (jid,),
            ).fetchone()
        if not row:
            raise ValueError("Unknown job_id")
        return {
            **dict(row),
            "spec": json.loads(row["spec"]),
            "result": json.loads(row["result"] or "null"),
        }

    def trace(self, jid):
        with self.connect() as db:
            row = db.execute("SELECT trace FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row or not row["trace"]:
            raise ValueError("No trace for this job")
        return row["trace"]
