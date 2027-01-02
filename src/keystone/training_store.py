"""SQLite storage for training photos, labels and trained versions."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

KINDS = ("person", "vehicle", "animal", "package")
MODES = ("off", "trial", "live")
OTHER_NAME = "Something else"
MAX_CLASSES = 12
MAX_MODELS = 24
MAX_LABELS = 5000
# Acting on a face match without asking: whether to, how sure it must be, and whether to learn from it.
AUTO_DEFAULTS: dict[str, Any] = {"on": True, "sure": 0.8, "learn": True}

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples(
 id TEXT PRIMARY KEY, site TEXT NOT NULL, camera TEXT NOT NULL, event TEXT NOT NULL, tracker INTEGER NOT NULL,
 kind TEXT NOT NULL, captured INTEGER NOT NULL, created INTEGER NOT NULL, encoder TEXT NOT NULL,
 vector BLOB NOT NULL, photo BLOB NOT NULL, dismissed INTEGER NOT NULL DEFAULT 0,
 UNIQUE(site, event, tracker, kind));
CREATE INDEX IF NOT EXISTS samples_kind ON samples(site, kind, captured);
CREATE TABLE IF NOT EXISTS models(
 id TEXT PRIMARY KEY, site TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
 mode TEXT NOT NULL DEFAULT 'trial', version TEXT, threshold REAL, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS classes(
 id TEXT PRIMARY KEY, model TEXT NOT NULL REFERENCES models ON DELETE CASCADE,
 name TEXT NOT NULL, other INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS labels(
 model TEXT NOT NULL REFERENCES models ON DELETE CASCADE,
 sample TEXT NOT NULL REFERENCES samples ON DELETE CASCADE,
 class TEXT REFERENCES classes ON DELETE CASCADE,
 created INTEGER NOT NULL, PRIMARY KEY(model, sample));
CREATE INDEX IF NOT EXISTS labels_sample ON labels(sample);
CREATE TABLE IF NOT EXISTS versions(
 id TEXT PRIMARY KEY, model TEXT NOT NULL REFERENCES models ON DELETE CASCADE,
 created INTEGER NOT NULL, encoder TEXT NOT NULL, weights BLOB NOT NULL, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS guesses(
 model TEXT NOT NULL REFERENCES models ON DELETE CASCADE,
 sample TEXT NOT NULL REFERENCES samples ON DELETE CASCADE,
 class TEXT NOT NULL, score REAL NOT NULL, familiar INTEGER NOT NULL, PRIMARY KEY(model, sample));
CREATE INDEX IF NOT EXISTS guesses_sample ON guesses(sample);
CREATE TABLE IF NOT EXISTS matches(
 id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT NOT NULL, camera TEXT NOT NULL, event TEXT NOT NULL,
 name TEXT NOT NULL, similarity REAL NOT NULL, margin REAL NOT NULL, frames INTEGER NOT NULL,
 captured INTEGER NOT NULL, created INTEGER NOT NULL, sure REAL NOT NULL DEFAULT 0,
 encoder TEXT NOT NULL DEFAULT '', vector BLOB, UNIQUE(site, event, name));
CREATE TABLE IF NOT EXISTS distinct_people(
 a TEXT NOT NULL, b TEXT NOT NULL, PRIMARY KEY(a,b), CHECK(a<b));
CREATE TABLE IF NOT EXISTS options(name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS learned(
 file TEXT PRIMARY KEY, person TEXT NOT NULL, camera TEXT NOT NULL, event TEXT NOT NULL,
 captured INTEGER NOT NULL, created INTEGER NOT NULL, sure REAL NOT NULL, score REAL NOT NULL,
 encoder TEXT NOT NULL, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS corrections(
 person TEXT NOT NULL, event TEXT NOT NULL, created INTEGER NOT NULL, score REAL NOT NULL,
 encoder TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(person, event));
"""
_ADDED_COLUMNS = {
    "models": {"auto_train": "INTEGER NOT NULL DEFAULT 1", "pending": "INTEGER", "train_failed": "INTEGER DEFAULT 0"},
    "matches": {"sure": "REAL NOT NULL DEFAULT 0", "encoder": "TEXT NOT NULL DEFAULT ''", "vector": "BLOB"},
}


def clean_name(value: Any) -> str:
    """A display name that is also safe in captions and as a gallery folder."""
    name = " ".join(value.split()) if isinstance(value, str) else ""
    if not 1 <= len(name) <= 60 or not name.isprintable() or name.startswith(".") or any(c in name for c in '/\\:'):
        raise ValueError("Use a name of 1 to 60 characters without slashes or colons, not starting with a period")
    return name


def pack(vector: Any) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def unpack(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4")


class TrainingStore:
    def __init__(self, directory: Path, *, sample_days: int, sample_limit: int) -> None:
        self.directory = directory
        self.sample_days = sample_days
        self.sample_limit = sample_limit
        self._lock = threading.Lock()
        self._ready = False

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = self.directory / "training.sqlite3"
            if not path.exists():
                path.touch(mode=0o600)
            with closing(sqlite3.connect(path)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                if not self._ready:
                    db.executescript(SCHEMA)
                    for table, columns in _ADDED_COLUMNS.items():
                        present = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
                        for column in columns.keys() - present:
                            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {columns[column]}")
                    self._ready = True
                with db:
                    yield db

    # -- photos --------------------------------------------------------------------

    def add_samples(self, rows: Iterable[dict[str, Any]]) -> list[str]:
        """Store photos. A repeated job for the same event keeps the first photo."""
        added = []
        now = int(time.time())
        with self.transaction() as db:
            for row in rows:
                key = uuid4().hex
                cursor = db.execute(
                    "INSERT OR IGNORE INTO samples(id,site,camera,event,tracker,kind,captured,created,encoder,"
                    "vector,photo) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (key, row["site"], row["camera"], row["event"], row["tracker"], row["kind"], row["captured"],
                     now, row["encoder"], pack(row["vector"]), row["photo"]),
                )
                if cursor.rowcount:
                    added.append(key)
                    for model, (cls, score, familiar) in row.get("guesses", {}).items():
                        # The model may have been deleted since this event was scored.
                        db.execute(
                            "INSERT OR REPLACE INTO guesses SELECT id,?,?,?,? FROM models WHERE id=?",
                            (key, cls, score, int(familiar), model),
                        )
        return added

    def prune(self) -> int:
        """Drop unlabelled photos past the age or count limit. Labelled photos stay until removed."""
        unlabelled = "NOT EXISTS(SELECT 1 FROM labels WHERE sample=samples.id AND class IS NOT NULL)"
        with self.transaction() as db:
            db.execute("DELETE FROM matches WHERE created < ?", (int(time.time()) - self.sample_days * 86400,))
            return db.execute(
                f"DELETE FROM samples WHERE {unlabelled} AND (created < ? OR id IN ("
                f"SELECT id FROM samples WHERE {unlabelled} ORDER BY created DESC, rowid DESC LIMIT -1 OFFSET ?))",
                (int(time.time()) - self.sample_days * 86400, self.sample_limit),
            ).rowcount

    def scene_source(self, key: str, model: str, learned: bool) -> tuple[str, str, int] | None:
        """Resolve media coordinates from the same scope as the selected review queue."""
        with self.transaction() as db:
            if learned:
                row = db.execute("SELECT '' AS site,camera,captured FROM learned WHERE file=?", (key,)).fetchone()
            else:
                site, kind = "", "face"
                if model:
                    owner = self._model(db, model)
                    site, kind = owner["site"], owner["kind"]
                row = db.execute(
                    "SELECT site,camera,captured FROM samples WHERE id=? AND site=? AND kind=? AND dismissed=0",
                    (key, site, kind),
                ).fetchone()
            if not row or not row["camera"] or row["captured"] <= 0:
                return None
            return row["site"], row["camera"], row["captured"]

    def sample_rows(self, ids: Sequence[str]) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(ids))
        with self.transaction() as db:
            return db.execute(f"SELECT * FROM samples WHERE id IN ({marks})", list(ids)).fetchall()

    def dismiss(self, ids: Sequence[str], *, kind: str) -> None:
        with self.transaction() as db:
            db.executemany("UPDATE samples SET dismissed=1 WHERE id=? AND kind=?", [(i, kind) for i in ids])

    def delete_samples(self, ids: Sequence[str]) -> None:
        with self.transaction() as db:
            db.executemany("DELETE FROM samples WHERE id=?", [(i,) for i in ids])

    # -- recognized people ---------------------------------------------------------

    def add_matches(self, site: str, camera: str, event: str, matches: Iterable[dict[str, Any]]) -> None:
        """Remember who was named in an event. A better look at the same event replaces the row under a new id,
        so a reader that asks for everything after the last id it saw also gets the improvement."""
        now = int(time.time())
        with self.transaction() as db:
            db.executemany(
                "INSERT OR REPLACE INTO matches(site,camera,event,name,similarity,margin,frames,captured,created,"
                "sure,encoder,vector) SELECT :site,:camera,:event,:name,:similarity,:margin,:frames,:captured,:now,"
                ":sure,:encoder,:vector WHERE NOT EXISTS("
                "SELECT 1 FROM matches WHERE site=:site AND event=:event AND name=:name AND similarity>=:similarity)",
                [m | {"site": site, "camera": camera, "event": event, "now": now} for m in matches],
            )

    def accept_faces(self, matches: list[dict[str, Any]]) -> None:
        """Publish newly sure matches and retire only still-pending local faces in the same transaction."""
        now = int(time.time())
        with self.transaction() as db:
            for match in matches:
                params = match | {"now": now}
                pending = db.execute(
                    "UPDATE samples SET dismissed=1 WHERE id=:id AND kind='face' AND site='' AND dismissed=0 "
                    "AND NOT EXISTS (SELECT 1 FROM corrections WHERE event=samples.event AND person=:name)",
                    params,
                )
                if pending.rowcount:
                    # Give upgraded matches a new feed id while preserving prior frame evidence.
                    db.execute(
                        "INSERT OR REPLACE INTO matches(site,camera,event,name,similarity,margin,frames,captured,"
                        "created,sure,encoder,vector) SELECT s.site,s.camera,s.event,:name,:score,:margin,"
                        "COALESCE(m.frames,1),s.captured,:now,:sure,s.encoder,s.vector FROM samples s "
                        "LEFT JOIN matches m ON m.site=s.site AND m.event=s.event AND m.name=:name "
                        "WHERE s.id=:id AND (m.id IS NULL OR m.sure<:sure OR (m.sure=:sure AND m.similarity<:score))",
                        params,
                    )

    def matches(self, after: int, limit: int) -> list[dict[str, Any]]:
        with self.transaction() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,camera,event,name,similarity,margin,frames,captured,sure FROM matches "
                "WHERE site='' AND id>? ORDER BY id LIMIT ?", (after, limit),
            )]

    def last_match(self) -> int:
        """The last match id ever given out. Lower than a reader has seen means this store was replaced."""
        with self.transaction() as db:
            row = db.execute("SELECT seq FROM sqlite_sequence WHERE name='matches'").fetchone()
            return row[0] if row else 0

    def distinct_people(self) -> set[tuple[str, str]]:
        with self.transaction() as db:
            return {(r["a"], r["b"]) for r in db.execute("SELECT a,b FROM distinct_people")}

    def set_distinct(self, a: str, b: str, different: bool) -> None:
        with self.transaction() as db:
            if different:
                db.execute("INSERT OR IGNORE INTO distinct_people VALUES(?,?)", (a, b))
            else:
                db.execute("DELETE FROM distinct_people WHERE a=? AND b=?", (a, b))

    def forget_distinctions(self, name: str) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM distinct_people WHERE a=? OR b=?", (name, name))

    def rename_matches(self, old: str, new: str) -> None:
        with self.transaction() as db:
            pairs = db.execute("SELECT a,b FROM distinct_people WHERE a=? OR b=?", (old, old)).fetchall()
            db.execute("DELETE FROM distinct_people WHERE a=? OR b=?", (old, old))
            for a, b in pairs:
                other = b if a == old else a
                if other != new:
                    db.execute("INSERT OR IGNORE INTO distinct_people VALUES(?,?)", sorted((new, other)))
            db.execute("UPDATE OR REPLACE matches SET name=? WHERE name=?", (new, old))
            db.execute("UPDATE learned SET person=? WHERE person=?", (new, old))
            db.execute("UPDATE OR REPLACE corrections SET person=? WHERE person=?", (new, old))

    def delete_matches(self, name: str) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM matches WHERE name=?", (name,))
            db.execute("DELETE FROM learned WHERE person=?", (name,))
            db.execute("DELETE FROM corrections WHERE person=?", (name,))

    # -- acting on matches alone -----------------------------------------------------

    def auto(self) -> dict[str, Any]:
        with self.transaction() as db:
            row = db.execute("SELECT value FROM options WHERE name='auto'").fetchone()
        return AUTO_DEFAULTS | (json.loads(row["value"]) if row else {})

    def set_auto(self, changes: dict[str, Any]) -> None:
        wanted = {k: changes[k] for k in AUTO_DEFAULTS if k in changes}
        if not wanted or any(type(wanted[k]) is not bool for k in ("on", "learn") if k in wanted):
            raise ValueError("Choose on or off")
        if "sure" in wanted:
            sure = wanted["sure"]
            if type(sure) not in (int, float) or not 0.5 <= sure <= 0.99:
                raise ValueError("Choose between 50% and 99%")
            wanted["sure"] = float(sure)
        value = json.dumps(self.auto() | wanted)
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO options VALUES('auto',?)", (value,))

    def add_learned(self, row: dict[str, Any]) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO learned VALUES(:file,:person,:camera,:event,:captured,:now,:sure,:score,:encoder,:vector)",
                row | {"now": int(time.time()), "vector": pack(row["vector"])},
            )

    def learned(self, *, person: str = "", event: str = "", files: Sequence[str] = ()) -> list[sqlite3.Row]:
        """Photos Keystone added by itself, newest first."""
        marks = ",".join("?" * len(files))
        with self.transaction() as db:
            return db.execute(
                "SELECT * FROM learned WHERE (?='' OR person=?) AND (?='' OR event=?) "
                + (f"AND file IN ({marks}) " if files else "") + "ORDER BY created DESC, rowid DESC",
                (person, person, event, event, *files),
            ).fetchall()

    def learned_count(self) -> int:
        with self.transaction() as db:
            return db.execute("SELECT COUNT(*) FROM learned").fetchone()[0]

    def forget_learned(self, files: Sequence[str]) -> None:
        with self.transaction() as db:
            db.executemany("DELETE FROM learned WHERE file=?", [(f,) for f in files])

    def take_match(self, event: str, name: str) -> sqlite3.Row | None:
        """Remove a wrong match from this console and return it."""
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM matches WHERE site='' AND event=? AND name=?", (event, name)
            ).fetchone()
            if row is not None:
                db.execute("DELETE FROM matches WHERE id=?", (row["id"],))
            return row

    def correct(self, person: str, event: str, score: float, encoder: str, vector: bytes) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO corrections VALUES(?,?,?,?,?,?)",
                (person, event, int(time.time()), score, encoder, vector),
            )

    def corrections(self, encoder: str) -> list[tuple[str, np.ndarray, float]]:
        with self.transaction() as db:
            return [
                (r["person"], unpack(r["vector"]), r["score"])
                for r in db.execute("SELECT * FROM corrections WHERE encoder=?", (encoder,))
            ]

    # -- models --------------------------------------------------------------------

    @staticmethod
    def _model(db: sqlite3.Connection, key: Any) -> sqlite3.Row:
        row = db.execute("SELECT * FROM models WHERE id=?", (key,)).fetchone()
        if row is None:
            raise ValueError("This model no longer exists")
        return row

    @staticmethod
    def _unique(db: sqlite3.Connection, model: str, name: str, skip: str = "") -> None:
        rows = db.execute("SELECT name FROM classes WHERE model=? AND id<>?", (model, skip))
        if any(r["name"].casefold() == name.casefold() for r in rows):
            raise ValueError(f"“{name}” is already in this model")

    def create_model(self, name: Any, kind: Any, classes: Any, site: str = "") -> str:
        name = clean_name(name)
        if kind not in KINDS:
            raise ValueError("Choose people, vehicles, animals or packages")
        if not isinstance(classes, list) or not 1 <= len(classes) <= MAX_CLASSES:
            raise ValueError(f"Add between 1 and {MAX_CLASSES} names")
        names = [clean_name(c) for c in classes]
        if len({n.casefold() for n in [*names, OTHER_NAME]}) != len(names) + 1:
            raise ValueError("Each name must be different")
        key = uuid4().hex
        with self.transaction() as db:
            if db.execute("SELECT count(*) FROM models").fetchone()[0] >= MAX_MODELS:
                raise ValueError(f"Keystone supports up to {MAX_MODELS} models")
            db.execute(
                "INSERT INTO models(id,site,name,kind,created) VALUES(?,?,?,?,?)",
                (key, site, name, kind, int(time.time())),
            )
            db.executemany(
                "INSERT INTO classes VALUES(?,?,?,?,?)",
                [(uuid4().hex, key, n, 0, i) for i, n in enumerate(names)]
                + [(uuid4().hex, key, OTHER_NAME, 1, MAX_CLASSES)],
            )
        return key

    def rename_model(self, key: Any, name: Any) -> None:
        with self.transaction() as db:
            self._model(db, key)
            db.execute("UPDATE models SET name=? WHERE id=?", (clean_name(name), key))

    def delete_model(self, key: Any) -> None:
        with self.transaction() as db:
            self._model(db, key)
            db.execute("DELETE FROM models WHERE id=?", (key,))

    @staticmethod
    def _changed(db: sqlite3.Connection, model: str) -> None:
        db.execute("UPDATE models SET pending=?, train_failed=0 WHERE id=?", (time.time_ns(), model))

    def set_auto_train(self, model: Any, enabled: Any) -> None:
        if type(enabled) is not bool:
            raise ValueError("Choose whether to train automatically")
        with self.transaction() as db:
            self._model(db, model)
            db.execute("UPDATE models SET auto_train=? WHERE id=?", (enabled, model))
            if enabled:
                self._changed(db, model)

    def due_models(self, before: int) -> list[tuple[str, int]]:
        with self.transaction() as db:
            return [(r["id"], r["pending"]) for r in db.execute(
                "SELECT id,pending FROM models WHERE auto_train=1 AND mode!='off' AND pending<=? ORDER BY pending",
                (before,),
            )]

    def finish_pending(self, model: str, pending: int, *, failed: bool) -> None:
        with self.transaction() as db:
            db.execute("UPDATE models SET pending=NULL, train_failed=? "
                       "WHERE id=? AND pending=? AND auto_train=1 AND mode!='off'", (failed, model, pending))

    def add_class(self, model: Any, name: Any) -> None:
        name = clean_name(name)
        with self.transaction() as db:
            self._model(db, model)
            self._unique(db, model, name)
            count, last = db.execute(
                "SELECT count(*), max(position) FROM classes WHERE model=? AND other=0", (model,)
            ).fetchone()
            if count >= MAX_CLASSES:
                raise ValueError(f"A model can have up to {MAX_CLASSES} names")
            db.execute("INSERT INTO classes VALUES(?,?,?,0,?)", (uuid4().hex, model, name, (last or 0) + 1))
            self._changed(db, model)

    def rename_class(self, model: Any, key: Any, name: Any) -> None:
        name = clean_name(name)
        with self.transaction() as db:
            self._unique(db, model, name, skip=str(key))
            if not db.execute(
                "UPDATE classes SET name=? WHERE id=? AND model=? AND other=0", (name, key, model)
            ).rowcount:
                raise ValueError("This name no longer exists")

    def delete_class(self, model: Any, key: Any) -> None:
        with self.transaction() as db:
            if not db.execute("DELETE FROM classes WHERE id=? AND model=? AND other=0", (key, model)).rowcount:
                raise ValueError("This name no longer exists")
            # A version that still knows the removed name would keep reporting it.
            db.execute("UPDATE models SET version=NULL, threshold=NULL WHERE id=?", (model,))
            db.execute("DELETE FROM versions WHERE model=?", (model,))
            db.execute("DELETE FROM guesses WHERE model=?", (model,))
            self._changed(db, model)

    def label(self, model: Any, ids: Sequence[str], cls: Any, *, source: str | None = None) -> None:
        """Assign photos to a class. ``None`` clears the label, ``"skip"`` hides an unusable photo."""
        with self.transaction() as db:
            row = self._model(db, model)
            marks = ",".join("?" for _ in ids)
            existing = dict(db.execute(
                f"SELECT sample,class FROM labels WHERE model=? AND sample IN ({marks})", (model, *ids)
            ))
            if source is not None:
                origin = self._model(db, source)
                if source == model or origin["site"] != row["site"] or origin["kind"] != row["kind"]:
                    raise ValueError("Choose another model of the same type at this site")
                if cls in (None, "skip"):
                    raise ValueError("Choose a destination label")
                if any(value != cls for value in existing.values()):
                    raise ValueError("A photo already has a different label or was skipped there. Review it in that model.")
            if cls is None:
                db.executemany("DELETE FROM labels WHERE model=? AND sample=?", [(model, i) for i in ids])
                if any(existing.values()):
                    self._changed(db, model)
                return
            if cls != "skip" and not db.execute(
                "SELECT 1 FROM classes WHERE id=? AND model=?", (cls, model)
            ).fetchone():
                raise ValueError("This name no longer exists")
            target = None if cls == "skip" else cls
            ids = [i for i in ids if i not in existing or existing[i] != target]
            for sample in ids:
                # Never mix sites or object types in one model.
                if not db.execute(
                    "INSERT OR REPLACE INTO labels SELECT ?,id,?,? FROM samples WHERE id=? AND site=? AND kind=?",
                    (model, target, int(time.time()), sample, row["site"], row["kind"]),
                ).rowcount:
                    raise ValueError("A photo is no longer available. Refresh and try again")
            if ids and (target or any(existing.values())):
                self._changed(db, model)
            if db.execute("SELECT count(*) FROM labels WHERE model=?", (model,)).fetchone()[0] > MAX_LABELS:
                raise ValueError(f"A model can use up to {MAX_LABELS} photos")

    def set_mode(self, model: Any, mode: Any) -> None:
        if mode not in MODES:
            raise ValueError("Choose off, trial or live")
        with self.transaction() as db:
            row = self._model(db, model)
            if mode == "live" and row["version"] is None:
                raise ValueError("Train this model before turning it on")
            db.execute("UPDATE models SET mode=? WHERE id=?", (mode, model))

    def set_threshold(self, model: Any, threshold: Any) -> None:
        if type(threshold) not in (int, float) or not 0.5 <= threshold <= 0.95:
            raise ValueError("Choose a value between 0.5 and 0.95")
        with self.transaction() as db:
            self._model(db, model)
            db.execute("UPDATE models SET threshold=? WHERE id=?", (float(threshold), model))

    # -- training ------------------------------------------------------------------

    def model_with(self, model: Any, cls: Any) -> sqlite3.Row:
        """The model, once ``cls`` is known to be one of its names."""
        with self.transaction() as db:
            row = self._model(db, model)
            if db.execute("SELECT 1 FROM classes WHERE id=? AND model=?", (cls, model)).fetchone() is None:
                raise ValueError("This name no longer exists")
            return row

    def training_set(self, model: Any) -> tuple[sqlite3.Row, list[sqlite3.Row], list[sqlite3.Row]]:
        with self.transaction() as db:
            row = self._model(db, model)
            classes = db.execute("SELECT * FROM classes WHERE model=? ORDER BY position", (model,)).fetchall()
            samples = db.execute(
                "SELECT s.id,s.camera,s.event,s.captured,s.encoder,s.vector,l.class FROM labels l "
                "JOIN samples s ON s.id=l.sample WHERE l.model=? AND l.class IS NOT NULL ORDER BY s.captured,s.id",
                (model,),
            ).fetchall()
            return row, classes, samples

    def photos(self, ids: Sequence[str]) -> dict[str, bytes]:
        return {row["id"]: row["photo"] for row in self.sample_rows(ids)}

    def refresh_face_vectors(self, encoder: str, vectors: Sequence[tuple[str, str, np.ndarray]]) -> int:
        """A reviewer may have acted while the face model was running."""
        with self.transaction() as db:
            return db.executemany(
                "UPDATE samples SET encoder=?,vector=? WHERE id=? AND encoder=? "
                "AND site='' AND kind='face' AND dismissed=0",
                [(encoder, pack(vector), key, old) for key, old, vector in vectors],
            ).rowcount

    def update_vectors(self, encoder: str, vectors: dict[str, Any]) -> None:
        with self.transaction() as db:
            db.executemany(
                "UPDATE samples SET encoder=?,vector=? WHERE id=?",
                [(encoder, pack(v), i) for i, v in vectors.items()],
            )

    def save_version(
        self, model: Any, encoder: str, weights: bytes, report: dict[str, Any], keep: int = 5,
        *, pending: int | None, automatic: bool,
    ) -> str:
        key = uuid4().hex
        classes = {c["id"] for c in report["curve"][0]["classes"]}
        with self.transaction() as db:
            row = self._model(db, model)
            if row["pending"] != pending or (automatic and (not row["auto_train"] or row["mode"] == "off")):
                raise ValueError("Training settings or photos changed")
            current = {r["id"] for r in db.execute("SELECT id FROM classes WHERE model=?", (model,))}
            if not classes <= current:
                raise ValueError("The names changed while training. Train again")
            db.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?)",
                (key, model, int(time.time()), encoder, weights, json.dumps(report)),
            )
            threshold = row["threshold"] if automatic and row["threshold"] is not None else report["threshold"]
            db.execute("UPDATE models SET version=?, threshold=?, pending=NULL, train_failed=0 WHERE id=?",
                       (key, threshold, model))
            db.execute(
                "DELETE FROM versions WHERE model=? AND id NOT IN "
                "(SELECT id FROM versions WHERE model=? ORDER BY created DESC, rowid DESC LIMIT ?)",
                (model, model, keep),
            )
        return key

    def use_version(self, model: Any, version: Any) -> None:
        with self.transaction() as db:
            row = db.execute("SELECT report FROM versions WHERE id=? AND model=?", (version, model)).fetchone()
            if row is None:
                raise ValueError("This version no longer exists")
            db.execute(
                "UPDATE models SET version=?, threshold=?, pending=NULL, train_failed=0 WHERE id=?",
                (version, json.loads(row["report"])["threshold"], model),
            )

    def active_versions(self) -> list[sqlite3.Row]:
        """Every trained model that should score new events."""
        with self.transaction() as db:
            return db.execute(
                "SELECT m.id,m.site,m.name,m.kind,m.mode,m.threshold,v.encoder,v.weights "
                "FROM models m JOIN versions v ON v.id=m.version WHERE m.mode<>'off'"
            ).fetchall()

    def class_names(self) -> dict[str, tuple[str, bool]]:
        with self.transaction() as db:
            return {r["id"]: (r["name"], bool(r["other"])) for r in db.execute("SELECT id,name,other FROM classes")}

    def unlabelled_vectors(self, model: Any, encoder: str) -> tuple[list[str], np.ndarray]:
        with self.transaction() as db:
            row = self._model(db, model)
            rows = db.execute(
                "SELECT id,vector FROM samples WHERE site=? AND kind=? AND encoder=? AND id NOT IN "
                "(SELECT sample FROM labels WHERE model=? AND class IS NOT NULL)",
                (row["site"], row["kind"], encoder, model),
            ).fetchall()
        return [r["id"] for r in rows], np.stack([unpack(r["vector"]) for r in rows]) if rows else np.empty((0, 0))

    def save_guesses(self, model: Any, guesses: Iterable[tuple[str, str, float, bool]]) -> None:
        with self.transaction() as db:
            self._model(db, model)
            db.execute("DELETE FROM guesses WHERE model=?", (model,))
            for sample, cls, score, familiar in guesses:
                # A photo can expire between scoring and saving.
                db.execute(
                    "INSERT INTO guesses SELECT ?,id,?,?,? FROM samples WHERE id=?",
                    (model, cls, score, int(familiar), sample),
                )

    # -- dashboard -----------------------------------------------------------------

    def overview(self) -> dict[str, Any]:
        with self.transaction() as db:
            counts: dict[tuple[str, str], int] = {
                (r["site"], r["kind"]): r["n"]
                for r in db.execute("SELECT site,kind,count(*) n FROM samples WHERE dismissed=0 GROUP BY site,kind")
            }
            moments: dict[str, set[str]] = {}
            totals: dict[str, int] = {}
            for r in db.execute(
                "SELECT l.class,s.camera,s.event,s.captured FROM labels l JOIN samples s ON s.id=l.sample "
                "WHERE l.class IS NOT NULL"
            ):
                totals[r["class"]] = totals.get(r["class"], 0) + 1
                moments.setdefault(r["class"], set()).add(moment(r))
            models = []
            for m in db.execute("SELECT * FROM models ORDER BY created").fetchall():
                classes = [
                    {"id": c["id"], "name": c["name"], "other": bool(c["other"]),
                     "photos": totals.get(c["id"], 0), "moments": len(moments.get(c["id"], ()))}
                    for c in db.execute("SELECT * FROM classes WHERE model=? ORDER BY position", (m["id"],))
                ]
                versions = [
                    {"id": v["id"], "created": v["created"], "encoder": v["encoder"], "report": json.loads(v["report"])}
                    for v in db.execute(
                        "SELECT id,created,encoder,report FROM versions WHERE model=? ORDER BY created DESC, rowid DESC",
                        (m["id"],),
                    )
                ]
                reviewed = db.execute(
                    "SELECT count(*), max(created) FROM labels WHERE model=?", (m["id"],)
                ).fetchone()
                models.append({
                    "id": m["id"], "site": m["site"], "name": m["name"], "kind": m["kind"], "mode": m["mode"],
                    "autoTrain": bool(m["auto_train"]), "pendingTraining": m["pending"] is not None,
                    "trainFailed": bool(m["train_failed"]),
                    "threshold": m["threshold"], "version": m["version"], "classes": classes, "versions": versions,
                    "waiting": counts.get((m["site"], m["kind"]), 0) - reviewed[0], "lastLabelled": reviewed[1],
                })
            return {"models": models, "photos": sum(counts.values()), "faces": counts.get(("", "face"), 0)}

    def candidates(self, model: Any, view: str, *, vectors: bool = False) -> list[sqlite3.Row]:
        """Photos for one model without the image data. ``view`` is new, skipped, labelled or a class id."""
        extra = ",s.vector" if vectors else ""
        with self.transaction() as db:
            row = self._model(db, model)
            where = {
                "new": "l.sample IS NULL",
                "skipped": "l.sample IS NOT NULL AND l.class IS NULL",
                "labelled": "l.class IS NOT NULL",
            }.get(view, "l.class=:view")
            return db.execute(
                f"SELECT s.id,s.camera,s.kind,s.captured,s.encoder,l.class,g.class AS guess,g.score,g.familiar{extra} "
                "FROM samples s LEFT JOIN labels l ON l.sample=s.id AND l.model=:model "
                "LEFT JOIN guesses g ON g.sample=s.id AND g.model=:model "
                f"WHERE s.site=:site AND s.kind=:kind AND s.dismissed=0 AND {where} ORDER BY s.captured DESC, s.id",
                {"model": model, "site": row["site"], "kind": row["kind"], "view": view},
            ).fetchall()

    def mistakes(self, model: Any) -> list[dict[str, Any]]:
        """What the version in use got wrong when tested on photos it had not seen."""
        with self.transaction() as db:
            row = db.execute("SELECT report FROM versions WHERE id=?", (self._model(db, model)["version"],)).fetchone()
            return json.loads(row["report"])["mistakes"] if row else []

    def faces(self, *, vectors: bool = False) -> list[sqlite3.Row]:
        extra = ",vector" if vectors else ""
        with self.transaction() as db:
            return db.execute(
                f"SELECT id,camera,captured,encoder{extra} FROM samples "
                "WHERE site='' AND kind='face' AND dismissed=0 ORDER BY captured DESC, id"
            ).fetchall()


def moment(row: Any) -> str:
    """Photos from one camera in the same ten minutes usually show one visit."""
    if not row["camera"]:
        return str(row["event"])  # Each uploaded photo stands alone.
    return f"{row['camera']}:{row['captured'] // 600_000}"
