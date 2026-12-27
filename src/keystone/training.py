"""Collect labelled photos from Protect events, train on them and name what new events show."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

from .config import Config
from .embedder import Embedder
from .face import (
    CAMERA_REFERENCE,
    IMAGE_SUFFIXES,
    DetectedFace,
    FaceMatch,
    FaceRecognizer,
    accepted_margin,
)
from .training_model import MIN_MOMENTS, Classifier, fit, held_out, report, unit
from .training_store import KINDS, TrainingStore, clean_name, moment, unpack

LOG = logging.getLogger(__name__)

MIN_PHOTOS = 5
MIN_CLASS_SHARE = 2  # A model needs at least this many trained classes
PAGE = 60
_PHOTO_SIDE = 320
_FACE_SIDE = 480
_MAX_UPLOAD_PIXELS = 50_000_000
_MAX_PENDING = 16
_DUPLICATE_SIMILARITY = 0.985
_DUPLICATE_SECONDS = 3600
_SAME_FACE = 0.5
# Two people this alike are probably one person entered twice.
_SAME_PERSON = 0.45

Region = tuple[float, float, float, float]


@dataclass
class Observation:
    tracker: int
    captured: int
    kind: str
    region: Region
    vector: list[float]
    frame: bytes


@dataclass
class _Active:
    model: str
    site: str
    title: str
    kind: str
    live: bool
    threshold: float
    classifier: Classifier


@dataclass
class Named:
    """Something a live model recognized in one event."""

    name: str
    kind: str
    model: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "source": "trained", "kind": self.kind, "model": self.model,
            "similarity": round(self.score, 4),
        }


def _jpeg(image: Image.Image, side: int) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _crop(image: Image.Image, region: Region) -> bytes:
    w, h = image.size
    x, y, r, b = region
    return _jpeg(image.crop((int(x * w), int(y * h), max(int(x * w) + 1, round(r * w)),
                             max(int(y * h) + 1, round(b * h)))), _PHOTO_SIDE)


def _area(region: Region) -> float:
    return (region[2] - region[0]) * (region[3] - region[1])


def _largest(items: Sequence[Observation]) -> list[Observation]:
    """The biggest view of each tracked subject, so waiting events do not hold every frame."""
    best: dict[tuple[int, str], Observation] = {}
    for item in items:
        held = best.get((item.tracker, item.kind))
        if item.kind in KINDS and (held is None or _area(item.region) > _area(held.region)):
            best[item.tracker, item.kind] = item
    return list(best.values())


def _read_upload(raw: bytes, side: int) -> bytes:
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > _MAX_UPLOAD_PIXELS:
                raise ValueError("This photo is too large")
            # Phones store rotation in EXIF. Re-encoding also drops location metadata.
            from PIL import ImageOps

            return _jpeg(ImageOps.exif_transpose(image), side)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Use a JPEG, PNG or WebP photo") from exc


def _by_person(matches: Sequence[FaceMatch]) -> list[dict[str, Any]]:
    """The best look at each person named in an event, and how many frames agreed."""
    people: dict[str, list[FaceMatch]] = {}
    for match in matches:
        people.setdefault(match.name, []).append(match)
    found = []
    for name, seen in people.items():
        best = max(seen, key=lambda m: m.similarity)
        found.append({
            "name": name, "similarity": round(best.similarity, 4), "margin": round(best.margin, 4), "frames": len(seen),
            "captured": best.frame_ts or int(time.time() * 1000),
        })
    return found


class Trainer:
    """Shared by the event worker, which feeds it, and the dashboard, which teaches it."""

    def __init__(self, config: Config, embedder: Embedder, faces: FaceRecognizer | None) -> None:
        self.config = config
        self.embedder = embedder
        self.faces = faces
        self.store = TrainingStore(
            config.state_dir / "training",
            sample_days=config.training.sample_days, sample_limit=config.training.sample_limit,
        )
        self.last_error: str | None = None
        self.training: str | None = None
        self._active: list[_Active] = []
        self._classes: dict[str, tuple[str, bool]] = {}
        self._train_lock = threading.Lock()
        self._pending: deque[tuple[str, str, str, list[Observation], dict[int, dict], list[DetectedFace], list[dict]]] = deque()
        self._task: asyncio.Task[None] | None = None
        self._recent: deque[tuple[str, str, str, float, np.ndarray]] = deque(maxlen=256)
        self._named: OrderedDict[tuple[str, str, str], list[Named]] = OrderedDict()

    @property
    def encoder(self) -> str:
        return self.embedder.cache_id

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True, "training": self.training is not None,
            "liveModels": sum(a.live for a in self._active), "trialModels": sum(not a.live for a in self._active),
            "lastError": self.last_error,
        }

    def reload(self) -> None:
        """Pick up mode, threshold, version and name changes."""
        active = []
        for row in self.store.active_versions():
            if row["encoder"] != self.encoder:
                continue  # Embeddings from another encoder are not comparable. The dashboard asks to retrain.
            active.append(_Active(
                row["id"], row["site"], row["name"], row["kind"], row["mode"] == "live", row["threshold"],
                Classifier.loads(row["weights"]),
            ))
        self._classes = self.store.class_names()
        self._active = active

    # -- events --------------------------------------------------------------------

    def observe(
        self, site: str | None, camera: str, event: str, items: Sequence[Observation],
        faces: Sequence[DetectedFace] = (), matches: Sequence[FaceMatch] = (),
    ) -> list[Named]:
        """Name known subjects now and queue the photos. Never raises into event processing."""
        site = site or ""
        try:
            named, guesses = self._recognize(site, items)
        except Exception as exc:
            self._failed("recognition", exc)
            named, guesses = [], {}
        key = (site, camera, event)
        if named:
            self._named[key] = named
            self._named.move_to_end(key)
            while len(self._named) > 256:
                self._named.popitem(last=False)
        else:
            self._named.pop(key, None)
        if len(self._pending) >= _MAX_PENDING:
            LOG.warning("Training photo queue full, skipping event")
            return named
        # Face galleries are shared by every site, so only this console's own faces are offered for naming.
        self._pending.append((site, camera, event, _largest(items), guesses, [] if site else list(faces), _by_person(matches)))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())
        return named

    def named(self, site: str | None, camera: str, event: str) -> list[Named]:
        return self._named.get((site or "", camera, event), [])

    async def close(self) -> None:
        if self._task is not None:
            await self._task

    def _failed(self, stage: str, exc: Exception) -> None:
        self.last_error = f"{stage}: {type(exc).__name__}"
        LOG.warning("Training %s unavailable (%s)", stage, type(exc).__name__)

    def _recognize(self, site: str, items: Sequence[Observation]) -> tuple[list[Named], dict[int, dict]]:
        by_tracker: dict[tuple[int, str], list[list[float]]] = {}
        for item in items:
            by_tracker.setdefault((item.tracker, item.kind), []).append(item.vector)
        best: dict[tuple[str, str], Named] = {}
        guesses: dict[int, dict] = {}
        for (tracker, kind), vectors in by_tracker.items():
            for active in self._active:
                if (active.site, active.kind) != (site, kind):
                    continue
                probabilities, familiar = active.classifier.predict(np.array(vectors, dtype=np.float32))
                mean = probabilities.mean(axis=0)
                winner = int(mean.argmax())
                cls, score, known = active.classifier.classes[winner], float(mean[winner]), bool(familiar[:, winner].any())
                guesses.setdefault(tracker, {})[active.model] = (cls, score, known)
                name, other = self._classes.get(cls, ("", True))
                if not active.live or other or not known or score < active.threshold:
                    continue
                found = best.get((active.model, cls))
                if found is None or score > found.score:
                    best[active.model, cls] = Named(name, kind, active.title, score)
        return list(best.values()), guesses

    async def _drain(self) -> None:
        while self._pending:
            job = self._pending.popleft()
            try:
                await asyncio.to_thread(self._save, *job)
            except Exception as exc:
                self._failed("storage", exc)

    def _is_repeat(self, site: str, camera: str, kind: str, vector: np.ndarray) -> bool:
        """A parked car can trigger all day. One photo an hour of the same view is enough."""
        now = time.monotonic()
        for s, c, k, seen, other in self._recent:
            if (s, c, k) == (site, camera, kind) and now - seen < _DUPLICATE_SECONDS and (
                float(vector @ other) > _DUPLICATE_SIMILARITY
            ):
                return True
        self._recent.append((site, camera, kind, now, vector))
        return False

    def _save(
        self, site: str, camera: str, event: str, items: list[Observation], guesses: dict[int, dict],
        faces: list[DetectedFace], matches: list[dict],
    ) -> None:
        if matches:
            self.store.add_matches(site, camera, event, matches)
        by_frame: dict[int, list[Observation]] = {}
        for item in items:
            if not self._is_repeat(site, camera, item.kind, np.asarray(item.vector, dtype=np.float32)):
                by_frame.setdefault(id(item.frame), []).append(item)
        rows = []
        for group in by_frame.values():
            with Image.open(io.BytesIO(group[0].frame)) as image:
                rows.extend(
                    dict(
                        site=site, camera=camera, event=event, tracker=item.tracker, kind=item.kind,
                        captured=item.captured, encoder=self.encoder, vector=item.vector,
                        photo=_crop(image, item.region), guesses=guesses.get(item.tracker, {}),
                    )
                    for item in group
                )
        rows.extend(self._face_rows(site, camera, event, faces))
        if rows:
            self.store.add_samples(rows)

    def _face_rows(self, site: str, camera: str, event: str, faces: list[DetectedFace]) -> list[dict[str, Any]]:
        if self.faces is None:
            return []
        kept: list[DetectedFace] = []
        for face in sorted(faces, key=lambda f: f.quality_score, reverse=True):
            # The gallery refuses smaller references, so do not offer them for naming.
            if face.embedding is None or face.detection.face_px < self.config.faces.min_reference_face_px:
                continue
            if all(float(face.embedding @ k.embedding) < _SAME_FACE for k in kept):
                kept.append(face)
        return [
            dict(
                site=site, camera=camera, event=event, tracker=i, kind="face", captured=face.frame_ts or int(time.time() * 1000),
                encoder=self.faces.analyzer.model_id, vector=face.embedding,
                photo=face.crop_jpeg(padding=2.0, max_side=_FACE_SIDE),
            )
            for i, face in enumerate(kept)
        ]

    # -- training ------------------------------------------------------------------

    async def train(self, model: str) -> None:
        _row, _classes, samples = await asyncio.to_thread(self.store.training_set, model)
        stale = [s["id"] for s in samples if s["encoder"] != self.encoder]
        for start in range(0, len(stale), 32):
            photos = await asyncio.to_thread(self.store.photos, stale[start:start + 32])
            vectors = {i: (await self.embedder.embed_image_crops(p, [(0.0, 0.0, 1.0, 1.0)]))[0] for i, p in photos.items()}
            await asyncio.to_thread(self.store.update_vectors, self.encoder, vectors)
        await asyncio.to_thread(self._train, model)

    def _train(self, model: str) -> None:
        if not self._train_lock.acquire(blocking=False):
            raise ValueError("Another model is training. Try again in a moment")
        self.training = model
        try:
            _row, classes, samples = self.store.training_set(model)
            samples = [s for s in samples if s["encoder"] == self.encoder]
            used, short = [], []
            for c in classes:
                rows = [s for s in samples if s["class"] == c["id"]]
                enough = len(rows) >= MIN_PHOTOS and len({moment(s) for s in rows}) >= MIN_MOMENTS
                if enough:
                    used.append(c)
                elif rows or not c["other"]:
                    short.append(c["name"])
            if short or len(used) < MIN_CLASS_SHARE:
                missing = ", ".join(short) or "Something else"
                raise ValueError(
                    f"Needs more photos: {missing}. Each needs {MIN_PHOTOS}, from at least {MIN_MOMENTS} separate visits"
                )
            ids = [c["id"] for c in used]
            other = next((c["id"] for c in used if c["other"]), "")
            vectors = np.stack([unpack(s["vector"]) for s in samples])
            labels = np.array([ids.index(s["class"]) for s in samples])
            groups = np.array([moment(s) for s in samples])
            best, confidence = held_out(vectors, labels, groups, ids)
            result = report(labels, best, confidence, ids, other)
            result["mistakes"] = [
                {"id": samples[i]["id"], "expected": ids[labels[i]], "guess": ids[best[i]], "score": round(float(confidence[i]), 4)}
                for i in np.argsort(-confidence) if best[i] != labels[i] and confidence[i] >= 0.5
            ][:24]
            classifier = fit(vectors, labels, groups, ids)
            self.store.save_version(model, self.encoder, classifier.dumps(), result)
            self._score_waiting(model, classifier)
            self.reload()
            LOG.info("Trained model %s on %d photos", model, len(samples))
        finally:
            self.training = None
            self._train_lock.release()

    def _score_waiting(self, model: str, classifier: Classifier) -> None:
        ids, vectors = self.store.unlabelled_vectors(model, self.encoder)
        guesses = []
        if ids:
            probabilities, familiar = classifier.predict(vectors)
            winner = probabilities.argmax(axis=1)
            guesses = [
                (key, classifier.classes[w], float(probabilities[i, w]), bool(familiar[i, w]))
                for i, (key, w) in enumerate(zip(ids, winner, strict=True))
            ]
        self.store.save_guesses(model, guesses)

    def use_version(self, model: str, version: str) -> None:
        self.store.use_version(model, version)
        self.reload()
        active = next((a for a in self._active if a.model == model), None)
        if active is not None:
            self._score_waiting(model, active.classifier)

    async def upload(self, model: str, cls: str, raw: bytes) -> None:
        photo = await asyncio.to_thread(_read_upload, raw, _PHOTO_SIDE)
        [vector] = await self.embedder.embed_image_crops(photo, [(0.0, 0.0, 1.0, 1.0)])
        await asyncio.to_thread(self._save_upload, model, cls, photo, vector)

    def _save_upload(self, model: str, cls: str, photo: bytes, vector: list[float]) -> None:
        row = self.store.model_with(model, cls)
        ids = self.store.add_samples([dict(
            site=row["site"], camera="", event=f"upload-{uuid4().hex}", tracker=0, kind=row["kind"],
            captured=int(time.time() * 1000), encoder=self.encoder, vector=vector, photo=photo,
        )])
        self.store.label(model, ids, cls)

    # -- review queues ---------------------------------------------------------------

    def page(self, model: str, view: str, sort: str, like: Sequence[str], offset: int) -> dict[str, Any]:
        mistakes = {m["id"]: m for m in self.store.mistakes(model)} if view == "mistakes" else {}
        rows = self.store.candidates(model, "labelled" if view == "mistakes" else view, vectors=bool(like))
        if view == "mistakes":
            # Skip photos whose label was corrected after training.
            rows = [r for r in rows if r["id"] in mistakes and r["class"] == mistakes[r["id"]]["expected"]]
        else:
            rows = self._similar_first(rows, like) if like else self._sorted(rows, sort)
        shown = rows[offset:offset + PAGE]
        photos = self.store.photos([r["id"] for r in shown])
        return {
            "total": len(rows),
            "photos": [
                {
                    "id": r["id"], "camera": r["camera"], "captured": r["captured"], "photo": photos[r["id"]],
                    "class": r["class"],
                    "guess": self._guess(r, mistakes.get(r["id"])),
                }
                for r in shown if r["id"] in photos
            ],
        }

    @staticmethod
    def _guess(row: Any, mistake: dict[str, Any] | None) -> dict[str, Any] | None:
        if mistake is not None:
            return {"class": mistake["guess"], "score": mistake["score"], "familiar": True}
        if row["guess"] is None:
            return None
        return {"class": row["guess"], "score": row["score"], "familiar": bool(row["familiar"])}

    @staticmethod
    def _sorted(rows: list, sort: str) -> list:
        if sort == "unsure":
            # The least certain photos teach a model the most.
            return sorted(rows, key=lambda r: r["score"] if r["guess"] and r["familiar"] else 0.5 if r["guess"] else 2.0)
        if sort == "sure":
            return sorted(rows, key=lambda r: -(r["score"] or 0) if r["familiar"] else 0)
        return rows

    def _similar_first(self, rows: list, like: Sequence[str]) -> list:
        chosen = self.store.sample_rows(like)
        if not chosen or not rows:
            return rows
        encoder = chosen[0]["encoder"]
        comparable = [r for r in rows if r["encoder"] == encoder]
        if not comparable:
            return rows
        vectors = np.stack([unpack(r["vector"]) for r in comparable])
        # Every CLIP image shares a large common component. Remove it so differences rank.
        mean = vectors.mean(axis=0) if len(comparable) >= 20 and chosen[0]["kind"] != "face" else 0.0
        target = unit(np.stack([unpack(c["vector"]) for c in chosen if c["encoder"] == encoder]) - mean)
        vectors = unit(vectors - mean)
        order = np.argsort(-(vectors @ target.T).max(axis=1), kind="stable")
        return [comparable[i] for i in order]

    # -- people --------------------------------------------------------------------

    def _gallery(self) -> Any:
        if self.faces is None or not self.faces.ready:
            raise ValueError("Turn on face recognition to teach Keystone people")
        return self.faces.gallery

    def _person_dir(self, name: Any) -> Path:
        name = clean_name(name)
        root = self._gallery().gallery_dir
        for existing in root.iterdir() if root.is_dir() else ():
            if existing.is_dir() and existing.name.casefold() == name.casefold():
                return existing
        return root / name

    def people(self) -> dict[str, Any]:
        if self.faces is None or not self.faces.ready:
            return {"ready": False, "people": [], "alike": []}
        gallery = self._gallery()
        gallery.maybe_refresh()
        listed: dict[str, dict[str, Any]] = {}
        for entry in list(gallery.entries.values()):
            person = listed.setdefault(entry.person, {"name": entry.person, "photos": 0, "unusable": 0})
            person["photos" if entry.status == "ok" else "unusable"] += 1
        known = sorted(gallery.people.values(), key=lambda p: p.name)
        alike = [
            {"a": a.name, "b": b.name, "score": round(float(a.centroid @ b.centroid), 3)}
            for i, a in enumerate(known) for b in known[i + 1:]
            if float(a.centroid @ b.centroid) >= _SAME_PERSON
        ]
        return {
            "ready": True, "people": sorted(listed.values(), key=lambda p: p["name"].casefold()),
            "alike": sorted(alike, key=lambda p: -p["score"]),
        }

    def person_photos(self, name: str) -> list[dict[str, Any]]:
        folder = self._person_dir(name)
        entries = {e.path: e.status for e in list(self._gallery().entries.values())}
        found = []
        for path in sorted(folder.iterdir()) if folder.is_dir() else ():
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.name.startswith("."):
                continue
            try:
                with Image.open(path) as image:
                    image.draft("RGB", (_PHOTO_SIDE, _PHOTO_SIDE))  # Decode large JPEGs at a reduced size.
                    photo = _jpeg(image, _PHOTO_SIDE)
            except OSError:
                photo = b""
            found.append({
                "file": path.name, "photo": photo, "status": entries.get(f"{folder.name}/{path.name}", "pending"),
            })
        return found

    def face_page(self, like: Sequence[str], offset: int) -> dict[str, Any]:
        rows = self.store.faces(vectors=bool(like))
        if like:
            rows = self._similar_first(rows, like)
        shown = rows[offset:offset + PAGE]
        details = {r["id"]: r for r in self.store.sample_rows([r["id"] for r in shown])}
        gallery = self._gallery() if self.faces is not None and self.faces.ready else None
        cfg = self.config.faces
        listed = []
        for r in shown:
            detail = details.get(r["id"])
            if detail is None:
                continue
            guess = None
            if gallery is not None and r["encoder"] == gallery.analyzer.model_id:
                scores = gallery.score(unpack(detail["vector"]))
                if scores:
                    guess = {
                        "name": scores[0].name, "score": round(scores[0].score, 4),
                        "sure": accepted_margin(
                            scores, min_similarity=cfg.min_similarity, min_margin=cfg.min_margin,
                        ) is not None,
                    }
            listed.append({
                "id": r["id"], "camera": r["camera"], "captured": r["captured"], "photo": detail["photo"],
                "guess": guess,
            })
        return {"total": len(rows), "photos": listed}

    def _write_references(self, name: Any, photos: dict[str, bytes], prefix: str) -> tuple[list[str], list[str]]:
        """Add reference photos and keep only those the recognizer can use. Returns (kept, refused)."""
        gallery = self._gallery()
        with gallery.lock:
            folder = self._person_dir(name)
            created = not folder.exists()
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            for key, photo in photos.items():
                path = folder / f"{prefix}{key}.jpg"
                with open(path, "wb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                    stream.write(photo)
            gallery.sync()
            kept, refused = [], []
            for key in photos:
                entry = gallery.entries.get(f"{folder.name}/{prefix}{key}.jpg")
                if entry is not None and entry.status == "ok":
                    kept.append(key)
                else:
                    refused.append(key)
                    (folder / f"{prefix}{key}.jpg").unlink(missing_ok=True)
            if refused:
                if created and not kept:
                    folder.rmdir()
                gallery.sync()
            return kept, refused

    def name_faces(self, name: Any, ids: Sequence[str]) -> dict[str, int]:
        rows = [r for r in self.store.sample_rows(ids) if r["kind"] == "face" and r["site"] == ""]
        if not rows:
            raise ValueError("These photos are no longer available. Refresh and try again")
        kept, refused = self._write_references(name, {r["id"]: r["photo"] for r in rows}, CAMERA_REFERENCE)
        self.store.delete_samples(kept)  # The gallery now holds the only copy.
        self.store.dismiss(refused, kind="face")
        return {"added": len(kept), "refused": len(refused)}

    def upload_face(self, name: Any, raw: bytes) -> str:
        """Add one photo of a person. Returns its file name, which deletes it again."""
        photo = _read_upload(raw, 1600)
        kept, _refused = self._write_references(name, {uuid4().hex: photo}, "trained-")
        if not kept:
            raise ValueError("No single clear face found. Use a sharp photo of one person")
        return f"trained-{kept[0]}.jpg"

    def merge_people(self, source: Any, target: Any) -> None:
        """Move every photo to ``target``. Also renames, when ``target`` is new."""
        gallery = self._gallery()
        with gallery.lock:
            old = self._person_dir(source)
            new = self._person_dir(target)
            if not old.is_dir():
                raise ValueError("This person no longer exists")
            if new == old:
                new = old.parent / clean_name(target)
                old.rename(new)  # Only the capitalization changed.
            else:
                new.mkdir(mode=0o700, exist_ok=True)
                for path in sorted(old.iterdir()):
                    destination = new / path.name
                    if destination.exists():
                        destination = new / f"{path.stem}-{uuid4().hex[:8]}{path.suffix}"
                    path.rename(destination)
                old.rmdir()
            gallery.sync()
        self.store.rename_matches(old.name, new.name)

    def delete_person_photo(self, name: Any, file: Any) -> None:
        gallery = self._gallery()
        with gallery.lock:
            folder = self._person_dir(name)
            path = next((p for p in folder.iterdir() if p.name == file and p.is_file()), None) if folder.is_dir() else None
            if path is None or path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError("This photo no longer exists")
            path.unlink()
            if not any(folder.iterdir()):
                folder.rmdir()
            gallery.sync()

    def delete_person(self, name: Any) -> None:
        gallery = self._gallery()
        with gallery.lock:
            folder = self._person_dir(name)
            if not folder.is_dir():
                raise ValueError("This person no longer exists")
            for path in list(folder.iterdir()):
                if not path.is_file():
                    raise ValueError("This person's folder contains other folders. Remove it on the server")
            for path in list(folder.iterdir()):
                path.unlink()
            folder.rmdir()
            gallery.sync()
        self.store.delete_matches(folder.name)
