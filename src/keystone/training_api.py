"""Dashboard endpoints for teaching Keystone. Every one needs the admin token over TLS or loopback."""

from __future__ import annotations

import asyncio
import base64
import logging
import sqlite3
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import web

from .training import MIN_PHOTOS, Trainer
from .training_model import MIN_MOMENTS
from .training_store import MAX_CLASSES

SceneProvider = Callable[[str, str, int], Awaitable[bytes | None]]

LOG = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
_MAX_SELECTION = 500
_HEADERS = {"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"}


def _ids(value: Any) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_SELECTION or not all(isinstance(i, str) for i in value):
        raise ValueError("Select between 1 and 500 photos")
    return list(dict.fromkeys(value))


def _with_images(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Inline images keep the token out of URLs and need no looser content policy.
    return [
        p | {"photo": "data:image/jpeg;base64," + base64.b64encode(p["photo"]).decode("ascii") if p["photo"] else ""}
        for p in photos
    ]


def register_training_routes(
    app: web.Application, trainer: Trainer, authorize: Callable[[web.Request], Awaitable[None]],
    sites: Callable[[], list[str]], scene_provider: SceneProvider | None = None,
) -> None:
    store = trainer.store

    def overview() -> dict[str, Any]:
        return store.overview() | {
            "people": trainer.people(), "encoder": trainer.encoder, "sites": sites(), "training": trainer.training,
            "minPhotos": MIN_PHOTOS, "minMoments": MIN_MOMENTS, "maxClasses": MAX_CLASSES,
            "sampleDays": store.sample_days, "auto": store.auto(), "learned": store.learned_count(),
        }

    def guarded(handler: Callable[[web.Request], Awaitable[Any]]) -> Callable[[web.Request], Awaitable[web.Response]]:
        async def run(request: web.Request) -> web.Response:
            await authorize(request)
            try:
                return web.json_response(await handler(request), headers=_HEADERS)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400, headers=_HEADERS)
            except (KeyError, TypeError, sqlite3.IntegrityError):
                return web.json_response({"error": "Refresh the page and try again"}, status=400, headers=_HEADERS)
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                LOG.warning("Training request failed (%s)", type(exc).__name__)
                return web.json_response({"error": "Training storage or model unavailable"}, status=503, headers=_HEADERS)
        return run

    async def get_overview(_request: web.Request) -> Any:
        return await asyncio.to_thread(overview)

    async def get_photos(request: web.Request) -> Any:
        q = request.query
        offset = max(0, int(q.get("offset", "0")))
        like = [i for i in q.get("like", "").split(",") if i][:20]
        if "person" in q:
            return {"photos": _with_images(await asyncio.to_thread(trainer.person_photos, q["person"]))}
        if "learned" in q:
            page = await asyncio.to_thread(trainer.learned_page, offset)
        elif "model" in q:
            page = await asyncio.to_thread(
                trainer.page, q["model"], q.get("view", "new"), q.get("sort", "recent"), like, offset
            )
        else:
            page = await asyncio.to_thread(trainer.face_page, like, offset)
        return page | {"photos": _with_images(page["photos"])}

    async def get_scene(request: web.Request) -> Any:
        q = request.query
        source = await asyncio.to_thread(store.scene_source, q["id"], q.get("model", ""), "learned" in q)
        if not source or not scene_provider or (source[0] and source[0] not in sites()):
            return {"scene": None}
        frame = await scene_provider(*source)
        return {"scene": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii") if frame else None}

    async def get_matches(request: web.Request) -> Any:
        after = max(0, int(request.query.get("after", "0")))
        return {
            "matches": await asyncio.to_thread(store.matches, after, _MAX_SELECTION),
            "latest": await asyncio.to_thread(store.last_match),
            "auto": await asyncio.to_thread(store.auto),
        }

    async def change(request: web.Request) -> Any:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        action = data.get("action")
        result: dict[str, Any] | None = None
        if action == "train":
            await trainer.train(data["model"])
        else:
            result = await asyncio.to_thread(apply, action, data)
        LOG.info("Training change %s from %s", action, request.remote)
        return await asyncio.to_thread(overview) | {"result": result}

    def create(data: dict[str, Any]) -> dict[str, Any]:
        site = data.get("site", "")
        if site and site not in sites():
            raise ValueError("Unknown site")
        return {"id": store.create_model(data["name"], data["kind"], data["classes"], site)}

    def confirmed(data: dict[str, Any], run: Callable[[], None]) -> None:
        if data.get("confirm") is not True:
            raise ValueError("Confirmation required")
        run()

    actions: dict[str, Callable[[dict[str, Any]], dict[str, Any] | None]] = {
        "create": create,
        "rename": lambda d: store.rename_model(d["model"], d["name"]),
        "delete": lambda d: confirmed(d, lambda: store.delete_model(d["model"])),
        "addClass": lambda d: store.add_class(d["model"], d["name"]),
        "renameClass": lambda d: store.rename_class(d["model"], d["class"], d["name"]),
        "deleteClass": lambda d: confirmed(d, lambda: store.delete_class(d["model"], d["class"])),
        "label": lambda d: store.label(d["model"], _ids(d["ids"]), d["class"]),
        "link": lambda d: store.label(d["model"], _ids(d["ids"]), d["class"], source=d["source"] or ""),
        "autoTrain": lambda d: store.set_auto_train(d["model"], d["enabled"]),
        "mode": lambda d: store.set_mode(d["model"], d["mode"]),
        "threshold": lambda d: store.set_threshold(d["model"], d["threshold"]),
        "version": lambda d: trainer.use_version(d["model"], d["version"]),
        "nameFaces": lambda d: trainer.name_faces(d["name"], _ids(d["ids"])),
        "dismissFaces": lambda d: store.dismiss(_ids(d["ids"]), kind="face"),
        "auto": trainer.set_auto,
        "keepLearned": lambda d: trainer.keep_learned(_ids(d["ids"])),
        "undoLearned": lambda d: trainer.undo_learned(_ids(d["ids"])),
        "notPerson": lambda d: trainer.not_person(d["person"], d["event"]),
        "differentPeople": lambda d: trainer.different_people(d["a"], d["b"], d["different"]),
        "mergePeople": lambda d: confirmed(d, lambda: trainer.merge_people(d["person"], d["name"])),
        "deletePersonPhoto": lambda d: trainer.delete_person_photo(d["person"], d["file"]),
        "deletePerson": lambda d: confirmed(d, lambda: trainer.delete_person(d["person"])),
    }
    # These change what live events are scored with.
    reloads = {"rename", "delete", "renameClass", "deleteClass", "mode", "threshold"}

    def apply(action: Any, data: dict[str, Any]) -> dict[str, Any] | None:
        handler = actions.get(action) if isinstance(action, str) else None
        if handler is None:
            raise ValueError("Unknown action")
        result = handler(data)
        if action in reloads:
            trainer.reload()
        return result

    async def upload(request: web.Request) -> Any:
        q = request.query
        raw = bytearray()
        async for chunk in request.content.iter_chunked(1 << 16):
            raw += chunk
            if len(raw) > MAX_UPLOAD_BYTES:
                raise ValueError("Use a photo under 15 MB")
        if "person" in q:
            return {"ok": True, "file": await asyncio.to_thread(trainer.upload_face, q["person"], bytes(raw))}
        await trainer.upload(q["model"], q["class"], bytes(raw))
        return {"ok": True}

    async def upkeep(_app: web.Application):
        async def prune() -> None:
            while True:
                try:
                    await asyncio.to_thread(store.prune)
                except (OSError, sqlite3.Error) as exc:
                    LOG.warning("Training retention unavailable (%s)", type(exc).__name__)
                await asyncio.sleep(3600)

        async def retrain() -> None:
            while True:
                await asyncio.sleep(5)
                try:
                    await trainer.train_pending()
                except (OSError, sqlite3.Error) as exc:
                    LOG.warning("Training queue unavailable (%s)", type(exc).__name__)

        tasks = [asyncio.create_task(prune()), asyncio.create_task(retrain())]
        yield
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    app.cleanup_ctx.append(upkeep)
    app.router.add_get("/api/training", guarded(get_overview))
    app.router.add_post("/api/training", guarded(change))
    app.router.add_get("/api/training/scene", guarded(get_scene))
    app.router.add_get("/api/training/matches", guarded(get_matches))
    app.router.add_get("/api/training/photos", guarded(get_photos))
    app.router.add_post("/api/training/photos", guarded(upload))
