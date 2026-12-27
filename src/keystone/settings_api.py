"""Dashboard endpoints for settings. Every one needs the admin token over TLS or loopback."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from aiohttp import web

from . import settings
from .config import Config

LOG = logging.getLogger(__name__)
_HEADERS = {"Cache-Control": "no-store"}


def register_settings_routes(
    app: web.Application, config: Config, authorize: Callable[[web.Request], Awaitable[None]],
    restart: Callable[[], None] | None,
) -> None:
    lock = asyncio.Lock()

    async def current() -> web.Response:
        body = await asyncio.to_thread(settings.view, config)
        return web.json_response(body | {"canRestart": restart is not None}, headers=_HEADERS)

    def refuse(message: str, status: int) -> web.Response:
        return web.json_response({"error": message}, status=status, headers=_HEADERS)

    async def read(request: web.Request) -> web.Response:
        await authorize(request)
        return await current()

    async def write(request: web.Request) -> web.Response:
        await authorize(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return refuse("Refresh the page and try again", 400)
        async with lock:
            try:
                await asyncio.to_thread(settings.save, config, body.get("changes", {}), body.get("cameras", {}))
            except settings.SettingsError as exc:
                return refuse(str(exc), 400)
            except OSError as exc:
                LOG.warning("Unable to save dashboard settings (%s)", type(exc).__name__)
                return refuse("Keystone could not save your settings", 503)
        # Names only: values can be keys.
        LOG.info("Dashboard changed settings: %s", ", ".join(sorted(body.get("changes", {}))) or "camera names")
        return await current()

    async def restart_now(request: web.Request) -> web.Response:
        await authorize(request)
        if restart is None:
            return refuse("Restart Keystone on the server to use your changes", 409)
        LOG.info("Restarting to use dashboard settings")
        # Let this answer reach the browser first.
        asyncio.get_running_loop().call_later(0.5, restart)
        return web.json_response({"restarting": True}, status=202, headers=_HEADERS)

    app.router.add_get("/api/settings", read)
    app.router.add_put("/api/settings", write)
    app.router.add_post("/api/settings/restart", restart_now)
