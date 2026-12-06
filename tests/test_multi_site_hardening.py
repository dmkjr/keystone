"""Security-hardening tests for multi-site routing (captain review round 6).

Each test pins one finding from the security consult so a regression cannot
silently reopen it.
"""

from __future__ import annotations

import asyncio
import socket

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from keystone.aiport import protect_poll_targets
from keystone.config import (
    Config,
    SiteConfig,
    load_config,
    merge_site_mappings,
    read_sites_overlay,
    write_sites_overlay,
)
from keystone.control import CommandError, ControlService, DeviceStateStore

# --------------------------------------------------------------------------- helpers


class _FakeTransport:
    def __init__(self, peer_ip: str) -> None:
        self._peer_ip = peer_ip

    def get_extra_info(self, key: str, default=None):
        return (self._peer_ip, 54321) if key == "peername" else default


def _adopt_req(path: str, payload: dict, remote: str):
    req = make_mocked_request(
        "POST",
        path,
        headers={"Content-Type": "application/json"},
        transport=_FakeTransport(remote),  # type: ignore[arg-type]
    )
    req.json = lambda: asyncio.sleep(0, result=payload)  # type: ignore[method-assign]
    return req


def _service(tmp_path, monkeypatch, *, sites=None, adopted=False):
    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "unvr.example.invalid"
    cfg.controller.control_port = 7442
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.sites = sites or {}
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    if adopted:
        store.state["adopted"] = True
        store.save()

    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
    )

    import keystone.auth as auth_mod

    monkeypatch.setattr(
        auth_mod.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0))],
    )
    return cfg, store, ctrl


ACME = SiteConfig(
    id="acme",
    controller_host="10.0.5.1",
    controller_ips=["10.0.5.1"],
    trusted_peers=["172.16.0.0/20"],
)


# ------------------------------------------------- 1. hinted adopt requires a peer


async def test_hinted_adopt_rejects_non_peer(tmp_path, monkeypatch):
    """Any LAN caller passing device auth must not adopt/readopt a hinted site."""
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME})

    payload = {
        "username": "ubnt",
        "password": "ubnt",
        "protocol": "wss",
        "token": "tok",
        "hosts": ["10.0.5.1:7442"],
    }
    # 10.9.9.9 is neither the site console nor inside its trusted_peers CIDR.
    for path in ("/api/sites/acme/adopt", "/api/sites/acme/readopt"):
        resp = await ctrl._http_adopt(_adopt_req(path, payload, remote="10.9.9.9"))
        assert resp.status == 403, path
    assert not store.site_adopted("acme")
    assert not store.adopted


# ------------------------------------------ 2. site poll never carries primary key


def test_site_poll_uses_only_its_own_key():
    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    cfg.controller.api_key = "PRIMARY-KEY"
    cfg.sites = {
        "acme": SiteConfig(id="acme", controller_host="10.0.5.1", api_key="ACME-KEY"),
        "beta": SiteConfig(id="beta", controller_host="10.0.6.1"),  # no api_key
    }

    targets = protect_poll_targets(cfg)
    by_host = {host: (key, fp) for host, key, fp, _auto in targets}

    assert by_host["192.0.2.10"][0] == "PRIMARY-KEY"
    assert by_host["10.0.5.1"][0] == "ACME-KEY"
    # A site without its own key is skipped, never polled with the primary's.
    assert "10.0.6.1" not in by_host
    site_keys = [key for host, key, _fp, _a in targets if host != "192.0.2.10"]
    assert "PRIMARY-KEY" not in site_keys


# ------------------------------- 3. site-socket commands cannot touch primary state


async def test_site_socket_factory_reset_keeps_primary(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    assert store.adopted and store.site_adopted("acme")

    await ctrl._dispatch_command("factoryReset", {}, site_id="acme")

    assert store.adopted is True, "site factoryReset must not clear primary adoption"
    assert not store.site_adopted("acme")


async def test_site_socket_change_password_rejected(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    before = dict(store.state.get("credential") or {})

    with pytest.raises(CommandError) as err:
        await ctrl._dispatch_command(
            "changeUserPassword",
            {"username": "ubnt", "passwordOld": "ubnt", "passwordNew": "hunter2"},
            site_id="acme",
        )
    assert err.value.code == 403
    assert dict(store.state.get("credential") or {}) == before
    assert store.adopted is True


async def test_site_socket_console_info_scoped(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    store.state["console_info"] = {"consoleName": "Primary"}
    store.save()

    await ctrl._dispatch_command(
        "setConsoleInfo", {"controller": {"consoleName": "Acme"}}, site_id="acme"
    )

    assert store.state["console_info"]["consoleName"] == "Primary"
    assert store.state["sites"]["acme"]["console_info"]["consoleName"] == "Acme"


# ------------------------------------------------ 4. media URLs stay in their site


def _worker_stub(cfg: Config):
    from keystone.worker import WorkerService

    stub = object.__new__(WorkerService)
    stub.config = cfg
    return stub


def test_site_media_url_scoped_to_site_host():
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    cfg.controller.media_port = 7444
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}
    stub = _worker_stub(cfg)

    token = worker_mod._JOB_SITE.set("acme")
    try:
        assert stub.media_origin == "https://10.0.5.1:7444"
        assert stub._resolve_controller_url("/x.mp4") == "https://10.0.5.1:7444/x.mp4"
        # Naming the PRIMARY console's media from a site job must be refused.
        with pytest.raises(ValueError):
            stub._resolve_controller_url("https://192.0.2.10:7444/x.mp4")
        assert stub._resolve_controller_url("https://10.0.5.1:7444/x.mp4").startswith(
            "https://10.0.5.1"
        )
    finally:
        worker_mod._JOB_SITE.reset(token)

    # Primary context is unchanged.
    assert stub.media_origin == "https://192.0.2.10:7444"


def test_unknown_site_media_url_rejected():
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    stub = _worker_stub(cfg)

    token = worker_mod._JOB_SITE.set("ghost")
    try:
        with pytest.raises(ValueError):
            stub._resolve_controller_url("/x.mp4")
    finally:
        worker_mod._JOB_SITE.reset(token)


# ------------------------------------- 5. overlay merge keeps config.yaml sites


def test_disabled_site_survives_restart(tmp_path):
    """A site disabled through the dashboard must stay disabled after reload."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "controller": {"host": "192.0.2.10"},
                "state_dir": str(tmp_path / "state"),
                "sites": {"acme": {"controller_host": "10.0.5.1"}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(config_path, use_env=False)
    assert cfg.sites["acme"].enabled is True

    # What PUT /api/sites persists: only the overlay.
    write_sites_overlay(tmp_path / "state", {"acme": {"enabled": False}})

    reloaded = load_config(config_path, use_env=False)
    assert reloaded.sites["acme"].enabled is False, "dashboard disable must survive restart"
    assert reloaded.sites["acme"].controller_host == "10.0.5.1"


def test_put_overlay_does_not_drop_config_file_sites(tmp_path):
    base = {"acme": {"controller_host": "10.0.5.1"}}
    overlay = {"beta": {"controller_host": "10.0.6.1", "enabled": False}}

    merged = merge_site_mappings(base, overlay)
    assert set(merged) == {"acme", "beta"}
    assert merged["acme"]["controller_host"] == "10.0.5.1"
    assert merged["beta"]["enabled"] is False

    # An overlay entry may update a config-file site without erasing it.
    merged2 = merge_site_mappings(base, {"acme": {"enabled": False}})
    assert merged2["acme"]["controller_host"] == "10.0.5.1"
    assert merged2["acme"]["enabled"] is False


def test_overlay_absent_leaves_config_sites(tmp_path):
    write_sites_overlay(tmp_path, {})
    assert read_sites_overlay(tmp_path) == {}


# ----------------------------------- 6/7. admin token gate + limiter behaviour


def _sites_app(cfg: Config):
    from keystone.web_ui import create_status_app

    return create_status_app(lambda: {}, events_provider=lambda: [], config=cfg)


def _route_handler(app, method: str, path: str):
    for route in app.router.routes():
        if route.method == method and route.resource and route.resource.canonical == path:
            return route.handler
    raise AssertionError(f"{method} {path} not registered")


def _sites_req(method: str, path: str, *, remote: str = "127.0.0.1", token: str | None = None):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["x-token"] = token
    req = make_mocked_request(
        method,
        path,
        headers=headers,
        transport=_FakeTransport(remote),  # type: ignore[arg-type]
    )
    req.json = lambda: asyncio.sleep(0, result={"sites": {}})  # type: ignore[method-assign]
    return req


async def test_put_sites_rejects_primary_api_key_as_token():
    """controller.api_key must not unlock the site-admin endpoints."""
    cfg = Config()
    cfg.controller.api_key = "PRIMARY-KEY"
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPUnauthorized):
        await handler(_sites_req("PUT", "/api/sites", token="PRIMARY-KEY"))

    ok = await handler(_sites_req("PUT", "/api/sites", token="ADMIN-TOKEN"))
    assert ok.status == 200


async def test_put_sites_requires_admin_token_configured():
    cfg = Config()
    cfg.controller.api_key = "PRIMARY-KEY"  # not sufficient
    cfg.web.admin_token = ""
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPServiceUnavailable):
        await handler(_sites_req("PUT", "/api/sites", token="PRIMARY-KEY"))


async def test_put_sites_requires_loopback_or_tls():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPForbidden):
        await handler(
            _sites_req("PUT", "/api/sites", remote="10.1.1.5", token="ADMIN-TOKEN")
        )


async def test_tokenless_reads_do_not_consume_the_limiter():
    """Ordinary dashboard polls must not lock out writes (shared proxy IP)."""
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    get_handler = _route_handler(app, "GET", "/api/sites")
    put_handler = _route_handler(app, "PUT", "/api/sites")

    for _ in range(30):
        resp = await get_handler(_sites_req("GET", "/api/sites", remote="10.1.1.5"))
        assert resp.status == 200

    ok = await put_handler(_sites_req("PUT", "/api/sites", token="ADMIN-TOKEN"))
    assert ok.status == 200


async def test_non_ascii_token_is_401_not_500():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "GET", "/api/sites")

    resp = await handler(_sites_req("GET", "/api/sites", token="tökén"))
    assert resp.status == 200  # read still answers, just not as an authorized read
    body = resp.text or ""
    assert "controller_ips" not in body


async def test_non_ascii_token_on_put_is_401():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPUnauthorized):
        await handler(_sites_req("PUT", "/api/sites", token="tökén"))
