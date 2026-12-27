"""Settings saved from the dashboard."""

import asyncio
import json
import stat

import pytest
from aiohttp.test_utils import TestClient, TestServer

from keystone import cli, settings
from keystone.config import load_config
from keystone.web_ui import create_status_app

TOKEN = {"x-token": "change-me"}
YAML = """
state_dir: {state}
web: {{admin_token: change-me}}
faces: {{enabled: false, min_similarity: 0.5}}
vision: {{provider: openai, model: m, base_url: "https://ai.example/v1", api_key: file-key}}
cameras: {{cam-a: {{name: Old, face_scan_rotations: [90]}}}}
"""


@pytest.fixture
def load(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(YAML.format(state=tmp_path / "state"))
    return lambda: load_config(path, use_env=False)


def saved(config):
    return json.loads((config.state_dir / "settings.json").read_text())


def shown(config, path):
    return next(s for g in settings.view(config)["groups"] for s in g["settings"] if s["path"] == path)


def test_every_setting_exists_and_its_current_value_is_allowed():
    config = load_config(None, use_env=False)
    for path, setting in settings.SETTINGS.items():
        value = settings._get(config, path)
        settings._clean(setting, bool(value) if setting.kind == "bool" else value)
        assert not setting.key or settings.SETTINGS[setting.key].kind == "secret"


def test_saved_settings_apply_at_the_next_start_and_reset(load):
    config = load()
    settings.save(config, {"faces.enabled": True, "faces.min_similarity": 0.6}, {})
    assert not config.faces.enabled and settings.view(config)["restartNeeded"]
    assert stat.S_IMODE((config.state_dir / "settings.json").stat().st_mode) == 0o600

    config = load()
    assert config.faces.enabled and config.faces.min_similarity == 0.6
    assert not settings.view(config)["restartNeeded"]
    entry = shown(config, "faces.min_similarity")
    assert (entry["value"], entry["serverValue"], entry["changed"]) == (0.6, 0.5, True)

    settings.save(config, {"faces.min_similarity": None}, {})
    assert load().faces.min_similarity == 0.5


def test_saved_settings_win_over_the_environment(load, tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_FACES_ENABLED", "false")
    settings.save(load(), {"faces.enabled": True}, {})
    assert load_config(tmp_path / "config.yaml").faces.enabled


@pytest.mark.parametrize(("path", "value"), [
    ("web.admin_token", "mine"), ("ffmpeg_path", "/bin/sh"), ("embeddings.coreai_python", "/bin/sh"),
    ("faces.enabled", "yes"), ("faces.min_similarity", 7), ("faces.min_similarity", float("nan")),
    ("faces.min_similarity", True), ("faces.min_face_px", 40.5), ("faces.detector", "other"),
    ("lpr.plate_formats", ["mars"]), ("vision.base_url", "file:///etc/passwd"),
    ("vision.base_url", "https://user:pw@ai.example"), ("vision.api_key", "${HOME}"), ("vision.model", "a\nb"),
])
def test_unsafe_or_wrong_values_are_refused(load, path, value):
    config = load()
    with pytest.raises(settings.SettingsError):
        settings.save(config, {path: value}, {})
    assert not (config.state_dir / "settings.json").exists()


def test_a_combination_startup_would_reject_is_refused(load):
    with pytest.raises(settings.SettingsError, match="stt.base_url is required"):
        settings.save(load(), {"stt.enabled": True, "stt.backend": "openai", "stt.model": "m"}, {})


def test_a_stored_key_is_never_sent_to_a_new_address(load):
    config = load()
    with pytest.raises(settings.SettingsError, match="API key again"):
        settings.save(config, {"vision.base_url": "https://evil.example/v1"}, {})
    settings.save(config, {"vision.base_url": "https://ai.example/v2"}, {})
    settings.save(config, {"vision.base_url": "https://other.example", "vision.api_key": "other-key"}, {})
    with pytest.raises(settings.SettingsError, match="API key again"):
        settings.save(config, {"vision.base_url": None}, {})
    settings.save(config, {"vision.base_url": None, "vision.api_key": None}, {})
    assert load().vision.api_key == "file-key"


def test_a_stored_key_is_never_sent_to_another_company(load):
    config = load()
    config.settings_state.base.vision.base_url = ""
    with pytest.raises(settings.SettingsError, match="Service or Server address: enter the API key again"):
        settings.save(config, {"vision.provider": "gemini"}, {})
    settings.save(config, {"vision.provider": "gemini", "vision.api_key": "gemini-key"}, {})
    with pytest.raises(settings.SettingsError, match="API key again"):
        settings.save(config, {"vision.provider": None}, {})


def test_the_servers_own_key_never_goes_to_an_address_set_here(load):
    config = load()
    settings.save(config, {"vision.base_url": "https://other.example", "vision.api_key": "other-key"}, {})
    with pytest.raises(settings.SettingsError, match="API key again"):
        settings.save(config, {"vision.api_key": None}, {})


def test_webhook_headers_from_the_server_are_not_sent_elsewhere(load):
    config = load()
    config.settings_state.base.notifier.webhook_headers = {"Authorization": "Bearer x"}
    with pytest.raises(settings.SettingsError, match="headers"):
        settings.save(config, {"notifier.webhook_url": "https://evil.example"}, {})


def test_camera_names_apply_at_once_and_keep_other_camera_settings(load):
    config = load()
    settings.save(config, {}, {"CAM-A": {"name": " Front  Door "}, "cam-b": {"name": "Garage", "hint": "Gym"}})
    assert (config.cameras["cam-a"].name, config.cameras["cam-a"].face_scan_rotations) == ("Front Door", [90])
    assert not settings.view(config)["restartNeeded"]
    assert load().cameras["cam-b"].hint == "Gym"
    settings.save(config, {}, {"CAM-A": None})
    assert config.cameras["cam-a"].name == "Old"


def test_settings_that_no_longer_fit_are_skipped_but_reported(load, tmp_path):
    settings.save(load(), {"faces.enabled": True}, {})
    path = tmp_path / "state" / "settings.json"
    path.write_text(json.dumps({"values": {"faces.min_similarity": 9, "gone.setting": 1}, "good": {"lpr.enabled": True}}))
    config = load()
    assert config.faces.min_similarity == 0.5 and config.lpr.enabled
    view = settings.view(config)
    assert "not used" in view["error"] and not view["restartNeeded"]
    path.write_text("{broken")
    assert not load().faces.enabled


async def test_a_start_that_fails_returns_to_the_settings_that_worked(load, monkeypatch):
    class Runtime:
        def __init__(self, config, restart):
            self.config, self.restart = config, restart

        async def start(self):
            if self.config.aiport.enabled:
                raise OSError("port 443 is in use")
            self.restart()

        async def stop(self):
            pass

    monkeypatch.setattr(cli, "KeystoneRuntime", Runtime)
    config = load()
    settings.save(config, {"faces.enabled": True}, {})
    config = load()
    assert await cli._run_daemon(config) is True
    settings.save(config, {"aiport.enabled": True}, {"cam-b": {"name": "Garage"}})

    assert await cli._run_daemon(load()) is True
    config = load()
    assert config.faces.enabled and not config.aiport.enabled and config.cameras["cam-b"].name == "Garage"
    assert "port 443 is in use" in settings.view(config)["error"]
    # The explanation survives the good start, until something is saved.
    await cli._run_daemon(config)
    assert "error" in saved(config)
    settings.save(config, {"faces.enabled": False}, {})
    assert "error" not in saved(config)

    # Settings are not blamed for a failure they did not cause.
    async def broken(_self):
        raise RuntimeError("disk")

    config = load()
    settings.confirm_start(config)
    monkeypatch.setattr(Runtime, "start", broken)
    with pytest.raises(RuntimeError, match="disk"):
        await cli._run_daemon(config)


async def test_settings_api_needs_the_token_and_never_shows_keys(load):
    config = load()
    restarted = asyncio.Event()
    app = create_status_app(dict, list, config=config, restart=restarted.set)
    async with TestClient(TestServer(app)) as client:
        for method, url in (("GET", ""), ("PUT", ""), ("POST", "/restart")):
            assert (await client.request(method, f"/api/settings{url}")).status == 401
            proxied = await client.request(method, f"/api/settings{url}", headers=TOKEN | {"X-Forwarded-For": "192.0.2.9"})
            assert proxied.status == 403
        body = await (await client.get("/api/settings", headers=TOKEN)).text()
        assert "file-key" not in body and "change-me" not in body and '"canRestart": true' in body

        response = await client.put("/api/settings", headers=TOKEN, json={"changes": {"vision.api_key": "new-key"}})
        assert response.status == 200 and "new-key" not in await response.text()
        for bad in ([], {"changes": []}, {"changes": {"nope": 1}}, {"cameras": {"../x": {"name": "a"}}}):
            assert (await client.put("/api/settings", headers=TOKEN, json=bad)).status == 400
        assert (await client.post("/api/settings/restart", headers=TOKEN)).status == 202
        await asyncio.wait_for(restarted.wait(), 5)

    async with TestClient(TestServer(create_status_app(dict, list, config=config))) as client:
        assert (await client.post("/api/settings/restart", headers=TOKEN)).status == 409
