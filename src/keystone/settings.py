"""Settings the dashboard can change.

Changes are kept in ``<state_dir>/settings.json`` and applied over config.yaml and the
environment at startup, so config.yaml is never rewritten. Addresses, ports, file paths,
program paths and dashboard access are deliberately absent: a mistake there could lock
people out of the dashboard, or run something else on the host.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from keystone_perception.vlm import SUBJECT_TYPES

from .config import (
    CameraContextConfig,
    Config,
    _as_str_list,
    lookup_camera_config,
    write_private_json,
)
from .face import DETECTOR_MODELS, RECOGNIZER_MODELS
from .lpr import PLATE_DETECTORS, PLATE_FORMATS, PLATE_OCR_MODELS

LOG = logging.getLogger(__name__)
MAX_TEXT = 4000
MAX_CAMERAS = 500


@dataclass(frozen=True)
class Setting:
    path: str
    label: str
    kind: str  # bool | int | float | choice | choices | text | longtext | url | secret
    help: str = ""
    options: tuple[tuple[str, str], ...] = ()
    low: float | None = None
    high: float | None = None
    unit: str = ""
    advanced: bool = False
    key: str = ""  # For an address: the secret that is sent to it
    vendor: str = ""  # For an address: the setting that picks the company when the address is empty


@dataclass(frozen=True)
class Group:
    id: str
    label: str
    summary: str
    settings: tuple[Setting, ...]


def _same(*names: str) -> tuple[tuple[str, str], ...]:
    return tuple((name, name) for name in names)


GROUPS = (
    Group("faces", "Faces", "Recognize people your cameras see.", (
        Setting("faces.enabled", "Face recognition", "bool"),
        Setting("faces.native_protect", "Send faces to Protect", "bool",
                "Shows recognized faces in Protect's own face list."),
        Setting("faces.min_similarity", "Match strictness", "float",
                "Higher means fewer wrong names, but more people left unnamed.", low=0.1, high=0.95),
        Setting("faces.min_margin", "Lead over the next person", "float",
                "How much better the best match must be than the runner-up.", low=0, high=0.5),
        Setting("faces.min_face_px", "Smallest face", "int",
                "Smaller faces are skipped. Lower it for distant cameras.", low=16, high=400, unit="pixels"),
        Setting("faces.propagate", "Carry names between cameras", "bool",
                "Keeps a name when the same person walks past another camera."),
        Setting("faces.min_sharpness", "Sharpness needed", "float",
                "Blurrier faces are skipped.", low=0, high=500, advanced=True),
        Setting("faces.max_frames", "Pictures checked per event", "int", low=1, high=32, advanced=True),
        Setting("faces.detector", "Face finder", "choice", options=_same(*DETECTOR_MODELS), advanced=True),
        Setting("faces.recognizer", "Face matcher", "choice",
                "Changing it re-reads every saved photo, and match scores will differ.",
                _same(*RECOGNIZER_MODELS), advanced=True),
    )),
    Group("captions", "Descriptions", "Describe each event in words.", (
        Setting("vision.provider", "Service", "choice", options=(
            ("disabled", "Off"), ("ollama", "Ollama"), ("openai", "OpenAI"),
            ("openai-compatible", "OpenAI-compatible server"), ("anthropic", "Anthropic"),
            ("gemini", "Google Gemini"), ("workers-ai", "Cloudflare Workers AI"),
            ("openvino", "Built in (OpenVINO)"),
        )),
        Setting("vision.model", "Model", "text"),
        Setting("vision.base_url", "Server address", "url", key="vision.api_key", vendor="vision.provider"),
        Setting("vision.api_key", "API key", "secret"),
        Setting("vision.language", "Language", "text", "Leave empty for English."),
        Setting("vision.caption_object_types", "Describe only", "choices", "Leave all off to describe everything.",
                tuple((kind, kind.capitalize()) for kind in SUBJECT_TYPES)),
        Setting("vision.custom_prompt", "Extra instructions", "longtext"),
        Setting("vision.max_frames", "Pictures per description", "int", low=1, high=12, advanced=True),
        Setting("vision.frame_layout", "Picture layout", "choice",
                options=(("separate", "Separate"), ("strip", "One strip"), ("hybrid", "Both")), advanced=True),
        Setting("vision.timeout_seconds", "Time limit", "float", low=5, high=600, unit="seconds", advanced=True),
        Setting("vision.max_tokens", "Answer length limit", "int", low=32, high=8192, unit="tokens", advanced=True),
        Setting("vision.keep_alive", "Keep model loaded", "text", "Ollama only, for example 30m.", advanced=True),
    )),
    Group("plates", "License plates", "Read plates on vehicles.", (
        Setting("lpr.enabled", "Plate reading", "bool"),
        Setting("lpr.native_protect", "Send plates to Protect", "bool"),
        Setting("lpr.min_ocr_confidence", "Reading strictness", "float",
                "Higher means fewer misread plates, but more missed ones.", low=0.05, high=0.99),
        Setting("lpr.plate_formats", "Plate formats", "choices",
                options=tuple((name, name.upper()) for name in PLATE_FORMATS)),
        Setting("lpr.stationary_cooldown_seconds", "Ignore a parked car for", "int", low=0, high=604800, unit="seconds"),
        Setting("lpr.min_plate_px", "Smallest plate", "int", low=8, high=512, unit="pixels", advanced=True),
        Setting("lpr.max_frames", "Pictures checked per event", "int", low=1, high=32, advanced=True),
        Setting("lpr.detector", "Plate finder", "choice", options=_same(*PLATE_DETECTORS), advanced=True),
        Setting("lpr.ocr_model", "Plate reader model", "choice", options=_same(*PLATE_OCR_MODELS), advanced=True),
        Setting("lpr.reader", "Read plates with", "choice",
                options=(("local", "This computer"), ("openai", "OpenAI-compatible service")), advanced=True),
        Setting("lpr.openai_base_url", "Service address", "url", key="lpr.openai_api_key", advanced=True),
        Setting("lpr.openai_model", "Service model", "text", advanced=True),
        Setting("lpr.openai_api_key", "Service API key", "secret", advanced=True),
    )),
    Group("speech", "Speech", "Turn speech on cameras into text.", (
        Setting("stt.enabled", "Speech to text", "bool", "Check the recording laws where you are before turning this on."),
        Setting("stt.backend", "Run on", "choice",
                options=(("onnx", "This computer"), ("openvino", "This computer (OpenVINO)"), ("openai", "OpenAI-compatible service"))),
        Setting("stt.model", "Model", "text", "On this computer: whisper-tiny, whisper-base or whisper-small."),
        Setting("stt.language", "Language code", "text", "For example en. Leave empty to detect it."),
        Setting("stt.max_audio_seconds", "Longest recording", "float", low=5, high=3600, unit="seconds", advanced=True),
        Setting("stt.base_url", "Service address", "url", key="stt.api_key", advanced=True),
        Setting("stt.api_key", "Service API key", "secret", advanced=True),
    )),
    Group("animals", "Animals", "Tell your own animals apart.", (
        Setting("animal_reid.enabled", "Animal recognition", "bool"),
        Setting("animal_reid.shadow", "Practice mode", "bool", "Collects sightings to review without naming animals in Protect."),
        Setting("animal_reid.review_days", "Keep sightings for", "int", low=1, high=365, unit="days", advanced=True),
        Setting("animal_reid.review_limit", "Most sightings kept", "int", low=10, high=10000, advanced=True),
    )),
    Group("search", "Search and photos", "Find Anything search and face photo cleanup.", (
        Setting("embeddings.enabled", "Find Anything search", "bool", "Training and animal recognition need this too."),
        Setting("embeddings.retroactive_processing", "Index older events", "bool", "Lets Protect send past events to be searchable."),
        Setting("embeddings.reverification", "Double-check results", "bool", advanced=True),
        Setting("embeddings.retroactive_batch_delay_ms", "Pause between older events", "int", low=0, high=60000,
                unit="milliseconds", advanced=True),
        Setting("enhance.enabled", "Face photo cleanup", "bool", "Sharpens a face when you ask for it in Protect."),
        Setting("enhance.backend", "Cleanup method", "choice",
                options=(("gfpgan", "GFPGAN (best)"), ("pillow", "Basic"))),
        Setting("enhance.idle_unload_seconds", "Free memory after", "int", "0 keeps it loaded.", low=0, high=86400,
                unit="seconds", advanced=True),
    )),
    Group("training", "Training", "Photos collected to teach Keystone.", (
        Setting("training.enabled", "Collect photos", "bool"),
        Setting("training.sample_days", "Keep unlabelled photos for", "int", low=1, high=365, unit="days"),
        Setting("training.sample_limit", "Most unlabelled photos", "int", low=100, high=100000),
    )),
    Group("aiport", "Virtual AI Port", "Adds detections to cameras not made by UniFi, or without their own.", (
        Setting("aiport.enabled", "Virtual AI Port", "bool",
                "Needs TCP port 443 free on this computer. Then adopt it in Protect and pair cameras to it."),
        Setting("aiport.confidence_threshold", "Detection strictness", "float",
                "Higher means fewer false alerts, but more missed ones.", low=0.05, high=0.95),
        Setting("aiport.detect_fps", "Checks per second", "float", "Per camera. Higher uses more power.", low=0.1, high=30),
        Setting("aiport.detector_variant", "Detector", "choice", options=(
            ("yolox_tiny", "Tiny (fastest)"), ("yolox_s", "Small"), ("yolox_m", "Medium"), ("yolox_l", "Large (most accurate)"))),
        Setting("aiport.package_enabled", "Packages", "bool"),
        Setting("aiport.audio_vad_enabled", "Speech sounds", "bool"),
        Setting("aiport.audio_alarms_enabled", "Alarm sounds", "bool", "Smoke alarms, glass breaking, barking and more."),
        Setting("aiport.animal_clip_verify", "Double-check animals", "bool", advanced=True),
        Setting("aiport.motion_crops", "Small-motion checks", "int", "Looks closer at small moving things. 0 is off.",
                low=0, high=4, advanced=True),
    )),
    Group("alerts", "Alerts", "Send events to other systems.", (
        Setting("notifier.webhook_url", "Webhook address", "secret", "May contain a private token, so it is not shown again."),
        Setting("notifier.mqtt_host", "MQTT server", "text", key="notifier.mqtt_password"),
        Setting("notifier.mqtt_port", "MQTT port", "int", low=1, high=65535, advanced=True),
        Setting("notifier.mqtt_username", "MQTT username", "text"),
        Setting("notifier.mqtt_password", "MQTT password", "secret"),
        Setting("notifier.mqtt_topic_prefix", "MQTT topic prefix", "text", advanced=True),
    )),
    Group("protect", "Protect", "Link to your UniFi Protect console.", (
        Setting("controller.api_key", "Protect API key", "secret",
                "Lets Keystone use your camera names. Create one in UniFi under Integrations."),
    )),
)
SETTINGS = {setting.path: setting for group in GROUPS for setting in group.settings}


class SettingsError(ValueError):
    """A message that is safe and useful to show in the dashboard."""


def _known(values: Any) -> dict[str, Any]:
    # A newer or older Keystone may have saved settings this one does not have.
    return {k: v for k, v in values.items() if k in SETTINGS} if isinstance(values, dict) else {}


@dataclass
class Overlay:
    values: dict[str, Any] = field(default_factory=dict)
    cameras: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Any) -> Overlay:
        raw = raw if isinstance(raw, dict) else {}
        cameras = raw.get("cameras")
        return cls(
            _known(raw.get("values")),
            {k: v for k, v in cameras.items() if isinstance(v, dict)} if isinstance(cameras, dict) else {},
        )


@dataclass
class SettingsState:
    """What startup found: the server's own configuration, and the changes applied over it."""

    base: Config
    saved: dict[str, Any]  # The saved values it read
    applied: dict[str, Any]  # What runs: the same, unless they no longer fit config.yaml
    error: str = ""


def _path(state_dir: Path) -> Path:
    # load_config runs this before state_dir is expanded.
    return Path(state_dir).expanduser() / "settings.json"


def _read(state_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads(_path(state_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        LOG.warning("Ignoring unreadable %s (%s)", _path(state_dir), type(exc).__name__)
        return {}
    return raw if isinstance(raw, dict) else {}


def _write(state_dir: Path, document: dict[str, Any]) -> None:
    write_private_json(_path(state_dir), document)


def read_overlay(state_dir: Path) -> Overlay:
    return Overlay.parse(_read(state_dir))


def _get(config: Config, path: str) -> Any:
    section, name = path.split(".")
    return getattr(getattr(config, section), name)


def _with_overlay(base: Config, overlay: Overlay) -> Config:
    config = copy.deepcopy(base)
    for path, value in overlay.values.items():
        section, name = path.split(".")
        setattr(getattr(config, section), name, _clean(SETTINGS[path], value))
    for camera_id, entry in overlay.cameras.items():
        existing = lookup_camera_config(config.cameras, camera_id)
        key = next((k for k, v in config.cameras.items() if v is existing), camera_id)
        config.cameras[key] = replace(existing or CameraContextConfig(), **_clean_camera(entry))
    return config


def apply_settings(config: Config) -> Config:
    """Return the resolved config with dashboard changes, or the last ones that worked if those no longer fit."""
    document = _read(config.state_dir)
    overlay = Overlay.parse(document)
    base = copy.deepcopy(config)
    error = str(document.get("error") or "")
    for candidate in (overlay, replace(overlay, values=_known(document.get("good")))):
        try:
            resolved = _with_overlay(base, candidate).resolve_defaults()
            applied = candidate.values
            break
        except (ValueError, TypeError) as exc:
            LOG.warning("Dashboard settings were not applied: %s", exc)
            error = error or f"Your saved settings were not used: {exc}"
    else:
        resolved = config.resolve_defaults()  # Raises when config.yaml itself is wrong.
        applied = {}
    resolved.settings_state = SettingsState(base, overlay.values, applied, error)
    return resolved


def confirm_start(config: Config) -> None:
    """Remember the settings Keystone just started with, to return to if later ones do not work."""
    state = config.settings_state
    if state is None:
        return
    document = _read(config.state_dir)
    if state.applied != _known(document.get("good")):
        _write(config.state_dir, document | {"good": state.applied})


def undo_failed_start(config: Config, reason: BaseException) -> bool:
    """Go back to the last settings that worked. False when settings did not cause the failure."""
    state = config.settings_state
    if state is None:
        return False
    document = _read(config.state_dir)
    good = _known(document.get("good"))
    if state.applied == good:
        return False
    LOG.error("Keystone could not start with the new dashboard settings; restoring the previous ones: %s", reason)
    _write(config.state_dir, document | {
        "values": good, "error": f"Keystone could not start with your last changes, so they were undone. {reason}",
    })
    return True


def _clean(setting: Setting, value: Any) -> Any:
    def bad(message: str) -> SettingsError:
        return SettingsError(f"{setting.label}: {message}")

    if setting.kind == "bool":
        if not isinstance(value, bool):
            raise bad("choose on or off")
        return value
    if setting.kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise bad("enter a number")
        if setting.kind == "int" and value != int(value):
            raise bad("enter a whole number")
        if not setting.low <= value <= setting.high:
            raise bad(f"enter a number from {setting.low:g} to {setting.high:g}")
        return int(value) if setting.kind == "int" else float(value)
    allowed = {option for option, _ in setting.options}
    if setting.kind == "choices":
        if not isinstance(value, list) or not all(isinstance(v, str) and v in allowed for v in value):
            raise bad("choose from the list")
        return list(dict.fromkeys(value))
    if not isinstance(value, str) or len(value) > MAX_TEXT:
        raise bad("enter shorter text")
    value = value.strip()
    if setting.kind == "choice" and value not in allowed:
        raise bad("choose from the list")
    if setting.kind != "longtext" and any(ord(ch) < 32 for ch in value):
        raise bad("enter one line of text")
    if setting.kind == "secret" and value.startswith("${"):
        # config.yaml may name an environment variable. The dashboard must not reach the host's environment.
        raise bad("enter the key itself")
    if setting.kind == "url" and value:
        try:
            parts = urlsplit(value)
            valid = parts.scheme in ("http", "https") and parts.hostname and not parts.username and not parts.password
        except ValueError:
            valid = False
        if not valid:
            raise bad("enter an address starting with http:// or https://, without a username or password")
    return value


def _clean_camera(entry: Any) -> dict[str, str]:
    if not isinstance(entry, dict) or set(entry) - {"name", "hint"}:
        raise SettingsError("A camera can only be given a name and a note")
    limits = {"name": 80, "hint": 500}
    cleaned = {}
    for key, value in entry.items():
        if not isinstance(value, str) or len(value) > limits[key]:
            raise SettingsError(f"Keep a camera's {'name' if key == 'name' else 'note'} under {limits[key]} characters")
        cleaned[key] = " ".join(value.split())
    return cleaned


def _destination(address: Any) -> str:
    text = str(address or "").strip()
    try:
        parts = urlsplit(text)
        return f"{parts.scheme}://{parts.netloc}".lower() if parts.netloc else text.lower()
    except ValueError:
        return text


def _endpoint(config: Config, setting: Setting) -> tuple[str, Any, Any]:
    vendor = _get(config, setting.vendor) if setting.vendor else None
    return _destination(_get(config, setting.path)), vendor, _get(config, setting.key)


def _guard_secrets(base: Config, current: Config, candidate: Config, changes: Mapping[str, Any]) -> None:
    """Never send a stored key to an address its owner did not enter it for."""
    for setting in SETTINGS.values():
        if not setting.key or not _get(candidate, setting.key) or changes.get(setting.key):
            continue
        # A key belongs to where it is used now, or to where config.yaml uses it. No other mix is safe.
        if _endpoint(candidate, setting) not in (_endpoint(current, setting), _endpoint(base, setting)):
            changed = " or ".join(SETTINGS[path].label for path in (setting.vendor, setting.path) if path)
            raise SettingsError(f"{changed}: enter the {SETTINGS[setting.key].label} again when you change this")
    webhook = candidate.notifier
    if webhook.webhook_headers and _destination(webhook.webhook_url) != _destination(base.notifier.webhook_url):
        raise SettingsError("Webhook address: this one sends headers set in config.yaml, so change it there")


def save(config: Config, changes: Any, cameras: Any) -> None:
    """Check and store changes. ``None`` returns a setting or camera to the server's own value."""
    state = config.settings_state
    if state is None:
        raise SettingsError("Settings cannot be changed on this server")
    if not isinstance(changes, dict) or not isinstance(cameras, dict):
        raise SettingsError("Refresh the page and try again")
    document = _read(config.state_dir)
    saved = Overlay.parse(document)
    values, names = dict(saved.values), dict(saved.cameras)
    for path, value in changes.items():
        if path not in SETTINGS:
            raise SettingsError("Refresh the page and try again")
        if value is None:
            values.pop(path, None)
        else:
            values[path] = _clean(SETTINGS[path], value)
    for camera_id, entry in cameras.items():
        if not re.fullmatch(r"[A-Za-z0-9:_.-]{1,64}", camera_id):
            raise SettingsError("Refresh the page and try again")
        if entry is None:
            names.pop(camera_id, None)
        else:
            names[camera_id] = names.get(camera_id, {}) | _clean_camera(entry)
    if len(names) > MAX_CAMERAS:
        raise SettingsError("Too many cameras have names")
    overlay = Overlay(values, names)
    candidate = _with_overlay(state.base, overlay)
    try:
        current = _with_overlay(state.base, saved)
    except SettingsError:
        current = state.base  # Saved by another version, and not in use.
    _guard_secrets(state.base, current, candidate, changes)
    try:
        # The same checks startup makes, so a saved change cannot stop Keystone from starting.
        candidate.resolve_defaults()
    except (ValueError, TypeError) as exc:
        raise SettingsError(str(exc)) from exc
    _write(config.state_dir, {"values": values, "cameras": names, "good": document.get("good", state.applied)})
    state.error = ""
    if cameras:
        # Names and notes are read as they are needed, so they apply at once.
        config.cameras = candidate.cameras


def view(config: Config) -> dict[str, Any]:
    """Everything the Settings page shows. Secrets are reported only as set or not."""
    state = config.settings_state
    if state is None:
        return {"groups": [], "cameras": {}, "restartNeeded": False, "error": ""}
    saved = read_overlay(config.state_dir)

    def describe(setting: Setting) -> dict[str, Any]:
        server = _get(state.base, setting.path)
        if setting.kind == "bool":
            server = bool(server)
        elif setting.kind == "choices" and isinstance(server, str):
            server = _as_str_list(server)
        value = saved.values.get(setting.path, server)
        if setting.kind == "secret":
            server, value = bool(server), bool(value)
        return {
            "path": setting.path, "label": setting.label, "kind": setting.kind, "help": setting.help,
            "options": [{"value": v, "label": label} for v, label in setting.options],
            "min": setting.low, "max": setting.high, "unit": setting.unit, "advanced": setting.advanced,
            "value": value, "serverValue": server, "changed": setting.path in saved.values,
        }

    return {
        "groups": [
            {"id": g.id, "label": g.label, "summary": g.summary, "settings": [describe(s) for s in g.settings]}
            for g in GROUPS
        ],
        "cameras": {key: {"name": cam.name, "hint": cam.hint} for key, cam in config.cameras.items()},
        "restartNeeded": saved.values != state.saved,
        "error": state.error,
    }
