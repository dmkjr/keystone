"""Acting on a sure face match alone: the percentage, learning new photos and taking them back."""

import io
import sqlite3

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.config import Config, FacesConfig
from keystone.face import DetectedFace, FaceAnalyzer, FaceDetection, FaceGallery
from keystone.face_confidence import Confidence, fit
from keystone.training import Trainer
from keystone.training_store import TrainingStore, pack
from keystone.web_ui import create_status_app

TOKEN = {"x-token": "teach-me"}
FRAME = (240, 240)


def look(person, number, alike=0.8):
    """Two looks at one person are ``alike`` squared apart. Different people score near zero."""
    v = np.zeros(512, dtype=np.float32)
    v[person], v[100 + number] = alike, np.sqrt(1 - alike**2)
    return v


def shot(person, number):
    """A picture whose color says who it shows (red) and which look it is (green)."""
    buf = io.BytesIO()
    Image.new("RGB", FRAME, (person * 50, number * 10, 0)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


class ColorAnalyzer:
    model_id, ready = "faces", True
    detect_and_embed = FaceAnalyzer.detect_and_embed

    def detect(self, _image, **_):
        return [FaceDetection(np.array([20.0, 20.0, 200.0, 200.0]), 0.9, np.zeros((5, 2)), FRAME[0], FRAME[1])]

    def embed_detections(self, image, found, **_):
        red, green, _ = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        for d in found:
            d.embedding, d.quality_ok, d.sharpness = look(round(red / 50), round(green / 10)), True, 100.0


class NoEmbedder:
    cache_id = "clip-test"


@pytest.fixture
def config(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.web.admin_token = TOKEN["x-token"]
    return cfg


@pytest.fixture
def household(config, tmp_path):
    """Alex (1) has four confirmed photos and Sam (2) has three."""
    root = tmp_path / "faces"
    for person, name, count in ((1, "Alex", 4), (2, "Sam", 3)):
        (root / name).mkdir(parents=True)
        for i in range(count):
            (root / name / f"{i}.jpg").write_bytes(shot(person, i))
    gallery = FaceGallery(FacesConfig(enabled=True, gallery_dir=str(root)), ColorAnalyzer())
    gallery.sync()
    trainer = Trainer(config, NoEmbedder(), type("F", (), {"ready": True, "gallery": gallery, "analyzer": gallery.analyzer})())
    trainer.reload()
    return trainer, gallery, root


async def visit(trainer, event, person, number, frames=2):
    gallery, faces = trainer.faces.gallery, []
    for ts in range(1, frames + 1):
        picture = shot(person, number)
        [found] = gallery.analyzer.detect(None)
        gallery.analyzer.embed_detections(Image.open(io.BytesIO(picture)), [found])
        faces.append(DetectedFace(found, picture, ts, gallery.match(found, frame_ts=ts)))
    trainer.observe(None, "cam", event, [], faces, [f.match for f in faces if f.match])
    await trainer.close()
    assert trainer.last_error is None


def learned_files(root, name="Alex"):
    return sorted(p.name for p in (root / name).glob("camera-learned-*"))


async def test_a_sure_match_is_learned_and_needs_no_naming(household):
    trainer, gallery, root = household
    await visit(trainer, "sure", 1, 9)
    [found] = trainer.store.matches(0, 10)
    assert found["name"] == "Alex" and found["sure"] >= 0.95
    assert len(learned_files(root)) == 1
    assert trainer.store.faces() == []
    # A stranger is still offered for naming and never learned.
    await visit(trainer, "stranger", 4, 9)
    assert len(trainer.store.faces()) == 1
    assert len(gallery.people["Alex"].templates) == 5 and len(gallery.confirmed["Alex"].templates) == 4


async def test_learning_is_slow_varied_and_never_from_one_frame(household, monkeypatch):
    trainer, _gallery, root = household
    await visit(trainer, "one-frame", 1, 9, frames=1)
    await visit(trainer, "same-look", 1, 0)
    assert learned_files(root) == []
    await visit(trainer, "new", 1, 9)
    await visit(trainer, "too-soon", 1, 10)
    assert len(learned_files(root)) == 1
    monkeypatch.setattr("keystone.training._LEARN_SECONDS", 0)
    for number in range(10, 18):
        await visit(trainer, f"later-{number}", 1, number)
    # Learned photos never outnumber the four a person confirmed. The oldest make room.
    assert len(learned_files(root)) == 4
    assert {r["file"] for r in trainer.store.learned()} == set(learned_files(root))


async def test_only_confirmed_photos_decide_what_is_learned(household):
    trainer, gallery, root = household
    # A wrong photo that got in must not bring in more of the same stranger.
    for i in range(3):
        (root / "Alex" / f"camera-learned-wrong{i}.jpg").write_bytes(shot(4, i))
    gallery.sync()
    scores = gallery.score(look(4, 9))
    assert scores[0].name == "Alex" and scores[0].score > 0.45
    await visit(trainer, "stranger", 4, 9)
    assert len(learned_files(root)) == 3


async def test_too_few_confirmed_photos_means_a_person_decides(household):
    trainer, gallery, root = household
    (root / "Sam" / "0.jpg").unlink()
    gallery.sync()
    await visit(trainer, "sam", 2, 9)
    assert trainer.store.matches(0, 10)[0]["sure"] == 0
    assert learned_files(root, "Sam") == [] and len(trainer.store.faces()) == 1
    cursor = trainer.store.last_match()
    trainer.upload_face("Sam", shot(2, 0))
    [upgraded] = trainer.store.matches(cursor, 10)
    assert upgraded["sure"] >= 0.8 and upgraded["frames"] == 2
    assert trainer.store.faces() == []


async def test_off_keeps_every_face_for_naming(household):
    trainer, _gallery, root = household
    trainer.store.set_auto({"learn": False})
    await visit(trainer, "no-learning", 1, 9)
    assert learned_files(root) == [] and trainer.store.faces() == []
    trainer.store.set_auto({"on": False, "learn": True})
    await visit(trainer, "off", 1, 10)
    assert learned_files(root) == [] and len(trainer.store.faces()) == 1


async def test_undo_takes_the_photo_back_and_remembers(household):
    trainer, gallery, root = household
    await visit(trainer, "evt", 1, 9)
    [row] = trainer.learned_page(0)["photos"]
    assert (row["name"], row["camera"]) == ("Alex", "cam") and row["photo"]
    trainer.undo_learned([row["id"]])
    assert learned_files(root) == [] and trainer.learned_page(0)["total"] == 0
    assert trainer.store.matches(0, 10) == []
    assert len(trainer.store.faces()) == 1  # Offered for naming again.
    assert gallery.score(look(1, 9))[0].refused
    assert not gallery.score(look(1, 2))[0].refused  # Alex is still recognized.
    trainer.reload()
    assert gallery.score(look(1, 9))[0].refused
    trainer.recheck_faces()
    assert len(trainer.store.faces()) == 1 and not trainer.store.matches(0, 10)


async def test_a_ruled_out_face_waits_for_a_person_instead_of_going_to_the_next_best(household):
    trainer, gallery, _root = household
    mixed = 0.6 * look(1, 9, 1.0) + 0.5 * look(2, 9, 1.0)
    mixed /= np.linalg.norm(mixed)
    trainer.store.correct("Alex", "evt", 0.6, "faces", pack(mixed))
    trainer.reload()
    first, second = gallery.score(mixed)
    assert (first.name, first.refused, second.name, second.refused) == ("Alex", True, "Sam", False)
    [found] = gallery.analyzer.detect(None)
    found.embedding, found.quality_ok = mixed, True
    assert gallery.match(found) is None


async def test_keep_makes_a_learned_photo_confirmed(household):
    trainer, gallery, root = household
    await visit(trainer, "evt", 1, 9)
    trainer.keep_learned([trainer.learned_page(0)["photos"][0]["id"]])
    assert learned_files(root) == [] and trainer.learned_page(0)["total"] == 0
    assert len(gallery.confirmed["Alex"].templates) == 5


async def test_a_wrong_name_can_be_reported_by_event(household):
    trainer, gallery, _root = household
    trainer.store.set_auto({"learn": False})
    await visit(trainer, "evt", 1, 9)
    trainer.not_person("alex", "evt")
    trainer.not_person("Alex", "evt")  # A repeated request changes nothing.
    assert trainer.store.matches(0, 10) == []
    assert gallery.score(look(1, 9))[0].refused
    # Corrections follow the person and go with them.
    trainer.merge_people("Alex", "Alexander")
    assert [c[0] for c in trainer.store.corrections("faces")] == ["Alexander"]
    trainer.delete_person("Alexander")
    assert trainer.store.corrections("faces") == []


async def test_automatic_naming_is_changed_over_the_api(household, config):
    trainer, _gallery, _root = household
    await visit(trainer, "evt", 1, 9)
    app = create_status_app(dict, list, config=config, trainer=trainer)
    async with TestClient(TestServer(app)) as client:
        async def change(status=200, **data):
            response = await client.post("/api/training", json=data, headers=TOKEN)
            assert response.status == status
            return await response.json()

        state = await change(action="auto", sure=0.9)
        assert state["auto"] == {"on": True, "sure": 0.9, "learn": True} and state["learned"] == 1
        for bad in ({"sure": 0.2}, {"sure": "high"}, {"on": 1}, {}):
            await change(400, action="auto", **bad)
        response = await client.get("/api/training/matches", headers=TOKEN)
        assert (await response.json())["auto"]["sure"] == 0.9
        assert (await client.get("/api/training/photos?learned=1")).status in (401, 403)
        [photo] = (await (await client.get("/api/training/photos?learned=1", headers=TOKEN)).json())["photos"]
        assert photo["photo"].startswith("data:image/jpeg")
        undone = await change(action="undoLearned", ids=[photo["id"]])
        assert undone["learned"] == 0 and undone["result"] == {"undone": [{"name": "Alex", "event": "evt"}]}


def test_an_older_store_gains_the_new_columns(tmp_path):
    with sqlite3.connect(tmp_path / "training.sqlite3") as db:
        db.execute(
            "CREATE TABLE matches(id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT NOT NULL, camera TEXT NOT NULL,"
            "event TEXT NOT NULL, name TEXT NOT NULL, similarity REAL NOT NULL, margin REAL NOT NULL,"
            "frames INTEGER NOT NULL, captured INTEGER NOT NULL, created INTEGER NOT NULL, UNIQUE(site, event, name))"
        )
        db.execute("INSERT INTO matches VALUES(1,'','cam','evt','Alex',0.7,0.5,2,1,1)")
    store = TrainingStore(tmp_path, sample_days=30, sample_limit=10)
    assert store.matches(0, 10)[0]["sure"] == 0
    assert store.auto() == {"on": True, "sure": 0.8, "learn": True}


def test_confidence_follows_the_household_but_stays_cautious():
    assert fit([], []) == Confidence()
    default, taught = Confidence(), fit([0.42] * 30, [0.1] * 30)
    assert taught.sure(0.45) > default.sure(0.45)
    fooled = fit([0.7] * 30, [0.1] * 30 + [0.55] * 6)
    assert fooled.sure(0.55) < default.sure(0.55)
    assert default.sure(0.3) < 0.05 and default.sure(1.0) == 0.99


async def test_undoing_two_people_from_one_event_offers_both_faces_again(household):
    trainer, _gallery, root = household
    await visit(trainer, "evt", 1, 9)
    await visit(trainer, "evt", 2, 9)
    first, second = trainer.learned_page(0)["photos"]
    trainer.undo_learned([first["id"]])
    trainer.undo_learned([second["id"]])
    assert learned_files(root) == [] and learned_files(root, "Sam") == []
    assert len(trainer.store.faces()) == 2


async def test_confirming_faces_revisits_older_events_without_teaching_from_guesses(household):
    trainer, gallery, root = household
    await visit(trainer, "older", 3, 8)
    await visit(trainer, "unknown", 4, 7)
    await visit(trainer, "training", 3, 9)
    trainer.upload_face("Pat", shot(3, 1))
    trainer.upload_face("Pat", shot(3, 2))
    assert trainer.face_page([], 0)["total"] == 3
    by_event = {r["event"]: r["id"] for r in trainer.store.sample_rows([r["id"] for r in trainer.store.faces()])}
    trainer.name_faces("Pat", [by_event["training"]])
    [remaining] = trainer.face_page([], 0)["photos"]
    assert remaining["id"] == by_event["unknown"]
    [match] = trainer.store.matches(0, 10)
    assert (match["event"], match["name"], match["frames"]) == ("older", "Pat", 1)
    assert match["sure"] >= 0.8
    assert len(gallery.confirmed["Pat"].templates) == 3 and not learned_files(root, "Pat")


async def test_refresh_keeps_ambiguous_crops_and_respects_concurrent_dismissal(household, monkeypatch):
    trainer, gallery, _root = household
    base = dict(site="", camera="cam", tracker=0, kind="face", captured=123, encoder="old",
                vector=np.zeros(128), photo=shot(1, 9))
    ambiguous, dismissed = trainer.store.add_samples([dict(base, event="pair"), dict(base, event="single", captured=124)])
    detect = gallery.analyzer.detect

    def detect_during_review(image, **kwargs):
        found = detect(image, **kwargs)
        if not trainer.store.sample_rows([dismissed])[0]["dismissed"]:
            trainer.store.dismiss([dismissed], kind="face")
            return found
        return found + detect(image, **kwargs)

    monkeypatch.setattr(gallery.analyzer, "detect", detect_during_review)
    await trainer.refresh_faces()
    assert [r["id"] for r in trainer.store.faces()] == [ambiguous]
    assert all(r["encoder"] == "old" for r in trainer.store.sample_rows([ambiguous, dismissed]))
    assert not trainer.store.matches(0, 10)


async def test_model_change_refreshes_only_pending_local_faces_and_rechecks_them(household):
    trainer, gallery, _root = household
    base = dict(site="", camera="cam", tracker=0, kind="face", captured=123, encoder="old",
                vector=np.zeros(128), photo=shot(1, 9))
    ids = trainer.store.add_samples([
        dict(base, event="broken", photo=b"invalid"), dict(base, event="known"),
        dict(base, event="unknown", photo=shot(4, 9)), dict(base, event="other", site="other"),
        dict(base, event="dismissed"), dict(base, event="current", encoder="faces", vector=look(4, 9)),
    ])
    trainer.store.dismiss([ids[4]], kind="face")
    await trainer.refresh_faces()
    rows = {r["event"]: r for r in trainer.store.sample_rows(ids)}
    assert {k for k, r in rows.items() if r["encoder"] == "old"} == {"broken", "other", "dismissed"}
    assert rows["current"]["vector"] == pack(look(4, 9))
    assert rows["unknown"]["vector"] == pack(look(4, 9))
    assert rows["known"]["dismissed"] and rows["known"]["photo"] == base["photo"]
    assert [m["event"] for m in trainer.store.matches(0, 10)] == ["known"]
    assert {r["id"] for r in trainer.store.faces()} == {ids[0], ids[2], ids[5]}
    assert trainer.store.auto()["sure"] == 0.8
    gallery.analyzer.model_id = "newer"
    trainer.set_auto({"on": False})
    await trainer.refresh_faces()
    assert {r["encoder"] for r in trainer.store.faces()} == {"old", "newer"}
    assert not trainer.store.sample_rows([ids[5]])[0]["dismissed"]


def test_recheck_respects_settings_and_only_resolves_eligible_local_samples(household):
    trainer, _gallery, _root = household
    trainer.set_auto({"on": False})
    vector = look(1, 9, 0.59)
    base = dict(site="", camera="cam", tracker=0, kind="face", captured=123, encoder="faces",
                vector=vector, photo=shot(1, 9))
    eligible, stale, foreign, dismissed = trainer.store.add_samples([
        dict(base, event="eligible"), dict(base, event="stale", encoder="old"),
        dict(base, event="foreign", site="other"), dict(base, event="dismissed"),
    ])
    trainer.store.dismiss([dismissed], kind="face")
    trainer.recheck_faces()
    assert {r["id"] for r in trainer.store.faces()} == {eligible, stale}
    trainer.set_auto({"on": True, "sure": 0.99})
    assert not trainer.store.matches(0, 10)
    trainer.set_auto({"sure": 0.5})
    [found] = trainer.store.matches(0, 10)
    assert found["event"] == "eligible" and 0.5 <= found["sure"] < 0.99
    assert [r["id"] for r in trainer.store.faces()] == [stale]
    assert not trainer.store.sample_rows([foreign])[0]["dismissed"]


def test_saved_upload_survives_failed_recheck_and_pending_face_can_retry(household, monkeypatch, caplog):
    trainer, _gallery, root = household
    trainer.store.add_samples([dict(site="", camera="cam", event="older", tracker=0, kind="face",
                                    captured=123, encoder="faces", vector=look(1, 9), photo=shot(1, 9))])

    def unavailable(_matches):
        raise sqlite3.OperationalError("private detail")

    with monkeypatch.context() as patch:
        patch.setattr(trainer.store, "accept_faces", unavailable)
        filename = trainer.upload_face("Alex", shot(1, 8))

    assert list((root / "Alex").glob("trained-*")) == [root / "Alex" / filename]
    assert trainer.last_error == "face recheck: OperationalError"
    assert "face recheck" in caplog.text and "private detail" not in caplog.text
    assert len(trainer.store.faces()) == 1
    trainer.recheck_faces()
    assert not trainer.store.faces()
    assert [m["event"] for m in trainer.store.matches(0, 10)] == ["older"]
