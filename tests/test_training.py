"""Teaching Keystone: learning, storage, live naming and dashboard access."""

import asyncio
import base64
import io
import json
import threading

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.config import Config, SiteConfig
from keystone.face import FaceDetection, FaceMatch
from keystone.training import MIN_PHOTOS, Observation, Trainer
from keystone.training_model import THRESHOLDS, Classifier, fit, held_out, report
from keystone.training_store import TrainingStore
from keystone.web_ui import create_status_app

TOKEN = {"x-token": "teach-me"}
RNG = np.random.default_rng(7)
CENTERS = {name: RNG.normal(size=768) for name in ("truck", "van", "street", "boat")}


def vector(name, spread=0.5):
    v = CENTERS[name] + spread * RNG.normal(size=768) + 3.0  # CLIP vectors share a large common part.
    return (v / np.linalg.norm(v)).tolist()


def jpeg(color="green", size=(400, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


class FakeEmbedder:
    cache_id = "clip-test"

    def __init__(self):
        self.calls = 0

    async def embed_image_crops(self, _data, regions):
        self.calls += 1
        return [vector("truck") for _ in regions]


@pytest.fixture
def config(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.web.admin_token = TOKEN["x-token"]
    return cfg


@pytest.fixture
def trainer(config):
    return Trainer(config, FakeEmbedder(), None)


def seen(name, tracker=1, captured=0, kind="vehicle"):
    return Observation(tracker, captured, kind, (0.1, 0.1, 0.6, 0.9), vector(name), jpeg())


def add(trainer, name, count, *, kind="vehicle", site="", encoder=None):
    """Store photos from separate visits and return their ids."""
    start = trainer.store.overview()["photos"]
    return trainer.store.add_samples([
        dict(site=site, camera="cam", event=f"{name}-{start}-{i}", tracker=1, kind=kind, captured=(start + i) * 600_000,
             encoder=encoder or trainer.encoder, vector=vector(name), photo=jpeg())
        for i in range(count)
    ])


def model(trainer, names=("Pool truck",), site=""):
    key = trainer.store.create_model("Trucks", "vehicle", list(names), site)
    found = next(m for m in trainer.store.overview()["models"] if m["id"] == key)
    return key, {c["name"]: c["id"] for c in found["classes"]}


async def trained(trainer, mode="live"):
    key, classes = model(trainer)
    trainer.store.label(key, add(trainer, "truck", 8), classes["Pool truck"])
    trainer.store.label(key, add(trainer, "street", 8) + add(trainer, "van", 8), classes["Something else"])
    await trainer.train(key)
    trainer.store.set_mode(key, mode)
    trainer.reload()
    return key, classes


# -- learning ------------------------------------------------------------------------


def dataset(per_class=10):
    names = ["truck", "van", "street"]
    x = np.array([vector(n) for n in names for _ in range(per_class)], dtype=np.float32)
    y = np.repeat(np.arange(3), per_class)
    return x, y, np.arange(len(y)), names


def test_classifier_learns_survives_storage_and_rejects_the_unfamiliar():
    x, y, groups, names = dataset()
    model = Classifier.loads(fit(x, y, groups, names).dumps())
    probabilities, familiar = model.predict(np.array([vector(n) for n in names]))
    assert probabilities.argmax(axis=1).tolist() == [0, 1, 2]
    assert familiar[np.arange(3), np.arange(3)].all()
    _, familiar = model.predict(np.array([vector("boat")]))
    assert not familiar.any()


def test_held_out_scores_never_come_from_the_same_visit():
    # Labels are random, but each visit repeats one image. Leaking visits across folds would score near 100%.
    base = np.array([vector("truck", 1.0) for _ in range(40)], dtype=np.float32)
    x, groups = np.repeat(base, 4, axis=0), np.repeat(np.arange(40), 4)
    y = np.repeat(np.arange(40) % 2, 4)
    best, _ = held_out(x, y, groups, ["a", "b"])
    assert (best == y).mean() < 0.75


def test_report_counts_every_image_once_and_keeps_strangers_quiet():
    x, y, groups, names = dataset()
    best, confidence = held_out(x, y, groups, names)
    result = report(y, best, confidence, names, "street")
    assert [p["threshold"] for p in result["curve"]] == list(THRESHOLDS)
    for point in result["curve"]:
        wrong_named = sum(c["wrong"] for c in point["classes"])
        assert wrong_named == point["wrong"]
        assert point["right"] + point["quiet"] == sum(c["right"] for c in point["classes"])
    assert result["threshold"] in THRESHOLDS


def test_one_mistake_does_not_raise_the_starting_threshold():
    # 36 right and 2 wrong at the usual threshold; a higher one would lose 10 right names to avoid one mistake.
    labels = np.array([0] * 36 + [1] * 24)
    best = np.array([0] * 36 + [0] * 2 + [1] * 22)
    confidence = np.array([0.99] * 26 + [0.82] * 10 + [0.99, 0.82] + [0.99] * 22)
    assert report(labels, best, confidence, ["truck", "other"], "other")["threshold"] == 0.8


# -- service -------------------------------------------------------------------------


async def test_live_model_names_known_subjects_only(trainer):
    key, _ = await trained(trainer)
    [found] = trainer.observe(None, "cam", "evt", [seen("truck")])
    assert (found.name, found.kind, found.model) == ("Pool truck", "vehicle", "Trucks")
    assert trainer.named(None, "cam", "evt") == [found]
    for stranger in ("street", "van", "boat"):
        assert trainer.observe(None, "cam", stranger, [seen(stranger)]) == []
    assert trainer.observe(None, "cam", "person", [seen("truck", kind="person")]) == []
    # A repeated event replaces its earlier answer.
    assert trainer.observe(None, "cam", "evt", [seen("street")]) == [] == trainer.named(None, "cam", "evt")
    for mode in ("trial", "off"):
        trainer.store.set_mode(key, mode)
        trainer.reload()
        assert trainer.observe(None, "cam", mode, [seen("truck")]) == []
    await trainer.close()


async def test_models_and_photos_stay_within_their_site(trainer):
    key, classes = await trained(trainer)
    assert trainer.observe("branch", "cam", "evt", [seen("truck")]) == []
    [foreign] = add(trainer, "truck", 1, site="branch")
    [person] = add(trainer, "truck", 1, kind="person")
    for sample in (foreign, person):
        with pytest.raises(ValueError, match="no longer available"):
            trainer.store.label(key, [sample], classes["Pool truck"])
        assert sample not in {p["id"] for p in trainer.page(key, "new", "recent", [], 0)["photos"]}
    await trainer.close()


async def test_events_become_photos_once(trainer):
    items = [seen("truck", captured=5)]
    trainer.observe(None, "cam", "evt", items)
    trainer.observe(None, "cam", "evt", items)
    # The same parked car triggers a second event.
    trainer.observe(None, "cam", "later", items)
    trainer.observe(None, "cam", "other", [seen("van")])
    await trainer.close()
    key, _ = model(trainer)
    page = trainer.page(key, "new", "recent", [], 0)
    assert page["total"] == 2
    assert Image.open(io.BytesIO(page["photos"][0]["photo"])).size == (200, 160)


async def test_storage_failure_never_reaches_event_processing(trainer, monkeypatch):
    await trained(trainer)
    monkeypatch.setattr(trainer.store, "add_samples", lambda rows: (_ for _ in ()).throw(OSError()))
    assert trainer.observe(None, "cam", "evt", [seen("truck")])
    await trainer.close()
    assert trainer.last_error == "storage: OSError"
    monkeypatch.setattr(trainer, "_recognize", lambda *a: 1 / 0)
    assert trainer.observe(None, "cam", "evt", [seen("truck")]) == []
    await trainer.close()


async def test_training_explains_what_is_missing(trainer):
    key, classes = model(trainer, ["Pool truck", "Mail van"])
    trainer.store.label(key, add(trainer, "truck", MIN_PHOTOS), classes["Pool truck"])
    with pytest.raises(ValueError, match="Mail van"):
        await trainer.train(key)
    # Many frames of one visit do not count as separate examples.
    same = trainer.store.add_samples([
        dict(site="", camera="cam", event=f"one-{i}", tracker=1, kind="vehicle", captured=1000 + i,
             encoder=trainer.encoder, vector=vector("van"), photo=jpeg()) for i in range(10)
    ])
    trainer.store.label(key, same, classes["Mail van"])
    with pytest.raises(ValueError, match="separate visits"):
        await trainer.train(key)
    assert trainer.training is None


async def test_automatic_training_uses_confirmed_edits_and_keeps_live_settings(trainer, monkeypatch):
    store = trainer.store
    key, names = model(trainer)
    now = 1_000_000_000_000
    monkeypatch.setattr("keystone.training.time.time_ns", lambda: now)
    store.label(key, add(trainer, "truck", 8), names["Pool truck"])
    now += 20_000_000_000
    await trainer.train_pending()
    assert store.overview()["models"][0]["version"] is None
    store.label(key, add(trainer, "street", 8), names["Something else"])
    waiting = add(trainer, "truck", 1)
    await trainer.train_pending()
    assert not store.overview()["models"][0]["versions"]
    now += 20_000_000_000
    await trainer.train_pending()
    first = store.overview()["models"][0]
    assert first["version"] and first["mode"] == "trial" and not first["pendingTraining"]
    assert store.candidates(key, "new")[0]["guess"] == names["Pool truck"]
    store.set_mode(key, "live")
    store.set_threshold(key, 0.91)
    store.set_auto_train(key, False)
    store.label(key, waiting, names["Pool truck"])
    now += 20_000_000_000
    await trainer.train_pending()
    assert store.overview()["models"][0]["version"] == first["version"]
    store.set_auto_train(key, True)
    store.set_mode(key, "off")
    now += 20_000_000_000
    await trainer.train_pending()
    assert store.overview()["models"][0]["version"] == first["version"]
    store.set_mode(key, "live")
    await trainer.train_pending()
    second = store.overview()["models"][0]
    assert second["threshold"] == 0.91 and second["mode"] == "live"
    assert second["version"] != first["version"] and second["waiting"] == 0
    store.label(key, add(trainer, "van", 1), "skip")
    assert not store.overview()["models"][0]["pendingTraining"]


async def test_changed_encoder_pauses_the_model_until_retrained(trainer):
    key, _ = await trained(trainer)
    trainer.embedder.cache_id = "clip-other"
    trainer.reload()
    assert trainer.observe(None, "cam", "evt", [seen("truck")]) == []
    await trainer.train(key)
    assert trainer.embedder.calls == 24
    assert trainer.status()["liveModels"] == 1
    await trainer.close()


async def test_removing_a_name_retires_versions_that_know_it(trainer):
    key, classes = await trained(trainer)
    trainer.store.delete_class(key, classes["Pool truck"])
    trainer.reload()
    assert trainer.observe(None, "cam", "evt", [seen("truck")]) == []
    await trainer.close()
    [found] = trainer.store.overview()["models"]
    assert found["version"] is None and found["versions"] == []


async def test_similar_and_unsure_orders(trainer):
    key, classes = await trained(trainer)
    add(trainer, "van", 12)
    trucks = add(trainer, "truck", 12)
    page = trainer.page(key, "new", "recent", trucks[:1], 0)
    assert {p["id"] for p in page["photos"][:12]} == set(trucks)
    active = trainer._active[0]
    trainer._score_waiting(key, active.classifier)
    sure = trainer.page(key, "new", "sure", [], 0)["photos"]
    assert sure[0]["guess"]["score"] >= sure[-1]["guess"]["score"]


def test_retention_keeps_labelled_photos(tmp_path):
    store = TrainingStore(tmp_path / "t", sample_days=30, sample_limit=3)
    ids = store.add_samples([
        dict(site="", camera="c", event=str(i), tracker=1, kind="vehicle", captured=i, encoder="e",
             vector=vector("truck"), photo=b"x") for i in range(8)
    ])
    key = store.create_model("Trucks", "vehicle", ["Pool truck"])
    cls = store.overview()["models"][0]["classes"][0]["id"]
    store.label(key, ids[:2], cls)
    store.label(key, ids[2:3], "skip")
    assert store.prune() == 3
    assert {r["id"] for r in store.sample_rows(ids)} == {*ids[:2], *ids[5:]}
    assert (tmp_path / "t" / "training.sqlite3").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("name", ["", " ", "../up", "a/b", ".hidden", "x" * 61, None, "bad\nname\x00"])
def test_names_are_safe_as_folders(trainer, name):
    with pytest.raises(ValueError):
        trainer.store.create_model("Trucks", "vehicle", [name])


# -- people --------------------------------------------------------------------------


class FakeGallery:
    """Accepts any photo except those that are too small, like the real reference check."""

    def __init__(self, root):
        self.lock = threading.RLock()
        self.gallery_dir, self.entries, self.people = root, {}, {}
        self.analyzer = type("A", (), {"model_id": "faces"})()

    def sync(self, force=False):
        self.entries = {}
        for path in sorted(self.gallery_dir.glob("*/*.jpg")):
            status = "ok" if Image.open(path).width >= 100 else "small"
            key = f"{path.parent.name}/{path.name}"
            self.entries[key] = type("E", (), {"path": key, "person": path.parent.name, "status": status})()
        self.people = {
            name: type("P", (), {"name": name, "centroid": np.ones(4) / 2})()
            for name in {e.person for e in self.entries.values()}
        }

    maybe_refresh = sync

    def set_corrections(self, _corrections):
        pass

    def score(self, _vector):
        return []


@pytest.fixture
def people(config, tmp_path):
    root = tmp_path / "faces"
    root.mkdir()
    faces = type("F", (), {"ready": True, "gallery": FakeGallery(root)})()
    return Trainer(config, FakeEmbedder(), faces), root


def face(trainer, count=1, size=(200, 200), site=""):
    return trainer.store.add_samples([
        dict(site=site, camera="cam", event=f"face-{size}-{i}", tracker=0, kind="face", captured=i, encoder="faces",
             vector=np.ones(512), photo=jpeg(size=size)) for i in range(count)
    ])


def test_naming_faces_keeps_only_usable_references(people):
    trainer, root = people
    good, small = face(trainer, 2), face(trainer, 1, (50, 50))
    assert trainer.name_faces("Alex Doe", good + small) == {"added": 2, "refused": 1}
    assert len(list((root / "Alex Doe").iterdir())) == 2
    assert trainer.face_page([], 0)["total"] == 0
    # A different capitalization is the same person.
    trainer.name_faces("alex doe", face(trainer, 1, (300, 300)))
    assert [p.name for p in root.iterdir()] == ["Alex Doe"]


def test_only_camera_faces_are_marked_as_already_checked(people):
    trainer, root = people
    trainer.name_faces("Alex", face(trainer))
    file = trainer.upload_face("Sam", jpeg(size=(200, 200)))
    assert (root / "Sam" / file).is_file()
    assert [p.name.split("-")[0] for p in (root / "Alex").iterdir()] == ["camera"]
    assert [p.name.split("-")[0] for p in (root / "Sam").iterdir()] == ["trained"]


def test_refused_first_photo_leaves_no_empty_person(people):
    trainer, root = people
    assert trainer.name_faces("Sam", face(trainer, 1, (50, 50))) == {"added": 0, "refused": 1}
    assert not list(root.iterdir())


def test_faces_from_other_sites_cannot_join_the_shared_gallery(people):
    trainer, root = people
    foreign = face(trainer, site="branch")
    assert trainer.face_page([], 0)["total"] == 0
    with pytest.raises(ValueError):
        trainer.name_faces("Alex", foreign)
    assert not list(root.iterdir())


async def test_different_people_is_pair_specific_reversible_and_follows_gallery_changes(people, config):
    trainer, root = people
    for name in ("Alex", "Blair", "Casey"):
        (root / name).mkdir()
        (root / name / "01.jpg").write_bytes(jpeg())
    assert len(trainer.people()["alike"]) == 3
    app = create_status_app(dict, list, config=config, trainer=trainer)
    async with TestClient(TestServer(app)) as client:
        change = {"action": "differentPeople", "a": "Blair", "b": "Alex", "different": True}
        assert (await client.post("/api/training", json=change)).status in (401, 403)
        for invalid in ({"a": "Missing"}, {"a": "Alex"}, {"different": "false"}):
            assert (await client.post("/api/training", headers=TOKEN, json=change | invalid)).status == 400
        for different in (True, True, False, True):
            response = await client.post("/api/training", headers=TOKEN, json=change | {"different": different})
            assert response.status == 200
            state = (await response.json())["people"]
            assert len(state["alike"]) == (2 if different else 3)
            assert state["different"] == ([{"a": "Alex", "b": "Blair"}] if different else [])
            assert [p["photos"] for p in state["people"]] == [1, 1, 1]
    trainer = Trainer(config, FakeEmbedder(), trainer.faces)
    trainer.merge_people("Alex", "Zoe")
    assert trainer.people()["different"] == [{"a": "Blair", "b": "Zoe"}]
    trainer.merge_people("Zoe", "Casey")
    assert not trainer.people()["alike"]
    trainer.delete_person_photo("Blair", "01.jpg")
    trainer.upload_face("Blair", jpeg())
    assert len(trainer.people()["alike"]) == 1


def test_merge_keeps_every_photo(people):
    trainer, root = people
    for name in ("Alex", "Alex Doe"):
        (root / name).mkdir()
        (root / name / "01.jpg").write_bytes(jpeg())
    assert trainer.people()["alike"][0]["score"] >= 0.45
    trainer.merge_people("Alex", "Alex Doe")
    assert [p.name for p in root.iterdir()] == ["Alex Doe"]
    assert len(list((root / "Alex Doe").iterdir())) == 2
    trainer.merge_people("Alex Doe", "alex doe")
    assert [p.name for p in root.iterdir()] == ["alex doe"]


def test_people_changes_stay_inside_the_gallery(people, tmp_path):
    trainer, root = people
    (tmp_path / "outside.jpg").write_bytes(b"keep")
    (root / "Alex").mkdir()
    (root / "Alex" / "01.jpg").write_bytes(jpeg())
    for bad in ("..", "../faces", "/etc"):
        with pytest.raises(ValueError):
            trainer.delete_person(bad)
    with pytest.raises(ValueError):
        trainer.delete_person_photo("Alex", "../../outside.jpg")
    assert (tmp_path / "outside.jpg").exists()
    trainer.delete_person_photo("Alex", "01.jpg")
    assert not list(root.iterdir())


def match(name, similarity, frame_ts=1000):
    found = FaceDetection((0.0, 0.0, 9.0, 9.0), 0.9, np.zeros((5, 2)), (9, 9), np.ones(512))
    return FaceMatch(name, similarity, 0.2, found, frame_ts=frame_ts)


async def test_recognized_people_are_shared_once_and_improve(people, config):
    trainer, root = people
    trainer.observe(None, "cam", "evt", [], matches=[match("Alex", 0.5), match("Alex", 0.6, 2000), match("Sam", 0.7)])
    trainer.observe("branch", "cam", "evt", [], matches=[match("Alex", 0.9)])
    await trainer.close()
    app = create_status_app(dict, list, config=config, trainer=trainer)
    async with TestClient(TestServer(app)) as client:
        async def after(last):
            response = await client.get(f"/api/training/matches?after={last}", headers=TOKEN)
            return (await response.json())["matches"]

        alex, sam = await after(0)
        assert (alex["name"], alex["similarity"], alex["frames"], alex["captured"]) == ("Alex", 0.6, 2, 2000)
        assert await after(sam["id"]) == []
        response = await client.get("/api/training/matches?after=99", headers=TOKEN)
        assert (await response.json())["latest"] >= sam["id"]
        # A worse look at the same event changes nothing. A better one is sent again.
        trainer.observe(None, "cam", "evt", [], matches=[match("Alex", 0.55)])
        await trainer.close()
        assert await after(sam["id"]) == []
        trainer.observe(None, "cam", "evt", [], matches=[match("Alex", 0.8)])
        await trainer.close()
        assert [m["similarity"] for m in await after(sam["id"])] == [0.8]

        # Later corrections apply to names not read yet.
        for name in ("Alex", "Sam"):
            (root / name).mkdir()
            (root / name / "01.jpg").write_bytes(jpeg())
        trainer.merge_people("Alex", "Alex Doe")
        trainer.delete_person("Sam")
        assert [m["name"] for m in await after(0)] == ["Alex Doe"]


# -- dashboard -----------------------------------------------------------------------


async def test_every_route_needs_the_token(trainer, config):
    app = create_status_app(dict, list, config=config, trainer=trainer)
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/training", headers=TOKEN)).status == 200
        for method, url in (("get", "/api/training"), ("get", "/api/training/photos"), ("get", "/api/training/matches"),
                            ("get", "/api/training/scene"),
                            ("post", "/api/training"), ("post", "/api/training/photos")):
            assert (await client.request(method, url)).status == 401
            # Repeated wrong tokens reach the shared lockout, which also refuses.
            assert (await client.request(method, url, headers={"x-token": "wrong"})).status in {401, 429}
            # Plain HTTP through a proxy would expose the token and the photos.
            forwarded = TOKEN | {"X-Forwarded-For": "192.0.2.9"}
            assert (await client.request(method, url, headers=forwarded)).status == 403


async def test_scene_lookup_uses_stored_camera_time_and_model_scope(trainer, config):
    config.sites["yard"] = SiteConfig(id="yard")
    local, _ = model(trainer)
    remote, _ = model(trainer, site="yard")
    _, sample = add(trainer, "truck", 2, site="yard")
    frame = jpeg(size=(640, 360))
    requests = []

    async def provide(site, camera, captured):
        requests.append((site, camera, captured))
        return frame

    app = create_status_app(dict, list, config=config, trainer=trainer, training_scene=provide)
    async with TestClient(TestServer(app)) as client:
        async def scene(key):
            response = await client.get("/api/training/scene", headers=TOKEN, params={
                "model": key, "id": sample, "camera": "unrelated", "site": "", "captured": "123",
            })
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            return (await response.json())["scene"]

        assert await scene(local) is None
        assert await scene("") is None
        assert await scene(remote) == "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")
        config.sites.clear()
        assert await scene(remote) is None
        assert requests == [("yard", "cam", 600_000)]


async def test_teaching_roundtrip(trainer, config):
    app = create_status_app(dict, list, config=config, trainer=trainer)
    async with TestClient(TestServer(app)) as client:
        async def change(status=200, **data):
            response = await client.post("/api/training", headers=TOKEN, json=data)
            assert response.status == status, await response.text()
            return await response.json()

        await change(400, action="create", name="T", kind="ghost", classes=["A"])
        await change(400, action="create", name="T", kind="vehicle", classes=["A", "a"])
        await change(400, action="create", name="T", kind="vehicle", classes=["A"], site="nowhere")
        await change(400, action="__class__")
        state = await change(action="create", name="Trucks", kind="vehicle", classes=["Pool truck"])
        key = state["result"]["id"]
        pool, other = (c["id"] for c in state["models"][0]["classes"])
        await change(400, action="mode", model=key, mode="live")
        await change(400, action="train", model=key)
        trucks, rest = add(trainer, "truck", 8), add(trainer, "street", 8)
        await change(action="label", model=key, ids=trucks, **{"class": pool})
        target, _ = model(trainer, ["Parcel"])
        updated = await change(action="addClass", model=target, name="USPS")
        destination = next(m for m in updated["models"] if m["id"] == target)
        mail = destination["classes"][1]["id"]
        await change(400, action="addClass", model=target, name="usps")
        link = {"action": "link", "source": key, "model": target, "class": mail, "ids": trucks}
        await change(**link)
        await change(**link)
        await change(400, **(link | {"ids": [rest[0], trucks[0]], "class": destination["classes"][0]["id"]}))
        assert len(trainer.store.candidates(target, mail)) == len(trucks)
        assert len(trainer.store.candidates(target, "new")) == len(rest)
        assert len(trainer.store.candidates(key, pool)) == len(trucks)
        for source in (target, None, trainer.store.create_model("Pets", "animal", ["Dog"], ""), model(trainer, site="elsewhere")[0]):
            await change(400, **(link | {"source": source, "ids": rest}))
            if source and source != target:
                trainer.store.delete_model(source)
        state = await change(action="autoTrain", model=target, enabled=False)
        assert not next(m for m in state["models"] if m["id"] == target)["autoTrain"]
        await change(action="delete", model=target, confirm=True)
        await change(action="label", model=key, ids=rest, **{"class": other})
        state = await change(action="train", model=key)
        found = state["models"][0]
        assert found["mode"] == "trial" and found["version"] == found["versions"][0]["id"]
        await change(action="mode", model=key, mode="live")
        await change(action="threshold", model=key, threshold=0.7)
        await change(400, action="threshold", model=key, threshold=2)
        first = found["version"]
        await change(action="train", model=key)
        state = await change(action="version", model=key, version=first)
        assert state["models"][0]["version"] == first and len(state["models"][0]["versions"]) == 2

        # What the test run got wrong is listed until its label changes.
        wrong = found["versions"][0]["report"]["mistakes"]
        page = await (await client.get(f"/api/training/photos?model={key}&view=mistakes", headers=TOKEN)).json()
        assert {p["id"] for p in page["photos"]} == {m["id"] for m in wrong}
        page = await (await client.get(f"/api/training/photos?model={key}&view={pool}", headers=TOKEN)).json()
        assert page["total"] == 8 and page["photos"][0]["photo"].startswith("data:image/jpeg;base64,")
        assert "vector" not in json.dumps(page)

        url = f"/api/training/photos?model={key}&class={pool}"
        assert (await client.post(url, headers=TOKEN, data=jpeg())).status == 200
        assert (await client.post(url, headers=TOKEN, data=b"not a photo")).status == 400
        state = await (await client.get("/api/training", headers=TOKEN)).json()
        assert state["models"][0]["classes"][0]["photos"] == 9
        await change(400, action="delete", model=key)
        assert (await change(action="delete", model=key, confirm=True))["models"] == []


def test_collects_nothing_without_a_token(tmp_path):
    cfg = Config(state_dir=tmp_path)
    assert not cfg.training_active
    cfg.web.admin_token = "set"
    assert cfg.training_active
    cfg.training.enabled = False
    assert not cfg.training_active


async def test_only_one_training_run_at_a_time(trainer):
    key, _ = await trained(trainer)
    trainer._train_lock.acquire()
    with pytest.raises(ValueError, match="Another model"):
        await asyncio.to_thread(trainer._train, key)
