"""Tests for Keystone local username/password authentication and session cookies."""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer

from keystone.config import Config
from keystone.user_auth import SESSION_COOKIE, AuthStore, hash_password, verify_password
from keystone.web_ui import create_status_app


def test_password_hashing_and_store_lifecycle(tmp_path):
    store = AuthStore(tmp_path)
    assert not store.has_users()
    assert store.list_users() == []

    h = hash_password("correct-horse-battery")
    assert h.startswith("scrypt$")
    assert verify_password("correct-horse-battery", h)
    assert not verify_password("wrong-password", h)

    alice = store.create_user("Alice", "password-one")
    assert store.has_users()
    assert store.authenticate("alice", "password-one") == alice
    assert store.authenticate("alice", "wrong-pass") is None
    assert store.authenticate("nobody", "password-one") is None

    with pytest.raises(ValueError):
        store.create_user("ALICE", "another-pass")
    with pytest.raises(ValueError):
        store.delete_user("alice")

    tok = store.create_session(alice.id)
    assert store.verify_session(tok) == alice
    store.set_password("alice", "password-two")
    assert store.verify_session(tok) is None
    assert store.authenticate("alice", "password-two") is not None

    bob = store.create_user("bob", "password-bob")
    assert len(store.list_users()) == 2
    store.delete_user(bob.username)
    assert [u["username"] for u in store.list_users()] == ["Alice"]


@pytest.mark.asyncio
async def test_auth_http_setup_login_logout_and_token_compat(tmp_path):
    cfg = Config()
    cfg.state_dir = tmp_path
    cfg.web.admin_token = "server-secret-token"
    app = create_status_app(
        status_provider=lambda: {"version": "0.1.27"},
        events_provider=lambda: [],
        config=cfg,
    )

    async with TestClient(TestServer(app)) as client:
        me = await client.get("/api/auth/me")
        assert me.status == 200
        body = await me.json()
        assert body["hasUsers"] is False
        assert body["authenticated"] is False
        assert body["tokenConfigured"] is True

        bad_setup = await client.post(
            "/api/auth/setup",
            json={"username": "david", "password": "strong-password", "admin_token": "wrong"},
        )
        assert bad_setup.status == 401

        ok_setup = await client.post(
            "/api/auth/setup",
            json={"username": "david", "password": "strong-password", "admin_token": "server-secret-token"},
        )
        assert ok_setup.status == 200
        assert SESSION_COOKIE in ok_setup.cookies
        assert ok_setup.cookies[SESSION_COOKIE]["httponly"] is True
        assert ok_setup.cookies[SESSION_COOKIE]["samesite"] == "Strict"

        users_resp = await client.get("/api/auth/users")
        assert users_resp.status == 200
        assert [u["username"] for u in (await users_resp.json())["users"]] == ["david"]

        dup_setup = await client.post(
            "/api/auth/setup",
            json={"username": "other", "password": "strong-password", "admin_token": "server-secret-token"},
        )
        assert dup_setup.status == 409

        created = await client.post(
            "/api/auth/users",
            json={"action": "create", "username": "tech", "password": "tech-password"},
        )
        assert created.status == 200
        assert len((await created.json())["users"]) == 2
        deleted = await client.delete("/api/auth/users/tech")
        assert deleted.status == 200
        assert len((await deleted.json())["users"]) == 1

        out = await client.post("/api/auth/logout")
        assert out.status == 200
        denied = await client.get("/api/auth/users")
        assert denied.status == 401

        via_token = await client.get("/api/auth/users", headers={"x-token": "server-secret-token"})
        assert via_token.status == 200

        bad_login = await client.post("/api/auth/login", json={"username": "david", "password": "wrong"})
        assert bad_login.status == 401
        good_login = await client.post("/api/auth/login", json={"username": "david", "password": "strong-password"})
        assert good_login.status == 200
        me2 = await client.get("/api/auth/me")
        assert (await me2.json())["user"]["username"] == "david"
