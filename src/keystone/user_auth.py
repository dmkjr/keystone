"""Local username/password accounts and HttpOnly session store for Keystone web UI."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SESSION_COOKIE = "keystone_session"
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 days
_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 256


class AlreadyInitializedError(ValueError):
    """Raised when initial admin bootstrap is attempted after a user already exists."""


@dataclass(frozen=True)
class AuthUser:
    id: int
    username: str
    role: str
    created_at: int


def validate_username(username: str) -> str:
    clean = str(username or "").strip()
    if not _USERNAME_RE.fullmatch(clean):
        raise ValueError(
            "Username must be 2-64 characters (letters, numbers, dot, underscore, or hyphen, starting with a letter or number)."
        )
    return clean


def validate_password(password: str) -> str:
    raw = str(password or "")
    if len(raw) < _MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters.")
    if len(raw) > _MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be at most {_MAX_PASSWORD_LEN} characters.")
    return raw


def hash_password(password: str) -> str:
    raw = validate_password(password)
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        raw.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = str(stored_hash or "").split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        actual = hashlib.scrypt(
            str(password or "").encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthStore:
    """SQLite-backed local users and sessions stored in <state_dir>/auth.sqlite3."""

    def __init__(self, state_dir: Path | str) -> None:
        self.path = Path(state_dir) / "auth.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'admin',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    last_seen_at INTEGER NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at)")


    def has_users(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
            return row is not None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, username, role, created_at, updated_at FROM users ORDER BY username_lower ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_initial_user(self, username: str, password: str, *, role: str = "admin") -> AuthUser:
        """Atomically create the first admin account inside a BEGIN IMMEDIATE transaction."""
        clean_user = validate_username(username)
        pw_hash = hash_password(password)
        now = int(time.time())
        if role != "admin":
            raise ValueError(f"Unsupported role {role!r}.")
        clean_role = role
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            if existing > 0:
                conn.execute("ROLLBACK")
                raise AlreadyInitializedError("An admin account already exists; sign in instead.")
            cur = conn.execute(
                "INSERT INTO users(username, username_lower, password_hash, role, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (clean_user, clean_user.lower(), pw_hash, clean_role, now, now),
            )
            uid = int(cur.lastrowid or 0)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return AuthUser(id=uid, username=clean_user, role=clean_role, created_at=now)

    def create_user(self, username: str, password: str, *, role: str = "admin") -> AuthUser:
        clean_user = validate_username(username)
        pw_hash = hash_password(password)
        now = int(time.time())
        if role != "admin":
            raise ValueError(f"Unsupported role {role!r}.")
        clean_role = role
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users(username, username_lower, password_hash, role, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (clean_user, clean_user.lower(), pw_hash, clean_role, now, now),
                )
                uid = int(cur.lastrowid or 0)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"User '{clean_user}' already exists.") from exc
        return AuthUser(id=uid, username=clean_user, role=clean_role, created_at=now)

    def set_password(self, username: str, password: str, *, keep_token_hash: str | None = None) -> None:
        clean_user = str(username or "").strip()
        pw_hash = hash_password(password)
        now = int(time.time())
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT id FROM users WHERE username_lower = ?",
                (clean_user.lower(),),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ValueError(f"User '{clean_user}' not found.")
            uid = int(row["id"])
            cur = conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (pw_hash, now, uid),
            )
            if cur.rowcount == 0:
                conn.execute("ROLLBACK")
                raise ValueError(f"User '{clean_user}' not found.")
            if keep_token_hash:
                conn.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (uid, keep_token_hash))
            else:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (uid,))
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def delete_user(self, username: str) -> None:
        clean_user = str(username or "").strip()
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("BEGIN IMMEDIATE")
            count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            row = conn.execute(
                "SELECT id FROM users WHERE username_lower = ?",
                (clean_user.lower(),),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise ValueError(f"User '{clean_user}' not found.")
            if count <= 1:
                conn.execute("ROLLBACK")
                raise ValueError("Cannot delete the last remaining admin user.")
            conn.execute("DELETE FROM users WHERE id = ?", (int(row["id"]),))
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def authenticate(self, username: str, password: str) -> AuthUser | None:
        clean_user = str(username or "").strip()
        if not clean_user or not password:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, role, created_at FROM users WHERE username_lower = ?",
                (clean_user.lower(),),
            ).fetchone()
        if row is None:
            # Constant-time dummy work to reduce user-enumeration timing signal.
            hashlib.scrypt(b"dummy", salt=b"0" * 16, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_DKLEN)
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        return AuthUser(
            id=int(row["id"]),
            username=str(row["username"]),
            role=str(row["role"]),
            created_at=int(row["created_at"]),
        )

    def authenticate_and_create_session(
        self, username: str, password: str, *, ttl_seconds: int = SESSION_TTL_SECONDS
    ) -> tuple[AuthUser, str] | None:
        """Verify password and atomically issue a session only if password_hash is still current."""
        clean_user = str(username or "").strip()
        if not clean_user or not password:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, role, created_at FROM users WHERE username_lower = ?",
                (clean_user.lower(),),
            ).fetchone()
        if row is None:
            hashlib.scrypt(b"dummy", salt=b"0" * 16, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_DKLEN)
            return None
        verified_hash = str(row["password_hash"])
        if not verify_password(password, verified_hash):
            return None
        uid = int(row["id"])
        token = secrets.token_urlsafe(32)
        thash = _hash_token(token)
        now = int(time.time())
        expires = now + max(60, int(ttl_seconds))
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute(
                "SELECT id, username, password_hash, role, created_at FROM users WHERE id = ?",
                (uid,),
            ).fetchone()
            if current is None or not hmac.compare_digest(str(current["password_hash"]), verified_hash):
                conn.execute("ROLLBACK")
                return None
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO sessions(token_hash, user_id, created_at, expires_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
                (thash, uid, now, expires, now),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        user = AuthUser(
            id=int(current["id"]),
            username=str(current["username"]),
            role=str(current["role"]),
            created_at=int(current["created_at"]),
        )
        return user, token

    def create_session(self, user_id: int, *, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
        token = secrets.token_urlsafe(32)
        thash = _hash_token(token)
        now = int(time.time())
        expires = now + max(60, int(ttl_seconds))
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO sessions(token_hash, user_id, created_at, expires_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
                (thash, int(user_id), now, expires, now),
            )
        return token

    def verify_session(self, token: str) -> AuthUser | None:
        raw = str(token or "").strip()
        if not raw or len(raw) < 20:
            return None
        thash = _hash_token(raw)
        now = int(time.time())
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.role, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (thash,),
            ).fetchone()
            if row is None:
                return None
            if int(row["expires_at"]) <= now:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (thash,))
                return None
            conn.execute("UPDATE sessions SET last_seen_at = ? WHERE token_hash = ?", (now, thash))
            return AuthUser(
                id=int(row["id"]),
                username=str(row["username"]),
                role=str(row["role"]),
                created_at=int(row["created_at"]),
            )

    def revoke_session(self, token: str) -> None:
        raw = str(token or "").strip()
        if not raw:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(raw),))
