"""Local credential authentication for the paper-trading terminal.
Passwords are never stored in plaintext; PBKDF2-HMAC-SHA256 with a unique salt is used.
"""
from __future__ import annotations
import hashlib, hmac, os, re, sqlite3
from pathlib import Path
from datetime import datetime
from config import SETTINGS

DB_PATH = str(Path(os.getenv("PAPER_TRADING_DB_PATH", SETTINGS.PAPER_TRADING_DB_PATH)).expanduser().resolve())
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
ITERATIONS = 310_000
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")


def _conn():
    c = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA busy_timeout=30000")
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_login TEXT,
            is_active INTEGER NOT NULL DEFAULT 1
        )""")


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def create_user(username: str, password: str) -> tuple[bool, str]:
    init_db()
    username = username.strip().lower()
    if not USERNAME_RE.fullmatch(username):
        return False, "Username must be 3–32 characters: letters, numbers, dot, dash or underscore."
    if len(password) < 10:
        return False, "Password must contain at least 10 characters."
    salt = os.urandom(16)
    with _conn() as c:
        try:
            c.execute("INSERT INTO users(username,password_hash,salt,created_at) VALUES(?,?,?,?)", (username, _hash(password, salt), salt.hex(), datetime.now().isoformat()))
        except sqlite3.IntegrityError:
            return False, "That username already exists."
    return True, "Account created. You can now sign in."


def verify_user(username: str, password: str) -> bool:
    init_db()
    username = username.strip().lower()
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE username=? AND is_active=1", (username,)).fetchone()
        if not row:
            return False
        ok = hmac.compare_digest(_hash(password, bytes.fromhex(row["salt"])), row["password_hash"])
        if ok:
            c.execute("UPDATE users SET last_login=? WHERE username=?", (datetime.now().isoformat(), username))
        return ok
