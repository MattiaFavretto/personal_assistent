"""Ordered SQLite migrations, applied via PRAGMA user_version."""
from __future__ import annotations

import sqlite3

KINDS = "'note','pdf_text','pdf_handwritten','code','doc','other','transcript','summary'"
STATUSES = "'new','changed','ok','deleted','skipped'"

MIGRATIONS: list[str] = [
    # ---- v1 ---------------------------------------------------------------
    f"""
    CREATE TABLE folders (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,
        rel_path TEXT NOT NULL,          -- relative to the source root
        topic TEXT NOT NULL,
        index_md_path TEXT,
        summary TEXT,
        content_hash TEXT,
        detail_level TEXT,
        updated_at TEXT,
        UNIQUE (source, rel_path)
    );
    CREATE INDEX idx_folders_topic ON folders(topic);

    CREATE TABLE files (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,
        rel_path TEXT NOT NULL,          -- relative to the source root
        topic TEXT NOT NULL,             -- topic of the containing folder
        kind TEXT NOT NULL CHECK (kind IN ({KINDS})),
        ext TEXT,
        size INTEGER,
        mtime INTEGER,                   -- st_mtime_ns
        sha256 TEXT,
        status TEXT NOT NULL CHECK (status IN ({STATUSES})),
        short_description TEXT,
        indexed_at TEXT,                 -- NULL until downstream processing ran
        UNIQUE (source, rel_path)
    );
    CREATE INDEX idx_files_topic ON files(topic);
    CREATE INDEX idx_files_status ON files(status);

    -- rowid == files.id
    CREATE VIRTUAL TABLE files_fts USING fts5(
        path, short_description, text,
        tokenize = 'unicode61 remove_diacritics 2'
    );

    CREATE TABLE repos (
        id INTEGER PRIMARY KEY,
        topic TEXT NOT NULL,
        name TEXT NOT NULL,
        local_path TEXT,
        remote TEXT,
        mode TEXT,
        summary TEXT,
        last_commit TEXT,
        updated_at TEXT,
        UNIQUE (topic, name)
    );

    CREATE TABLE summaries (
        id INTEGER PRIMARY KEY,
        topic TEXT NOT NULL,
        path TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        stats_json TEXT
    );

    CREATE TABLE sessions (
        id INTEGER PRIMARY KEY,
        title TEXT,
        topic TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE created_files (
        id INTEGER PRIMARY KEY,
        session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
        path TEXT NOT NULL,
        sha256 TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE approvals (
        id INTEGER PRIMARY KEY,
        session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
        action TEXT NOT NULL,
        payload_json TEXT,
        status TEXT NOT NULL DEFAULT 'pending',
        created_at TEXT NOT NULL,
        decided_at TEXT
    );
    """,
    # ---- v2: model call log -------------------------------------------------
    """
    CREATE TABLE model_calls (
        id INTEGER PRIMARY KEY,
        ts TEXT NOT NULL,
        role TEXT NOT NULL,
        profile TEXT NOT NULL,
        adapter TEXT NOT NULL,
        model TEXT NOT NULL,
        input_tokens INTEGER,
        output_tokens INTEGER,
        cached_tokens INTEGER,
        context_tokens_est INTEGER,   -- our own estimate of the prompt size
        cost_usd REAL,                -- NULL when the profile has no price
        duration_ms INTEGER,
        ok INTEGER NOT NULL,
        error TEXT,
        session_id INTEGER
    );
    CREATE INDEX idx_model_calls_ts ON model_calls(ts);
    """,
    # ---- v3: store chosen action on sessions --------------------------------
    """
    ALTER TABLE sessions ADD COLUMN action TEXT NOT NULL DEFAULT 'ask';
    """,
    # ---- v4: purpose on created_files ---------------------------------------
    """
    ALTER TABLE created_files ADD COLUMN purpose TEXT NOT NULL DEFAULT '';
    """,
    # ---- v5: session lifecycle, overrides, executed code, summary metadata ---
    """
    ALTER TABLE sessions ADD COLUMN model_overrides_json TEXT;
    ALTER TABLE sessions ADD COLUMN ended_at TEXT;
    ALTER TABLE sessions ADD COLUMN end_reason TEXT;
    ALTER TABLE sessions ADD COLUMN summary_status TEXT NOT NULL DEFAULT 'pending';
    ALTER TABLE sessions ADD COLUMN summary_path TEXT;

    ALTER TABLE summaries ADD COLUMN session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL;
    ALTER TABLE summaries ADD COLUMN action TEXT;
    ALTER TABLE summaries ADD COLUMN title TEXT;

    CREATE TABLE session_code (
        id INTEGER PRIMARY KEY,
        session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        iteration INTEGER NOT NULL,
        role TEXT NOT NULL,
        code TEXT NOT NULL,
        ok INTEGER NOT NULL,
        stdout TEXT,
        stderr TEXT,
        error TEXT,
        duration_ms INTEGER,
        created_at TEXT NOT NULL
    );
    CREATE INDEX idx_session_code_session ON session_code(session_id);
    """,
]


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def migrate(conn: sqlite3.Connection) -> int:
    current = schema_version(conn)
    for version, sql in enumerate(MIGRATIONS, start=1):
        if version <= current:
            continue
        conn.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;")
    return schema_version(conn)
