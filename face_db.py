import os
import sqlite3
from typing import List, Optional, Dict

import numpy as np

DB_PATH = os.getenv("FACE_DB_PATH", "data/faces.db")


# =========================
# Connection
# =========================
def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# =========================
# Init DB
# =========================
def init_db() -> None:
    """
    Inisialisasi database SQLite (MULTI embedding per user).
    """
    schema_sql = """
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        image_path TEXT,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        face_id INTEGER NOT NULL,
        embedding BLOB NOT NULL,
        dim INTEGER NOT NULL,
        model TEXT DEFAULT 'facenet512',
        created_at TEXT DEFAULT (datetime('now')),
        FOREIGN KEY(face_id) REFERENCES faces(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_faces_name ON faces(name);
    CREATE INDEX IF NOT EXISTS idx_embeddings_face_id ON embeddings(face_id);
    """
    with _connect() as conn:
        conn.executescript(schema_sql)
        conn.commit()


# =========================
# Internal Helper
# =========================
def _ensure_face(
    conn: sqlite3.Connection,
    name: str,
    image_path: Optional[str] = None
) -> int:
    cur = conn.execute("SELECT id FROM faces WHERE name = ?", (name,))
    row = cur.fetchone()

    if row:
        if image_path:
            conn.execute(
                "UPDATE faces SET image_path = COALESCE(image_path, ?) WHERE id = ?",
                (image_path, row["id"]),
            )
        return int(row["id"])

    cur = conn.execute(
        "INSERT INTO faces(name, image_path) VALUES (?, ?)",
        (name, image_path),
    )
    return int(cur.lastrowid)


# =========================
# Public API (MULTI)
# =========================
def save_user_embedding(
    name: str,
    embedding: List[float],
    image_path: Optional[str] = None,
    model: str = "facenet512",
) -> None:
    """
    Simpan embedding user (APPEND).
    Satu user bisa punya banyak embedding.
    """
    emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
    blob = sqlite3.Binary(emb.tobytes())
    dim = emb.shape[0]

    with _connect() as conn:
        init_db()
        face_id = _ensure_face(conn, name, image_path)

        conn.execute(
            """
            INSERT INTO embeddings(face_id, embedding, dim, model)
            VALUES (?, ?, ?, ?)
            """,
            (face_id, blob, dim, model),
        )
        conn.commit()


def get_user_embeddings(name: str) -> List[List[float]]:
    """
    Ambil SEMUA embedding milik user.
    """
    with _connect() as conn:
        init_db()
        cur = conn.execute(
            """
            SELECT e.embedding, e.dim
            FROM faces f
            JOIN embeddings e ON e.face_id = f.id
            WHERE f.name = ?
            ORDER BY e.id ASC
            """,
            (name,),
        )
        rows = cur.fetchall()
        if not rows:
            return []

        embeddings: List[List[float]] = []
        for r in rows:
            vec = np.frombuffer(r["embedding"], dtype=np.float32)
            embeddings.append(vec[: r["dim"]].tolist())
        return embeddings


def get_all_users() -> List[str]:
    """
    Ambil semua user terdaftar.
    """
    with _connect() as conn:
        init_db()
        cur = conn.execute("SELECT name FROM faces ORDER BY name ASC")
        return [r["name"] for r in cur.fetchall()]


def get_all_embeddings() -> Dict[str, List[List[float]]]:
    """
    Ambil SEMUA embedding untuk SEMUA user.
    Return:
        {
            "daniel": [emb1, emb2, emb3, ...],
            "nabil":  [emb1, emb2, ...]
        }
    """
    with _connect() as conn:
        init_db()
        cur = conn.execute(
            """
            SELECT f.name, e.embedding, e.dim
            FROM faces f
            JOIN embeddings e ON e.face_id = f.id
            ORDER BY f.name, e.id
            """
        )

        result: Dict[str, List[List[float]]] = {}
        for r in cur.fetchall():
            name = r["name"]
            vec = np.frombuffer(r["embedding"], dtype=np.float32)
            emb = vec[: r["dim"]].tolist()

            if name not in result:
                result[name] = []
            result[name].append(emb)

        return result


def delete_user(name: str) -> bool:
    """
    Hapus user & semua embedding-nya.
    """
    with _connect() as conn:
        init_db()
        cur = conn.execute("SELECT id FROM faces WHERE name = ?", (name,))
        row = cur.fetchone()
        if not row:
            return False

        conn.execute("DELETE FROM faces WHERE id = ?", (row["id"],))
        conn.commit()
        return True
