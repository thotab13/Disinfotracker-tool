"""SQLite cache and saved traces."""
import json, sqlite3, time

from .config import DATA_DIR, DB_PATH

def get_db():
    DATA_DIR.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("""CREATE TABLE IF NOT EXISTS cache (
        key TEXT PRIMARY KEY, value TEXT, created_at REAL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS traces (
        id TEXT PRIMARY KEY, claim TEXT, result TEXT, created_at REAL)""")
    db.commit()
    return db

def cache_get(key: str, ttl=3600):
    db = get_db()
    row = db.execute("SELECT value FROM cache WHERE key=? AND created_at > ?",
                     (key, time.time() - ttl)).fetchone()
    return json.loads(row[0]) if row else None

def cache_set(key: str, value):
    db = get_db()
    db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)",
               (key, json.dumps(value), time.time()))
    db.commit()
