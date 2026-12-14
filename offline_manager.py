import sqlite3
import json
import hashlib
import threading
from datetime import datetime
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_db_path(db_path):
    if db_path != ":memory:" and not os.path.isabs(db_path) and not os.path.dirname(db_path):
        return os.path.join(BASE_DIR, db_path)
    return db_path


class OfflineManager:
    """
    Manages local SQLite caching of passenger count logs
    when the remote API endpoint is unreachable.
    """
    MAX_CLIENT_ATTEMPTS = 3

    def __init__(self, db_path="offline_cache.db"):
        self.db_path = _resolve_db_path(db_path)
        self._db_lock = threading.Lock()
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path, timeout=10.0)

    @staticmethod
    def compute_batch_key(payload):
        """Returns a deterministic SHA-256 key for idempotent queueing and uploads."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _init_db(self):
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS pending_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        attempts INTEGER DEFAULT 0,
                        batch_key TEXT
                    )
                """)
                cols = [row[1] for row in conn.execute("PRAGMA table_info(pending_logs)").fetchall()]
                if "batch_key" not in cols:
                    conn.execute("ALTER TABLE pending_logs ADD COLUMN batch_key TEXT")
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_logs_batch_key ON pending_logs(batch_key)"
                )
                conn.commit()
            except Exception as e:
                print(f"Error initializing offline database: {e}")
            finally:
                if conn:
                    conn.close()

    def save_pending_payload(self, payload):
        """Saves a JSON payload array idempotently (Write-Ahead); returns (record_id, inserted)."""
        if not payload:
            return None, False
        batch_key = self.compute_batch_key(payload)
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                cur = conn.execute(
                    "INSERT OR IGNORE INTO pending_logs (payload, created_at, attempts, batch_key) VALUES (?, ?, 0, ?)",
                    (json.dumps(payload), datetime.now().isoformat(), batch_key)
                )
                conn.commit()
                if cur.rowcount > 0:
                    return cur.lastrowid, True
                row = conn.execute(
                    "SELECT id FROM pending_logs WHERE batch_key = ?",
                    (batch_key,)
                ).fetchone()
                return (row[0] if row else None), False
            except Exception as e:
                print(f"Error saving to offline database: {e}")
                return None, False
            finally:
                if conn:
                    conn.close()

    def get_pending_batches(self):
        """Retrieves all retryable pending batches as (id, payload, batch_key)."""
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, payload, batch_key FROM pending_logs WHERE attempts < ? ORDER BY id ASC",
                    (self.MAX_CLIENT_ATTEMPTS,)
                )
                rows = cursor.fetchall()
                results = []
                for row_id, payload_str, batch_key in rows:
                    payload = json.loads(payload_str)
                    results.append((row_id, payload, batch_key or self.compute_batch_key(payload)))
                return results
            except Exception as e:
                print(f"Error reading offline database: {e}")
                return []
            finally:
                if conn:
                    conn.close()

    def get_pending_payloads(self):
        """Retrieves all retryable pending payloads as (id, payload)."""
        return [(row_id, payload) for row_id, payload, _ in self.get_pending_batches()]

    def increment_attempts(self, record_id):
        """Increments permanent-error retry count for a queued payload."""
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                conn.execute(
                    "UPDATE pending_logs SET attempts = attempts + 1 WHERE id = ?",
                    (record_id,)
                )
                conn.commit()
            except Exception as e:
                print(f"Error updating attempts for record {record_id}: {e}")
            finally:
                if conn:
                    conn.close()

    def remove_payload(self, record_id):
        """Deletes a successfully sent payload from the queue."""
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                conn.execute("DELETE FROM pending_logs WHERE id = ?", (record_id,))
                conn.commit()
            except Exception as e:
                print(f"Error removing record {record_id} from offline database: {e}")
            finally:
                if conn:
                    conn.close()

    def get_pending_count(self):
        """Returns the number of retryable queued batches."""
        conn = None
        with self._db_lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT COUNT(*) FROM pending_logs WHERE attempts < ?",
                    (self.MAX_CLIENT_ATTEMPTS,)
                )
                count = cursor.fetchone()[0]
                return count
            except Exception:
                return 0
            finally:
                if conn:
                    conn.close()

    def export_to_csv(self, file_path):
        """Exports all cached records (including permanently failed rows) to a CSV file."""
        import csv
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT id, payload, created_at, attempts FROM pending_logs ORDER BY id ASC")
            rows = cursor.fetchall()

            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Queue_ID", "Batch_Created_At", "Created_At", "In", "Out", "In_Frame", "Attempts"])
                count = 0
                for row_id, payload_str, created_at, attempts in rows:
                    try:
                        items = json.loads(payload_str)
                        if isinstance(items, dict):
                            items = [items]
                        if isinstance(items, list):
                            for it in items:
                                if isinstance(it, dict):
                                    writer.writerow([
                                        row_id,
                                        created_at,
                                        it.get("createdAt", it.get("timestamp", "")),
                                        it.get("in", ""),
                                        it.get("out", ""),
                                        it.get("inFrame", it.get("in_frame", "")),
                                        attempts,
                                    ])
                                else:
                                    writer.writerow([row_id, created_at, str(it), "", "", "", attempts])
                                count += 1
                        else:
                            writer.writerow([row_id, created_at, str(items), "", "", "", attempts])
                            count += 1
                    except Exception:
                        writer.writerow([row_id, created_at, payload_str, "", "", "", attempts])
                        count += 1
            return True, count
        except Exception as e:
            return False, str(e)
        finally:
            if conn:
                conn.close()

    def clear_all(self):
        """Clears all queued offline logs."""
        conn = None
        try:
            conn = self._get_connection()
            conn.execute("DELETE FROM pending_logs")
            conn.commit()
            return True
        except Exception as e:
            print(f"Error clearing offline database: {e}")
            return False
        finally:
            if conn:
                conn.close()
