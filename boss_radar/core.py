from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
FACE_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
MATCH_MODEL = MODELS / "face_recognition_sface_2021dec.onnx"
HEAD_MODEL = MODELS / "head_detector_small_quantized.onnx"
DEFAULT_SETTINGS = {
    "camera_index": 0,
    "camera_id": "",
    "mirror": True,
    "mute_zones": [],
    "audio_mode": "off",  # off, headphones, speaker
    "audio_device": "",
    "audio_device_name": "",
    "audio_soft_file": "soft.wav",
    "audio_urgent_file": "urgent.wav",
    "volume": 0.5,
    "far_boundary": 0.48,
    "near_boundary": 0.78,
    "seat_scale": 0.62,
    "distance_version": 2,
    "audio_soft_label": "",
    "audio_urgent_label": "",
    "left_boundary": 0.36,
    "right_boundary": 0.64,
    "match_threshold": 0.48,
    "unknown_alert": "visual",
    "colleague_alert": "visual",
    "leader_alert": "sound",
    "other_alert": "visual",
    "self_alert": "off",
}


def distance_score(size, seat_scale):
    # Apparent size is approximately inverse to distance. Spread out the
    # far range and reserve the last ten points for movement past the seat.
    ratio = size / seat_scale
    return float(np.interp(ratio, [0, 0.13, 0.32, 1, 1.6], [0, 0.1, 0.48, 0.9, 1]))


class Store:
    def __init__(self, root: Path = DATA):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "faces").mkdir(exist_ok=True)
        (self.root / "pending").mkdir(exist_ok=True)
        (self.root / "bodies").mkdir(exist_ok=True)
        self.db = self.root / "radar.sqlite3"
        self.lock = threading.RLock()
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS people (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 1, enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS faces (
                    id TEXT PRIMARY KEY, person_id TEXT NOT NULL, file TEXT NOT NULL,
                    embedding TEXT NOT NULL, created_at REAL NOT NULL,
                    FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS bodies (
                    id TEXT PRIMARY KEY, person_id TEXT NOT NULL, file TEXT NOT NULL,
                    embedding TEXT NOT NULL, created_at REAL NOT NULL,
                    FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS pending (
                    id TEXT PRIMARY KEY, file TEXT, embedding TEXT,
                    first_seen REAL NOT NULL, last_seen REAL NOT NULL, seen_count INTEGER NOT NULL DEFAULT 1,
                    body_file TEXT, body_embedding TEXT);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS camera_masks (camera TEXT PRIMARY KEY, zones TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS approaches (
                    id INTEGER PRIMARY KEY, time REAL NOT NULL, name TEXT NOT NULL,
                    category TEXT NOT NULL, direction TEXT NOT NULL, proximity INTEGER NOT NULL,
                    zone TEXT NOT NULL, level TEXT NOT NULL, motion TEXT, offset_pct REAL, event TEXT);
                CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, category TEXT NOT NULL,
                    started REAL, ended REAL, entry_direction TEXT, exit_direction TEXT,
                    entry_offset REAL, exit_offset REAL, source TEXT, legacy INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS recognitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, time REAL NOT NULL, name TEXT NOT NULL, category TEXT NOT NULL,
                    method TEXT NOT NULL, score REAL NOT NULL, image BLOB NOT NULL,
                    review TEXT NOT NULL DEFAULT 'unreviewed');
                CREATE INDEX IF NOT EXISTS approaches_time ON approaches(time DESC, id DESC);
            """)

            if "body_file" not in {row["name"] for row in db.execute("PRAGMA table_info(pending)")}:
                db.execute("BEGIN IMMEDIATE")
                db.execute("ALTER TABLE pending RENAME TO pending_faces")
                db.execute("""CREATE TABLE pending (
                    id TEXT PRIMARY KEY, file TEXT, embedding TEXT,
                    first_seen REAL NOT NULL, last_seen REAL NOT NULL, seen_count INTEGER NOT NULL DEFAULT 1,
                    body_file TEXT, body_embedding TEXT)""")
                db.execute("INSERT INTO pending SELECT *, NULL, NULL FROM pending_faces")
                db.execute("DROP TABLE pending_faces")

            columns = {row["name"] for row in db.execute("PRAGMA table_info(approaches)")}
            if "motion" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN motion TEXT")
            if "offset_pct" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN offset_pct REAL")
            if "event" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN event TEXT")

            if "visit_id" not in columns:
                db.execute("BEGIN IMMEDIATE")
                db.execute("ALTER TABLE approaches ADD COLUMN visit_id INTEGER REFERENCES visits(id) ON DELETE CASCADE")
                # Older records have no track identifier. Preserve each endpoint independently.
                db.execute("""INSERT INTO visits(id,name,category,started,ended,entry_direction,exit_direction,
                              entry_offset,exit_offset,legacy)
                    SELECT id,name,category,
                        CASE WHEN event IS NOT 'disappeared' THEN time END,
                        CASE WHEN event='disappeared' THEN time END,
                        CASE WHEN event IS NOT 'disappeared' THEN direction END,
                        CASE WHEN event='disappeared' THEN direction END,
                        CASE WHEN event IS NOT 'disappeared' THEN offset_pct END,
                        CASE WHEN event='disappeared' THEN offset_pct END,1 FROM approaches""")
                db.execute("UPDATE approaches SET visit_id=id")
            if "source" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN source TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS approach_details ON approaches(visit_id,time,id)")
            if "pending_id" not in {r["name"] for r in db.execute("PRAGMA table_info(visits)")}:
                db.execute("ALTER TABLE visits ADD COLUMN pending_id TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS visit_pending ON visits(pending_id)")
            db.execute("""CREATE TABLE IF NOT EXISTS visit_images (
                visit_id INTEGER PRIMARY KEY REFERENCES visits(id) ON DELETE CASCADE, image BLOB NOT NULL)""")
            for table in ("faces", "bodies"):
                if "group_id" not in {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN group_id TEXT")
                    # Assigned crops retain their original pending UUID in the filename.
                    db.execute(f"""UPDATE {table} SET group_id=CASE
                        WHEN file GLOB 'pending/*_sample.jpg' THEN substr(file,9,32) ELSE id END""")
            saved = dict(db.execute("SELECT key, value FROM settings"))
            if "distance_version" not in saved:
                boundaries = {"distance_version": 2}
                for key in ("far_boundary", "near_boundary"):
                    if key in saved:
                        boundaries[key] = round(distance_score(json.loads(saved[key]), 0.62), 2)
                if boundaries.get("far_boundary", 0.48) >= boundaries.get("near_boundary", 0.78):
                    boundaries = {"distance_version": 2, "far_boundary": 0.48, "near_boundary": 0.78}
                db.executemany("INSERT OR REPLACE INTO settings VALUES (?,?)",
                               [(k, json.dumps(v)) for k, v in boundaries.items()])

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.db, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def settings(self):
        with self.lock, self._connect() as db:
            result = dict(DEFAULT_SETTINGS)
            result.update({r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM settings")})
            camera = result["camera_id"] or f"index:{result['camera_index']}"
            row = db.execute("SELECT zones FROM camera_masks WHERE camera=?", (camera,)).fetchone()
            if row:
                result["mute_zones"] = json.loads(row[0])
                if result["mirror"]:
                    result["mute_zones"] = [[1-x2, y1, 1-x1, y2] for x1,y1,x2,y2 in result["mute_zones"]]
            return result

    def set_mute_zones(self, zones):
        with self.lock:
            settings = self.settings()
            camera = settings["camera_id"] or f"index:{settings['camera_index']}"
            if settings["mirror"]:
                zones = [[1-x2, y1, 1-x1, y2] for x1,y1,x2,y2 in zones]
            with self._connect() as db:
                db.execute("INSERT OR REPLACE INTO camera_masks VALUES (?,?)", (camera, json.dumps(zones)))

    def set_settings(self, values):
        allowed = set(DEFAULT_SETTINGS) - {"mute_zones"}
        with self.lock, self._connect() as db:
            for key, value in values.items():
                if key not in allowed:
                    raise ValueError(f"Unknown setting: {key}")
                db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value)))

    def record_approach(self, record, visit_id=None, pending_id=None, image=None):
        with self.lock, self._connect() as db:
            if visit_id is None:
                if pending_id:
                    # An assignment can finish between saving a sample and opening its visit.
                    owner = db.execute("""SELECT p.name,p.category FROM people p JOIN
                        (SELECT person_id FROM faces WHERE group_id=? UNION SELECT person_id FROM bodies WHERE group_id=?) s
                        ON s.person_id=p.id""", (pending_id, pending_id)).fetchone()
                    if owner:
                        record = dict(record, **dict(owner), source="manual")
                visit_id = db.execute("""INSERT INTO visits(name,category,started,entry_direction,entry_offset,source,pending_id)
                    VALUES (:name,:category,:time,:direction,:offset_pct,:source,:pending_id)""",
                    dict(record, pending_id=pending_id)).lastrowid
                if image is not None and image.size:
                    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        db.execute("INSERT INTO visit_images VALUES (?,?)", (visit_id, jpg.tobytes()))
            else:
                stored = db.execute("SELECT name,category,source FROM visits WHERE id=?", (visit_id,)).fetchone()
                if stored and stored["source"] == "manual":
                    record = dict(record, **dict(stored))
            if record["event"] == "disappeared":
                db.execute("""UPDATE visits SET ended=:time,exit_direction=:direction,exit_offset=:offset_pct
                    WHERE id=:visit_id""", dict(record, visit_id=visit_id))
            if record["event"] != "appeared":
                db.execute("""UPDATE visits SET name=:name,category=:category,source=:source
                    WHERE id=:visit_id""", dict(record, visit_id=visit_id))
            db.execute("""
                INSERT INTO approaches(time,name,category,direction,proximity,zone,level,motion,offset_pct,event,visit_id,source)
                VALUES (:time,:name,:category,:direction,:proximity,:zone,:level,:motion,:offset_pct,:event,:visit_id,:source)
            """, dict(record, visit_id=visit_id))
            return visit_id

    def clear_approaches(self):
        with self.lock, self._connect() as db:
            return db.execute("DELETE FROM visits").rowcount

    def visits(self, filters, page, size):
        conditions, params = [], []
        if filters.get("name"):
            conditions.append("instr(lower(v.name),lower(?))>0")
            params.append(filters["name"])
        if filters.get("category"):
            conditions.append("v.category=?")
            params.append(filters["category"])
        details = []
        for key, clause in (("start", "time>=?"), ("end", "time<?"), ("min", "proximity>=?"),
                            ("max", "proximity<=?"), ("level", "level=?"), ("motion", "motion=?"),
                            ("direction", "direction=?"), ("event", "event=?")):
            if key in filters and filters[key] != "":
                details.append(clause)
                params.append(filters[key])
        if details:
            conditions.append("EXISTS (SELECT 1 FROM approaches WHERE visit_id=v.id AND " +
                              " AND ".join(details) + ")")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.lock, self._connect() as db:
            total = db.execute("SELECT count(*) FROM visits v" + where, params).fetchone()[0]
            rows = db.execute("""SELECT v.*, ended-started AS duration, EXISTS(SELECT 1 FROM visit_images WHERE visit_id=v.id) AS has_image,
                (SELECT count(*) FROM approaches WHERE visit_id=v.id) AS detail_count
                FROM visits v""" + where + " ORDER BY coalesce(started,ended) DESC,v.id DESC LIMIT ? OFFSET ?",
                [*params, size, (page - 1)*size])
            return {"total": total, "items": [dict(r) for r in rows], "size": size, "page": page}

    def visit_details(self, visit_id):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM approaches WHERE visit_id=? ORDER BY time,id", (visit_id,))]

    def record_recognition(self, person_id, method, score, image):
        ok, jpg = cv2.imencode(".jpg", image)
        if not ok:
            return
        with self.lock, self._connect() as db:
            db.execute("""INSERT INTO recognitions(time,name,category,method,score,image)
                SELECT ?,name,category,?,?,? FROM people WHERE id=?""",
                (time.time(), method, score, jpg.tobytes(), person_id))

    def recognitions(self, filters, page, size):
        conditions, params = [], []
        for key, clause in (("name", "instr(lower(name),lower(?))>0"), ("method", "method=?"),
                            ("review", "review=?"), ("start", "time>=?"), ("end", "time<?")):
            if filters.get(key):
                conditions.append(clause)
                params.append(filters[key])
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.lock, self._connect() as db:
            total = db.execute("SELECT count(*) FROM recognitions" + where, params).fetchone()[0]
            rows = db.execute("SELECT id,time,name,category,method,score,review FROM recognitions" +
                              where + " ORDER BY time DESC,id DESC LIMIT ? OFFSET ?", [*params,size,(page-1)*size])
            return {"total":total, "items":[dict(r) for r in rows], "size":size, "page":page}

    def recognition_image(self, key):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT image FROM recognitions WHERE id=?", (key,)).fetchone()
            return row[0] if row else None

    def review_recognition(self, key, status):
        with self.lock, self._connect() as db:
            return db.execute("UPDATE recognitions SET review=? WHERE id=?", (status, key)).rowcount

    def delete_recognition(self, key):
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM recognitions WHERE id=?", (key,))

    def approaches(self, filters, page, size):
        conditions, params = [], []
        for key in ("category", "direction", "level", "motion", "event"):
            if filters.get(key):
                conditions.append(f"{key} = ?")
                params.append(filters[key])
        if filters.get("name"):
            conditions.append("instr(lower(name), lower(?)) > 0")
            params.append(filters["name"])
        for key, clause in (("start", "time >= ?"), ("end", "time < ?"),
                            ("min", "proximity >= ?"), ("max", "proximity <= ?")):
            if key in filters:
                conditions.append(clause)
                params.append(filters[key])
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.lock, self._connect() as db:
            total = db.execute("SELECT count(*) FROM approaches" + where, params).fetchone()[0]
            rows = db.execute("SELECT * FROM approaches" + where +
                              " ORDER BY time DESC, id DESC LIMIT ? OFFSET ?",
                              [*params, size, (page - 1) * size])
            return {"total": total, "items": [dict(row) for row in rows], "page": page, "size": size}

    def dashboard_summary(self):
        with self.lock, self._connect() as db:
            return dict(db.execute("""
                SELECT (SELECT count(*) FROM people) AS people,
                       count(file) AS faces, count(*) - count(file) AS body_only,
                       (SELECT count(*) FROM recognitions) AS recognitions,
                       (SELECT count(*) FROM recognitions WHERE review='unreviewed') AS unreviewed,
                       (SELECT count(*) FROM visits) AS visits,
                       (SELECT count(*) FROM visits WHERE ended IS NULL AND legacy=0) AS active_visits
                FROM pending
            """).fetchone())

    def people_summary(self):
        counts = self.dashboard_summary()
        return {key: counts[key] for key in ("people", "faces", "body_only")}

    def people(self):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute("""
                SELECT p.*, (SELECT count(*) FROM faces WHERE person_id=p.id) AS face_count,
                    (SELECT count(*) FROM bodies WHERE person_id=p.id) AS body_count
                FROM people p ORDER BY p.priority DESC,p.name
            """)]

    def person(self, person_id):
        with self.lock, self._connect() as db:
            row = db.execute("""SELECT p.*, (SELECT count(*) FROM faces WHERE person_id=p.id) AS face_count,
                (SELECT count(*) FROM bodies WHERE person_id=p.id) AS body_count
                FROM people p WHERE p.id=?""", (person_id,)).fetchone()
            return dict(row) if row else None

    def add_person(self, name, category, priority=1):
        name = name.strip()[:80]
        if not name or category not in {"leader", "colleague", "other", "self"}:
            raise ValueError("Name and category are required")
        person_id = uuid.uuid4().hex
        with self.lock, self._connect() as db:
            db.execute("INSERT INTO people VALUES (?,?,?,?,?,?)", (person_id, name, category, int(priority), 1, time.time()))
        return person_id

    def update_person(self, person_id, values):
        if not self.person(person_id):
            raise KeyError(person_id)
        allowed = {"name", "category", "priority", "enabled"}
        if not set(values) <= allowed:
            raise ValueError("Invalid person field")
        if "category" in values and values["category"] not in {"leader", "colleague", "other", "self"}:
            raise ValueError("Invalid category")
        if "name" in values and not str(values["name"]).strip():
            raise ValueError("Name is required")
        with self.lock, self._connect() as db:
            for key, value in values.items():
                db.execute(f"UPDATE people SET {key}=? WHERE id=?", (value, person_id))

    def delete_person(self, person_id):
        with self.lock, self._connect() as db:
            paths = [r[0] for r in db.execute(
                "SELECT file FROM faces WHERE person_id=? UNION ALL SELECT file FROM bodies WHERE person_id=?",
                (person_id, person_id))]
            db.execute("DELETE FROM people WHERE id=?", (person_id,))
        for path in paths:
            (self.root / path).unlink(missing_ok=True)

    def add_face(self, person_id, image, embedding):
        return self._add_sample("faces", person_id, image, embedding)

    def add_body(self, person_id, image, embedding):
        return self._add_sample("bodies", person_id, image, embedding)

    def _add_sample(self, table, person_id, image, embedding):
        if not self.person(person_id):
            raise KeyError(person_id)
        sample_id = uuid.uuid4().hex
        rel = f"{table}/{sample_id}.jpg"
        with self.lock, self._connect() as db:
            if not cv2.imwrite(str(self.root / rel), image):
                raise OSError("Could not save sample")
            db.execute(f"INSERT INTO {table}(id,person_id,file,embedding,created_at,group_id) VALUES (?,?,?,?,?,?)",
                       (sample_id, person_id, rel, json.dumps(embedding.tolist()), time.time(), sample_id))
        return sample_id

    def face_samples(self):
        return self._samples("faces")

    def body_samples(self):
        return self._samples("bodies")

    def _samples(self, table):
        with self.lock, self._connect() as db:
            rows = db.execute(f"""SELECT f.embedding,p.id,p.name,p.category,p.priority
                FROM {table} f JOIN people p ON f.person_id=p.id WHERE p.enabled=1""").fetchall()
            return [(np.asarray(json.loads(r["embedding"]), dtype=np.float32), dict(r)) for r in rows]

    def pending(self):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute("""
                SELECT id,first_seen,last_seen,seen_count,file IS NOT NULL AS has_face,
                       body_file IS NOT NULL AS has_body
                FROM pending ORDER BY last_seen DESC
            """)]

    def add_pending(self, image, embedding):
        return self.save_visit(face=(image, embedding))

    def save_visit(self, item_id=None, *, face=None, body=None, visit_id=None):
        """Update just this track's best samples. A deleted visit stays deleted."""
        now = time.time()
        with self.lock, self._connect() as db:
            if item_id is None:
                item_id = uuid.uuid4().hex
                db.execute("INSERT INTO pending(id,first_seen,last_seen) VALUES (?,?,?)", (item_id, now, now))
            elif not db.execute("SELECT 1 FROM pending WHERE id=?", (item_id,)).fetchone():
                return item_id
            if visit_id is not None:
                db.execute("UPDATE visits SET pending_id=? WHERE id=? AND source IS NOT 'manual'", (item_id, visit_id))
            for prefix, sample in (("", face), ("body_", body)):
                if sample is None:
                    continue
                image, vector = sample
                rel = f"pending/{item_id}_{prefix}sample.jpg"
                if not cv2.imwrite(str(self.root / rel), image):
                    raise OSError("Could not save pending sample")
                db.execute(f"UPDATE pending SET {prefix}file=?, {prefix}embedding=?, last_seen=? WHERE id=?",
                           (rel, json.dumps(vector.tolist()), now, item_id))
            return item_id

    def pending_image(self, item_id, kind="face"):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT file,body_file FROM pending WHERE id=?", (item_id,)).fetchone()
            if not row:
                return None
            rel = row["body_file"] if kind == "body" else row["file"]
            return self.root / rel if rel else None

    def assign_pending(self, item_id, person_id):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT * FROM pending WHERE id=?", (item_id,)).fetchone()
            if not row or not db.execute("SELECT 1 FROM people WHERE id=?", (person_id,)).fetchone():
                raise KeyError(item_id)
            for table, prefix in (("faces", ""), ("bodies", "body_")):
                if row[prefix+"file"]:
                    db.execute(f"INSERT INTO {table}(id,person_id,file,embedding,created_at,group_id) VALUES (?,?,?,?,?,?)",
                               (uuid.uuid4().hex, person_id, row[prefix+"file"], row[prefix+"embedding"], time.time(), item_id))
            self._label_group_visits(db, item_id, person_id)
            db.execute("DELETE FROM pending WHERE id=?", (item_id,))

    def _label_group_visits(self, db, group_id, person_id):
        person = db.execute("SELECT name,category FROM people WHERE id=?", (person_id,)).fetchone()
        for visit in db.execute("SELECT id FROM visits WHERE pending_id=?", (group_id,)):
            self._label_visit(db, visit["id"], person)

    @staticmethod
    def _label_visit(db, visit_id, person):
        values = (person["name"], person["category"], visit_id) if person else ("未知", "unknown", visit_id)
        db.execute("UPDATE visits SET name=?,category=?,source='manual' WHERE id=?", values)
        db.execute("UPDATE approaches SET name=?,category=?,source='manual' WHERE visit_id=?", values)

    def correct_visit(self, visit_id, person_id):
        with self.lock, self._connect() as db:
            person = db.execute("SELECT name,category FROM people WHERE id=?", (person_id,)).fetchone()
            if (person_id and not person) or not db.execute("SELECT 1 FROM visits WHERE id=?", (visit_id,)).fetchone():
                raise KeyError(visit_id)
            self._label_visit(db, visit_id, person)
            db.execute("UPDATE visits SET pending_id=NULL WHERE id=?", (visit_id,))

    def visit_image(self, visit_id):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT image FROM visit_images WHERE visit_id=?", (visit_id,)).fetchone()
            return row[0] if row else None

    def sample_groups(self, person_id):
        groups = {}
        with self.lock, self._connect() as db:
            for table, kind in (("faces", "face"), ("bodies", "body")):
                for row in db.execute(f"SELECT group_id,created_at FROM {table} WHERE person_id=?", (person_id,)):
                    group = groups.setdefault(row["group_id"], {"id": row["group_id"], "time": row["created_at"], "kinds": []})
                    group["kinds"].append(kind)
        return sorted(groups.values(), key=lambda g: g["time"], reverse=True)

    def sample_image(self, person_id, group_id, kind):
        table = {"face": "faces", "body": "bodies"}.get(kind)
        if table:
            with self.lock, self._connect() as db:
                row = db.execute(f"SELECT file FROM {table} WHERE person_id=? AND group_id=?", (person_id, group_id)).fetchone()
                if row:
                    return self.root / row[0]

    def move_group(self, owner, group_id, target):
        with self.lock, self._connect() as db:
            if target and not db.execute("SELECT 1 FROM people WHERE id=?", (target,)).fetchone():
                raise KeyError(target)
            found = False
            for table, prefix in (("faces", ""), ("bodies", "body_")):
                row = db.execute(f"SELECT * FROM {table} WHERE group_id=? AND person_id=?", (group_id, owner)).fetchone()
                if not row:
                    continue
                if target:
                    db.execute(f"UPDATE {table} SET person_id=? WHERE id=?", (target, row["id"]))
                else:
                    if not found:
                        db.execute("INSERT INTO pending(id,first_seen,last_seen) VALUES (?,?,?)",
                                   (group_id, row["created_at"], time.time()))
                    db.execute(f"UPDATE pending SET {prefix}file=?,{prefix}embedding=? WHERE id=?",
                               (row["file"], row["embedding"], group_id))
                    db.execute(f"DELETE FROM {table} WHERE id=?", (row["id"],))
                found = True
            if not found:
                raise KeyError(group_id)
            self._label_group_visits(db, group_id, target)

    def delete_pending(self, item_id):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT file,body_file FROM pending WHERE id=?", (item_id,)).fetchone()
            db.execute("DELETE FROM pending WHERE id=?", (item_id,))
            if row:
                for rel in row:
                    if rel:
                        (self.root / rel).unlink(missing_ok=True)

    def expire_pending(self, days=7):
        with self.lock, self._connect() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM pending WHERE last_seen<?", (time.time() - days * 86400,))]
        for item_id in ids:
            self.delete_pending(item_id)


class HeadEngine:
    def __init__(self):
        self.ready = ort is not None and HEAD_MODEL.exists() and HEAD_MODEL.stat().st_size > 1_000_000
        self.session = None
        self.error = ""

    def detect(self, frame):
        if not self.ready:
            return []
        try:
            if self.session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self.session = ort.InferenceSession(str(HEAD_MODEL), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(frame, (640, 640)), cv2.COLOR_BGR2RGB)
            tensor = (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]
            scores, boxes = self.session.run(None, {"pixel_values": tensor})
            rects, confidences = [], []
            for score, (cx, cy, bw, bh) in zip(scores[0, :, 0], boxes[0]):
                if score < 0.4:
                    continue
                x1 = max(0, min(w, int((cx - bw / 2) * w)))
                y1 = max(0, min(h, int((cy - bh / 2) * h)))
                x2 = max(0, min(w, int((cx + bw / 2) * w)))
                y2 = max(0, min(h, int((cy + bh / 2) * h)))
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                rects.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(float(score))
            if not rects:
                return []
            indices = cv2.dnn.NMSBoxes(rects, confidences, 0.4, 0.4)
            return [[rects[i][0], rects[i][1], rects[i][0] + rects[i][2], rects[i][1] + rects[i][3]]
                    for i in np.asarray(indices).reshape(-1)]
        except Exception as exc:
            self.error = str(exc)
            self.ready = False
            return []


class FaceEngine:
    def __init__(self):
        self.ready = FACE_MODEL.stat().st_size > 100000 and MATCH_MODEL.stat().st_size > 1000000 if FACE_MODEL.exists() and MATCH_MODEL.exists() else False
        self.detector = cv2.FaceDetectorYN_create(str(FACE_MODEL), "", (320, 320)) if self.ready else None
        self.recognizer = cv2.FaceRecognizerSF_create(str(MATCH_MODEL), "") if self.ready else None
        self.lock = threading.RLock()

    def detect(self, frame):
        if not self.ready:
            return []
        with self.lock:
            self.detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = self.detector.detect(frame)
            return [] if faces is None else list(faces)

    def embedding(self, frame, face):
        with self.lock:
            crop = self.recognizer.alignCrop(frame, face)
            vector = self.recognizer.feature(crop).ravel().astype(np.float32)
        vector /= max(float(np.linalg.norm(vector)), 1e-8)
        return crop, vector

    def quality(self, frame, face):
        x, y, w, h = [int(v) for v in face[:4]]
        x, y = max(0, x), max(0, y)
        region = frame[y:min(frame.shape[0], y+h), x:min(frame.shape[1], x+w)]
        return region.size > 0 and min(w, h) >= 55 and cv2.Laplacian(region, cv2.CV_64F).var() >= 35

    def best_match(self, vector, samples, threshold):
        by_person = {}
        for known, person in samples:
            score = float(np.dot(vector, known))
            by_person[person["id"]] = max(by_person.get(person["id"], -1), score)
        ranked = sorted(by_person.items(), key=lambda x: x[1], reverse=True)
        if not ranked or ranked[0][1] < threshold or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.04):
            return None, ranked[0][1] if ranked else 0
        return ranked[0][0], ranked[0][1]

