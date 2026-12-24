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
                CREATE TABLE IF NOT EXISTS pending (
                    id TEXT PRIMARY KEY, file TEXT NOT NULL, embedding TEXT NOT NULL,
                    first_seen REAL NOT NULL, last_seen REAL NOT NULL, seen_count INTEGER NOT NULL DEFAULT 1);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS camera_masks (camera TEXT PRIMARY KEY, zones TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS approaches (
                    id INTEGER PRIMARY KEY, time REAL NOT NULL, name TEXT NOT NULL,
                    category TEXT NOT NULL, direction TEXT NOT NULL, proximity INTEGER NOT NULL,
                    zone TEXT NOT NULL, level TEXT NOT NULL, motion TEXT, offset_pct REAL, event TEXT);
                CREATE INDEX IF NOT EXISTS approaches_time ON approaches(time DESC, id DESC);
            """)

            columns = {row["name"] for row in db.execute("PRAGMA table_info(approaches)")}
            if "motion" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN motion TEXT")
            if "offset_pct" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN offset_pct REAL")
            if "event" not in columns:
                db.execute("ALTER TABLE approaches ADD COLUMN event TEXT")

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

    def record_approach(self, record):
        with self.lock, self._connect() as db:
            cursor = db.execute("""
                INSERT INTO approaches(time,name,category,direction,proximity,zone,level,motion,offset_pct,event)
                VALUES (:time,:name,:category,:direction,:proximity,:zone,:level,:motion,:offset_pct,:event)
            """, record)
            return cursor.lastrowid

    def clear_approaches(self):
        with self.lock, self._connect() as db:
            return db.execute("DELETE FROM approaches").rowcount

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

    def people(self):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute("SELECT p.*, COUNT(f.id) AS face_count FROM people p LEFT JOIN faces f ON p.id=f.person_id GROUP BY p.id ORDER BY p.priority DESC,p.name")]

    def person(self, person_id):
        return next((p for p in self.people() if p["id"] == person_id), None)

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
            paths = [r[0] for r in db.execute("SELECT file FROM faces WHERE person_id=?", (person_id,))]
            db.execute("DELETE FROM people WHERE id=?", (person_id,))
        for path in paths:
            (self.root / path).unlink(missing_ok=True)

    def add_face(self, person_id, image, embedding):
        if not self.person(person_id):
            raise KeyError(person_id)
        face_id = uuid.uuid4().hex
        rel = f"faces/{face_id}.jpg"
        if not cv2.imwrite(str(self.root / rel), image):
            raise OSError("Could not save face")
        with self.lock, self._connect() as db:
            db.execute("INSERT INTO faces VALUES (?,?,?,?,?)", (face_id, person_id, rel, json.dumps(embedding.tolist()), time.time()))
        return face_id

    def face_samples(self):
        with self.lock, self._connect() as db:
            rows = db.execute("SELECT f.embedding,p.id,p.name,p.category,p.priority FROM faces f JOIN people p ON f.person_id=p.id WHERE p.enabled=1").fetchall()
            return [(np.asarray(json.loads(r["embedding"]), dtype=np.float32), dict(r)) for r in rows]

    def pending(self):
        with self.lock, self._connect() as db:
            return [dict(r) for r in db.execute("SELECT id,first_seen,last_seen,seen_count FROM pending ORDER BY last_seen DESC")]

    def add_pending(self, image, embedding):
        # One crop per visit; conservative de-duplication avoids a flood of near-identical entries.
        now = time.time()
        with self.lock, self._connect() as db:
            for r in db.execute("SELECT id,embedding FROM pending WHERE last_seen>?", (now - 86400,)):
                prior = np.asarray(json.loads(r["embedding"]), dtype=np.float32)
                if float(np.dot(prior, embedding)) > 0.72:
                    db.execute("UPDATE pending SET last_seen=?,seen_count=seen_count+1 WHERE id=?", (now, r["id"]))
                    return r["id"]
            item_id = uuid.uuid4().hex
            rel = f"pending/{item_id}.jpg"
            if not cv2.imwrite(str(self.root / rel), image):
                raise OSError("Could not save pending face")
            db.execute("INSERT INTO pending VALUES (?,?,?,?,?,1)", (item_id, rel, json.dumps(embedding.tolist()), now, now))
            return item_id

    def pending_image(self, item_id):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT file FROM pending WHERE id=?", (item_id,)).fetchone()
            return self.root / row[0] if row else None

    def assign_pending(self, item_id, person_id):
        path = self.pending_image(item_id)
        if not path:
            raise KeyError(item_id)
        with self.lock, self._connect() as db:
            r = db.execute("SELECT embedding FROM pending WHERE id=?", (item_id,)).fetchone()
        image = cv2.imread(str(path))
        self.add_face(person_id, image, np.asarray(json.loads(r[0]), dtype=np.float32))
        self.delete_pending(item_id)

    def delete_pending(self, item_id):
        path = self.pending_image(item_id)
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM pending WHERE id=?", (item_id,))
        if path:
            path.unlink(missing_ok=True)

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

