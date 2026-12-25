from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections import deque

import cv2

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None

from .body import BodyEngine
from .core import ROOT, FaceEngine, HeadEngine, Store, distance_score


def speaker_name(name):
    return any(word in name.lower() for word in ("扬声器", "speaker", "monitor", "显示器"))


class Audio:
    def __init__(self, store: Store):
        self.store = store
        self.last_error = ""
        self._devices = []
        self._scan_at = 0
        self._scan_lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._pending = None
        self._playing = False
        self._last_device = None

    def _output(self, *args):
        result = subprocess.run([sys.executable, str(ROOT / "boss_radar" / "audio_output.py"), *args],
                                capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "音频设备初始化失败")
        return result.stdout

    def devices(self):
        with self._scan_lock:
            if time.monotonic() >= self._scan_at:
                try:
                    self._devices = json.loads(self._output())
                except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    self._devices = []
                    self.last_error = str(exc)
                self._scan_at = time.monotonic() + 5
            return self._devices

    def _selected(self, settings):
        matches = [d for d in self.devices() if d["name"] == settings["audio_device_name"]]
        return matches[0] if len(matches) == 1 else None

    def status(self):
        s = self.store.settings()
        selected = self._selected(s)
        mode = s["audio_mode"]
        if mode == "headphones" and selected and speaker_name(selected["name"]):
            selected = None
        current = (selected["name"], selected["id"]) if selected else None
        if current and current != self._last_device:
            self.last_error = ""
        self._last_device = current
        return {"available": bool(self._devices), "devices": self._devices, "selected": selected, "mode": mode,
                "ready": mode == "off" or selected is not None,
                "error": self.last_error if mode != "off" else ""}

    def play(self, level):
        # Keep only the most recent pending alert and avoid competing streams.
        with self._play_lock:
            self._pending = level
            if self._playing:
                return
            self._playing = True
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        while True:
            with self._play_lock:
                level, self._pending = self._pending, None
                if level is None:
                    self._playing = False
                    return
            try:
                self._play(level)
                self.last_error = ""
            except Exception as exc:
                self.last_error = str(exc)
                self._scan_at = 0

    def _play(self, level):
        s = self.store.settings()
        if s["audio_mode"] == "off":
            return
        device = s["audio_device_name"]
        if not device:
            raise ValueError("请先选择输出设备")
        if s["audio_mode"] == "headphones" and speaker_name(device):
            raise ValueError("仅耳机模式请选择耳机")
        name = s[f"audio_{level}_file"]
        folder = ROOT / "assets" if name in {"soft.wav", "urgent.wav"} else self.store.root
        path = folder / "audio" / name
        if not path.is_file():
            raise ValueError("提示音文件不存在")
        try:
            self._output(device, str(path), str(s["volume"]))
        except RuntimeError as exc:
            if "-9986" not in str(exc):
                raise
            # Bluetooth may still be negotiating a new audio format.
            # Reinitialize PortAudio and resolve the device again.
            time.sleep(0.5)
            self._output(device, str(path), str(s["volume"]))


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(1, a[2] - a[0]) * max(1, a[3] - a[1])
    area_b = max(1, b[2] - b[0]) * max(1, b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def proximity_from_detection(detection):
    """Relative closeness from a real detected face or body, never an inferred display box."""
    face = detection["face"]
    if face is not None:
        return min(1.0, max(0.0, float(face[2]) / 160.0))
    head = detection.get("head_box")
    if head is not None:
        return min(1.0, max(0.0, float(head[2] - head[0]) / 185.0))
    x1, y1, x2, y2 = detection["box"]
    return min(1.0, max(0.0, float(y2 - y1) / 420.0))


def direction_for(x, settings):
    return "左" if x < settings["left_boundary"] else "右" if x > settings["right_boundary"] else "中"


def horizontal_position(track):
    box = track.get("head_box") or track["box"]
    return max(0, min(1, (box[0] + box[2]) / 1280))


def in_mute_zone(track, settings):
    zones = settings["mute_zones"]
    if not zones:
        return False
    box = track.get("head_box") or track["box"]
    x = horizontal_position(track)
    # With only a body box, approximate the head at its upper fifth.
    y = (box[1] + (box[3] - box[1]) * (0.5 if track.get("head_box") else 0.2)) / 480
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in zones)


def visit_motion(initial, final):
    change = final - initial
    if change >= 4:
        return "approaching"
    if change <= -4:
        return "receding"
    return "stable"


def proximity_zone(proximity, settings):
    if proximity >= settings["near_boundary"]:
        return 2
    if proximity >= settings["far_boundary"]:
        return 1
    return 0


def head_in_body(head, body):
    x = (head[0] + head[2]) / 2
    y = (head[1] + head[3]) / 2
    return body[0] <= x <= body[2] and body[1] - 20 <= y <= body[1] + (body[3] - body[1]) * 0.48


def usable_body_sample(body, head):
    """Check the current crop, not an estimated head carried over from another frame."""
    if not body or not head or not head_in_body(head, body):
        return False
    x1, y1, x2, y2 = body
    hx1, hy1, hx2, hy2 = head
    width, height = hx2 - hx1, hy2 - hy1
    if width <= 0 or height <= 0 or not 0.5 <= width / height <= 1.5:
        return False
    if height > (y2 - y1) * 0.6 or width > (x2 - x1) * 0.8:
        return False
    visible = max(0, min(hx2, x2) - max(hx1, x1)) * max(0, min(hy2, y2) - max(hy1, y1))
    return visible >= width * height * 0.8


def detection_overlap(detection, track):
    score = overlap(detection["box"], track["box"])
    head, prior_head = detection.get("head_box"), track.get("head_box")
    if head is not None and prior_head is not None:
        score = max(score, overlap(head, prior_head))
    if head is not None and track.get("body_box") is not None and head_in_body(head, track["body_box"]):
        score = max(score, 0.25)
    if prior_head is not None and detection.get("body_box") is not None and head_in_body(prior_head, detection["body_box"]):
        score = max(score, 0.25)
    return score


def camera_devices():
    if enumerate_cameras is None:
        return []
    try:
        return [{"index": d.index, "id": str(d.path), "name": str(d.name)}
                for d in enumerate_cameras(cv2.CAP_AVFOUNDATION)]
    except Exception:
        return []


def open_capture(index, capture_factory=None, sleeper=time.sleep, attempts=2, warmup_reads=12, *, avfoundation_only=False):
    """Open the requested device and wait for its first usable frame.

    AVFoundation may report an open camera before frames are available. Keep
    the same index during fallback, so a temporary failure cannot silently
    switch from the Mac camera to a Continuity Camera.
    """
    capture_factory = capture_factory or cv2.VideoCapture
    backends = [cv2.CAP_AVFOUNDATION] if avfoundation_only else (
        [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if cv2.videoio_registry.hasBackend(cv2.CAP_AVFOUNDATION) else [cv2.CAP_ANY])
    opened_once = False
    for _ in range(attempts):
        for backend in backends:
            cap = capture_factory(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            opened_once = True
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 15)
            for _ in range(warmup_reads):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    return cap, frame, ""
                sleeper(0.15)
            cap.release()
        sleeper(0.25)
    reason = "已打开但未收到画面；可能正被其他软件使用" if opened_once else "暂时无法打开；请检查相机权限或是否被其他软件占用"
    return None, None, f"摄像头 {index} {reason}"


class Camera:
    def __init__(self, store: Store, faces: FaceEngine, audio: Audio,
                 heads: HeadEngine | None = None, bodies: BodyEngine | None = None):
        self.store, self.faces, self.audio = store, faces, audio
        self.heads = heads or HeadEngine()
        self.bodies = bodies or BodyEngine()
        self.lock = threading.RLock()
        self.control_lock = threading.Lock()
        self.worker = None
        self.running = False
        self.error = ""
        self.active_device = None
        self.latest_jpg = None
        self.tracks = {}
        self.events = deque(maxlen=30)
        self.history_id = 0
        self.next_id = 1
        cv2.setNumThreads(2)
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def start(self):
        with self.control_lock:
            with self.lock:
                if self.running:
                    return
                if self.worker is not None and self.worker.is_alive():
                    raise RuntimeError("旧摄像头尚未关闭，请稍后重试")
                self.running = True
                self.error = ""
                self.latest_jpg = None
                self._finish_tracks()
                self.active_device = None
                self.worker = threading.Thread(target=self._run, daemon=True)
                self.worker.start()

    def stop(self):
        with self.control_lock:
            with self.lock:
                self.running = False
                self.latest_jpg = None
                self._finish_tracks()
                self.active_device = None
                worker = self.worker
            if worker and worker.is_alive():
                worker.join(timeout=12)
            if worker and worker.is_alive():
                raise RuntimeError("摄像头关闭超时，请稍后重试")

    def restart(self):
        with self.lock:
            was_running = self.running
        if was_running:
            self.stop()
            self.start()
        else:
            with self.lock:
                self.error = ""

    def status(self):
        with self.lock:
            return {"running": self.running, "error": self.error, "has_frame": self.latest_jpg is not None,
                    "active_device": self.active_device,
                    "tracks": self._public_tracks(), "events": list(self.events),
                    "history_id": self.history_id}

    def _public_tracks(self):
        now = time.monotonic()
        s = self.store.settings()
        result = []
        for t in self.tracks.values():
            if now - t["last"] > 1 or t.get("observations", 2) < 2:
                continue
            x = horizontal_position(t)
            proximity = distance_score(t["size"], s["seat_scale"])
            direction = direction_for(x, s)
            zone = ["远", "中", "近"][proximity_zone(proximity, s)]
            p = self.store.person(t["person_id"]) if t["person_id"] else None
            candidate = self.store.person(t["candidate"]) if not p and t.get("candidate") else None
            result.append({"candidate": candidate["name"] if candidate else None,
                           "id": t["id"], "x": x, "size": round(t["size"], 3),
                           "proximity": round(proximity, 3), "direction": direction, "zone": zone,
                           "offset_pct": round((x - 0.5) * 100, 1),
                           "muted": in_mute_zone(t, s),
                           "body_box": t.get("body_box"), "head_box": t.get("head_box"),
                           "name": p["name"] if p else "未知", "category": p["category"] if p else "unknown",
                           "confidence": round(t["score"], 3)})
        return result

    def _run(self):
        settings = self.store.settings()
        selected_id = settings["camera_id"]
        if selected_id:
            device = next((d for d in camera_devices() if d["id"] == selected_id), None)
            if device is None:
                with self.lock:
                    self.error = "所选摄像头未连接；请重新选择设备"
                    self.running = False
                return
            index = device["index"]
        else:
            index = int(settings["camera_index"])
            device = next((d for d in camera_devices() if d["index"] == index), None)
        with self.lock:
            if not self.running:
                return
        cap, first_frame, error = open_capture(index, avfoundation_only=bool(selected_id))
        if cap is None:
            with self.lock:
                self.error = error
                self.running = False
            return
        with self.lock:
            if self.running:
                self.active_device = device or {"index": index, "id": "", "name": f"编号 {index}"}
        next_detection = 0
        next_preview = 0
        next_heads = 0
        failed_reads = 0
        try:
            while self.running:
                if first_frame is not None:
                    ok, frame = True, first_frame
                    first_frame = None
                else:
                    ok, frame = cap.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads >= 12:
                        self.error = "摄像头连续读取失败；请检查连接或关闭占用相机的程序"
                        break
                    time.sleep(0.1)
                    continue
                failed_reads = 0
                now = time.monotonic()
                if now < next_preview:
                    continue
                next_preview = now + 1 / 12
                frame = cv2.resize(frame, (640, 480))
                if self.store.settings()["mirror"]:
                    frame = cv2.flip(frame, 1)
                if now >= next_detection:
                    next_detection = now + (0.2 if self.bodies.ready else 1 / 3)
                    self._process(frame, detect_heads=now >= next_heads)
                    if now >= next_heads:
                        next_heads = now + 0.35
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
                if ok:
                    with self.lock:
                        self.latest_jpg = buf.tobytes()

        except Exception as exc:
            self.error = f"摄像头处理出错：{exc}"
        finally:
            cap.release()
            with self.lock:
                self.running = False
                self.latest_jpg = None
                self._finish_tracks()
                self.active_device = None

    def _process(self, frame, detect_heads=True):
        if self.bodies.ready:
            bodies = self.bodies.detect(frame)
        else:
            small = cv2.resize(frame, (320, 240))
            boxes, _ = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(4, 4), scale=1.12)
            bodies = [[int(2*x), int(2*y), int(2*(x+w)), int(2*(y+h))] for x, y, w, h in boxes]
        face_rows = self.faces.detect(frame) if detect_heads else []
        heads = self.heads.detect(frame) if detect_heads else []
        detections = [{"box": b, "body_box": b, "head_box": None, "face": None} for b in bodies]
        for head in heads:
            match = next((d for d in detections if d["body_box"] is not None and d["head_box"] is None
                          and head_in_body(head, d["body_box"])), None)
            if match is None:
                detections.append({"box": head, "body_box": None, "head_box": head, "face": None})
            else:
                match["head_box"] = head
        for face in face_rows:
            x, y, w, h = [float(v) for v in face[:4]]
            cx, cy = x + w/2, y + h/2
            face_box = [int(x), int(y), int(x+w), int(y+h)]
            match = next((d for d in detections if d["face"] is None and d["head_box"] is not None
                          and overlap(face_box, d["head_box"]) >= 0.15), None)
            if match is None:
                match = next((d for d in detections if d["face"] is None and d["body_box"] is not None
                              and d["body_box"][0] <= cx <= d["body_box"][2]
                              and d["body_box"][1] <= cy <= d["body_box"][3]), None)
            if match is None:
                match = {"box": face_box, "body_box": None, "head_box": face_box, "face": None}
                detections.append(match)
            elif match["head_box"] is None:
                match["head_box"] = face_box
            match["face"] = face
        settings = self.store.settings()
        samples = self.store.face_samples() if face_rows else []
        now = time.monotonic()
        with self.lock:
            if self.worker is not None and not self.running:
                return
            self._update_tracks(detections, settings, samples, frame, detect_heads, now)

    def _update_tracks(self, detections, settings, samples, frame, detect_heads, now):
        self._finish_tracks(now)
        used = set()
        body_samples = None
        for d in detections:
            candidates = [(detection_overlap(d, t), key) for key, t in self.tracks.items() if key not in used]
            score, key = max(candidates, default=(0, None))
            if score >= 0.18 and not detect_heads:
                previous = self.tracks[key]
                if previous["head_box"] and previous["body_box"]:
                    old, new = previous["body_box"], d["body_box"]
                    dx, dy = new[0] - old[0], new[1] - old[1]
                    x1, y1, x2, y2 = previous["head_box"]
                    d["head_box"] = [x1+dx, y1+dy, x2+dx, y2+dy]
            measured = proximity_from_detection(d)
            if score < 0.18:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = {"id": key, "box": d["box"], "body_box": d["body_box"],
                                    "head_box": d["head_box"], "last": now,
                                    "observations": 0,
                                    "person_id": None, "score": 0, "votes": deque(maxlen=5),
                                    "size": measured, "proximity": distance_score(measured, settings["seat_scale"]),
                                    "alert_zone": -1, "alert_identity": None,
                                    "body_votes": deque(maxlen=3)}
            t = self.tracks[key]
            used.add(key)
            t["body_box"] = d["body_box"]
            t["box"], t["head_box"], t["last"] = d["box"], d["head_box"], now
            t["observations"] += 1
            alpha = 0.6 if measured > t["size"] else 0.4
            t["size"] += alpha * (measured - t["size"])
            t["proximity"] = distance_score(t["size"], settings["seat_scale"])
            face_sample = None
            if d["face"] is not None and now >= t.get("next_match", 0):
                crop, vector = self.faces.embedding(frame, d["face"])
                person_id, confidence = self.faces.best_match(vector, samples, float(settings["match_threshold"]))
                t["votes"].append(person_id)
                t["score"] = confidence
                if person_id and t["votes"].count(person_id) >= 3:
                    if t["person_id"] != person_id:
                        self.store.record_recognition(person_id, "face", confidence, crop)
                    t["person_id"] = person_id
                    t["next_match"] = now + 2
                    t["candidate"] = None
                    if t.get("pending_id"):
                        self.store.delete_pending(t.pop("pending_id"))
                elif not t["person_id"] and not person_id and self.faces.quality(frame, d["face"]):
                    quality = float(d["face"][2] * d["face"][3])
                    if quality > t.get("face_quality", 0):
                        t["face_quality"] = quality
                        face_sample = (crop, vector)
            if not t["person_id"]:
                if body_samples is None and t["body_box"] and self.bodies.ready and now >= t.get("next_body_match", 0):
                    body_samples = self.store.body_samples()
                self._review_samples(t, frame, face_sample, now, body_samples, detect_heads)
            self._alert(t, settings, frame)

    def _review_samples(self, track, frame, face_sample, now, body_samples, detect_heads):
        body_sample = None
        box = track["body_box"]
        if box and self.bodies.ready and now >= track.get("next_body_match", 0):
            x1, y1, x2, y2 = box
            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] >= 48 and crop.shape[1] >= 16:
                track["next_body_match"] = now + 0.35
                vector = self.bodies.embedding(crop)
                person = self.bodies.match(vector, body_samples)
                votes = track["body_votes"]
                votes.append(person)
                if person and votes.count(person) >= 2:
                    if track.get("candidate") != person:
                        score = max(float(known @ vector) for known, sample in body_samples
                                    if sample["id"] == person)
                        self.store.record_recognition(person, "body", score, crop)
                    track["candidate"] = person
                    if track.get("pending_id"):
                        self.store.delete_pending(track.pop("pending_id"))
                    track.pop("best_body", None)
                    track.pop("best_face", None)
                if detect_heads and usable_body_sample(box, track["head_box"]):
                    sharpness = cv2.Laplacian(crop, cv2.CV_64F).var()
                    quality = crop.shape[0] * min(1, sharpness / 80)
                    if quality > track.get("body_quality", -1) * 1.1:
                        track["body_quality"] = quality
                        body_sample = (crop, vector)

        if track.get("candidate"):
            return
        if face_sample:
            track["best_face"] = face_sample
        if body_sample:
            track["best_body"] = body_sample
        if track["observations"] < 2:
            return
        if not track.get("pending_id"):
            face_sample = track.get("best_face")
            body_sample = track.get("best_body")
        if face_sample or body_sample:
            track["pending_id"] = self.store.save_visit(
                track.get("pending_id"), face=face_sample, body=body_sample, visit_id=track.get("visit_id"))
            track.pop("best_face", None)
            track.pop("best_body", None)

    def clear_history(self):
        with self.lock:
            count = self.store.clear_approaches()
            for track in self.tracks.values():
                if "entry_points" in track:
                    track["history_cleared"] = True
            self.history_id = 0
            return count

    def _finish_tracks(self, now=None):
        # Allow a brief occlusion before closing a visit.
        for key, track in list(self.tracks.items()):
            if now is not None and now - track["last"] < 2:
                continue
            if "entry_points" in track and not track.get("history_cleared"):
                record = self._snapshot(track, self.store.settings(), "disappeared", "none")
                record["motion"] = visit_motion(track["entry_points"], record["proximity"])
                self.store.record_approach(record, track["visit_id"])
                self.history_id += 1
            del self.tracks[key]

    def _snapshot(self, track, settings, event, level):
        identity = track["person_id"] or track.get("candidate")
        if identity and track.get("snapshot_id") != identity:
            track["snapshot_person"] = self.store.person(identity)
            track["snapshot_id"] = identity
        person = track.get("snapshot_person") if identity else None
        source = ("face" if track["person_id"] else "body") if person else None
        x = horizontal_position(track)
        zone = proximity_zone(track["proximity"], settings)
        return {"time": time.time(), "name": person["name"] if person else "未知", "source": source,
                "category": person["category"] if person else "unknown",
                "zone": ["远", "中", "近"][zone], "direction": direction_for(x, settings),
                "proximity": round(track["proximity"] * 100), "level": level,
                "motion": None, "offset_pct": round((x - 0.5) * 100, 1), "event": event}

    @staticmethod
    def _detail_changed(previous, current):
        if any(previous[k] != current[k] for k in ("name", "source", "direction", "zone")):
            return True
        if abs(previous["proximity"] - current["proximity"]) >= 10:
            return True
        return current["time"] - previous["time"] >= 10

    def _alert(self, track, settings=None, frame=None):
        if track.get("observations", 2) < 2:
            return
        s = settings or self.store.settings()
        zone = proximity_zone(track["proximity"], s)
        identity = track["person_id"] or "unknown"
        first = "entry_points" not in track
        muted = in_mute_zone(track, s)
        if muted:
            track["alert_zone"] = -1
            track["alert_identity"] = None
        new_alert = not muted and zone >= track["alert_zone"] and (
            zone != track["alert_zone"] or identity != track.get("alert_identity"))
        if not first and track.get("history_cleared") and not new_alert:
            return
        if new_alert:
            track["alert_zone"] = zone
            track["alert_identity"] = identity

        record = self._snapshot(track, s, "appeared" if first else "update", "none")
        category = record["category"] if record["source"] == "face" else "unknown"
        rule = s[f"{category}_alert"]
        level = "none"
        if new_alert and rule != "off":
            level = "visual"
            if rule == "sound" and zone >= 1 and s["audio_mode"] != "off":
                level = "urgent" if zone == 2 else "soft"

        record["level"] = level
        if first:
            track["entry_points"] = record["proximity"]
        if not track.get("history_cleared"):
            previous = track.get("last_detail")
            if not previous or level != "none" or self._detail_changed(previous, record):
                if previous:
                    record["motion"] = visit_motion(previous["proximity"], record["proximity"])
                image = None
                if first and frame is not None:
                    x1, y1, x2, y2 = track.get("body_box") or track["box"]
                    image = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                track["visit_id"] = self.store.record_approach(record, track.get("visit_id"), track.get("pending_id"), image)
                track["last_detail"] = record
                self.history_id += 1
        if level != "none":
            self.events.appendleft({**record, "track_id": track.get("id"), "sound": level != "visual"})
            if level in ("soft", "urgent"):
                self.audio.play(level)
