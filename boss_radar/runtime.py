from __future__ import annotations

import threading
import time
import wave
from collections import deque
from pathlib import Path

import cv2
import numpy as np
try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None

from .core import DATA, ROOT, FaceEngine, HeadEngine, Store

try:
    import sounddevice as sd
except ImportError:
    sd = None


class Audio:
    def __init__(self, store: Store):
        self.store = store
        self.last_error = ""

    def devices(self):
        if sd is None:
            return []
        return [{"id": i, "name": d["name"]} for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]

    def status(self):
        s = self.store.settings()
        selected = self._selected(s)
        return {"available": sd is not None, "selected": selected, "mode": s["audio_mode"],
                "ready": s["audio_mode"] == "off" or selected is not None,
                "error": self.last_error}

    def play(self, level):
        threading.Thread(target=self._play, args=(level,), daemon=True).start()

    def _selected(self, settings):
        return next((d for d in self.devices() if str(d["id"]) == str(settings["audio_device"])
                     and d["name"] == settings["audio_device_name"]), None)

    def _play(self, level):
        s = self.store.settings()
        if s["audio_mode"] == "off":
            return
        selected = self._selected(s)
        if not selected or sd is None:
            self.last_error = "所选音频设备已断开；声音提示保持静音"
            return
        key = "audio_urgent_file" if level == "urgent" else "audio_soft_file"
        name = s[key]
        if not name:
            self.last_error = "请先上传提示音 WAV 文件"
            return
        path = ROOT / "assets" / "audio" / name if name in {"soft.wav", "urgent.wav"} else DATA / "audio" / name
        if not path.is_file():
            self.last_error = "提示音文件不存在"
            return
        try:
            with wave.open(str(path), "rb") as wav:
                channels, rate, width, frames = wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getnframes()
                if width != 2 or channels not in (1, 2) or frames > rate * 10:
                    raise ValueError("仅支持最长 10 秒的 16 位 PCM WAV")
                samples = np.frombuffer(wav.readframes(frames), dtype="<i2").astype(np.float32) / 32768
                samples = samples.reshape(-1, channels) * float(s["volume"])
            sd.play(samples, rate, device=selected["id"], blocking=True)
            self.last_error = ""
        except Exception as exc:
            self.last_error = str(exc)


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
    def __init__(self, store: Store, faces: FaceEngine, audio: Audio, heads: HeadEngine | None = None):
        self.store, self.faces, self.audio = store, faces, audio
        self.heads = heads or HeadEngine()
        self.lock = threading.RLock()
        self.control_lock = threading.Lock()
        self.worker = None
        self.running = False
        self.error = ""
        self.active_device = None
        self.latest_jpg = None
        self.tracks = {}
        self.events = deque(maxlen=30)
        self.next_id = 1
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
                self.tracks.clear()
                self.active_device = None
                self.worker = threading.Thread(target=self._run, daemon=True)
                self.worker.start()

    def stop(self):
        with self.control_lock:
            with self.lock:
                self.running = False
                self.latest_jpg = None
                self.tracks.clear()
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
                    "tracks": self._public_tracks(), "events": list(self.events)}

    def _public_tracks(self):
        now = time.monotonic()
        s = self.store.settings()
        result = []
        for t in self.tracks.values():
            if now - t["last"] > 2 or t.get("observations", 2) < 2:
                continue
            x = (t["box"][0] + t["box"][2]) / 2 / 640
            proximity = t["proximity"]
            direction = "左" if x < s["left_boundary"] else "右" if x > s["right_boundary"] else "中"
            zone = ["远", "中", "近"][proximity_zone(proximity, s)]
            p = self.store.person(t["person_id"]) if t["person_id"] else None
            result.append({"id": t["id"], "x": x, "proximity": round(proximity, 3), "direction": direction, "zone": zone,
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
        frame_number = 0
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
                frame = cv2.resize(frame, (640, 480))
                if self.store.settings()["mirror"]:
                    frame = cv2.flip(frame, 1)
                frame_number += 1
                with self.lock:
                    if frame_number % 5 == 0:
                        self._process(frame)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
                if ok:
                    with self.lock:
                        self.latest_jpg = buf.tobytes()
                time.sleep(0.015)
        except Exception as exc:
            self.error = f"摄像头处理出错：{exc}"
        finally:
            cap.release()
            with self.lock:
                self.running = False
                self.latest_jpg = None
                self.tracks.clear()
                self.active_device = None

    def _process(self, frame):
        # HOG gives early person detection; a visible face can also create a track
        # when HOG misses a partially visible approaching person.
        small = cv2.resize(frame, (320, 240))
        boxes, _ = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(4, 4), scale=1.07)
        bodies = [[int(2*x), int(2*y), int(2*(x+w)), int(2*(y+h))] for x, y, w, h in boxes]
        face_rows = self.faces.detect(frame)
        detections = [{"box": b, "body_box": b, "head_box": None, "face": None} for b in bodies]
        for head in self.heads.detect(frame):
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
        samples = self.store.face_samples() if face_rows else []
        used = set()
        now = time.monotonic()
        for d in detections:
            candidates = [(detection_overlap(d, t), key) for key, t in self.tracks.items() if key not in used and now - t["last"] < 2]
            score, key = max(candidates, default=(0, None))
            if score < 0.18:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = {"id": key, "box": d["box"], "body_box": d["body_box"],
                                    "head_box": d["head_box"], "last": now, "seen": 0,
                                    "observations": 0,
                                    "person_id": None, "score": 0, "votes": deque(maxlen=5),
                                    "proximity": proximity_from_detection(d),
                                    "alert_zone": -1, "alert_identity": None,
                                    "pending_saved": False, "first": now}
            t = self.tracks[key]
            used.add(key)
            t["box"], t["body_box"], t["head_box"], t["last"] = d["box"], d["body_box"], d["head_box"], now
            t["observations"] += 1
            measured = proximity_from_detection(d)
            alpha = 0.5 if measured > t["proximity"] else 0.25
            t["proximity"] += alpha * (measured - t["proximity"])
            if d["face"] is not None:
                crop, vector = self.faces.embedding(frame, d["face"])
                person_id, confidence = self.faces.best_match(vector, samples, float(self.store.settings()["match_threshold"]))
                t["votes"].append(person_id)
                t["score"] = confidence
                t["seen"] += 1
                if person_id and list(t["votes"]).count(person_id) >= 3:
                    t["person_id"] = person_id
                if not t["person_id"] and not t["pending_saved"] and t["seen"] >= 3 and now - t["first"] >= 0.8:
                    if self.faces.quality(frame, d["face"]):
                        self.store.add_pending(crop, vector)
                        t["pending_saved"] = True
            self._alert(t)
        for key in list(self.tracks):
            if now - self.tracks[key]["last"] > 3:
                del self.tracks[key]

    def _alert(self, track):
        if track.get("observations", 2) < 2:
            return
        s = self.store.settings()
        zone = proximity_zone(track["proximity"], s)
        identity = track["person_id"] or "unknown"
        if zone < track["alert_zone"] or (zone == track["alert_zone"] and identity == track.get("alert_identity")):
            return
        track["alert_zone"] = zone
        track["alert_identity"] = identity
        p = self.store.person(track["person_id"]) if track["person_id"] else None
        category = p["category"] if p else "unknown"
        rule = s[f"{category}_alert"]
        if rule == "off":
            return
        event = {"time": time.time(), "name": p["name"] if p else "未知", "category": category,
                 "zone": ["远", "中", "近"][zone], "sound": rule == "sound" and zone >= 1,
                 "direction": "左" if (track["box"][0] + track["box"][2]) / 1280 < s["left_boundary"] else
                              "右" if (track["box"][0] + track["box"][2]) / 1280 > s["right_boundary"] else "中"}
        with self.lock:
            self.events.appendleft(event)
        if event["sound"]:
            self.audio.play("urgent" if zone == 2 else "soft")

