from __future__ import annotations

import argparse
import io
import time
import uuid
import wave
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from .core import ROOT, FaceEngine, Store
from .runtime import Audio, Camera, camera_devices, speaker_name


def create_app(store=None, faces=None, audio=None, camera=None):
    store = store or Store()
    faces = faces or FaceEngine()
    audio = audio or Audio(store)
    camera = camera or Camera(store, faces, audio)
    store.expire_pending()
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/web")
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.extensions["radar"] = {"store": store, "faces": faces, "audio": audio, "camera": camera}

    @app.before_request
    def local_only():
        if request.host.split(":")[0] not in {"127.0.0.1", "localhost"}:
            abort(403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("Origin")
            if origin and origin not in {f"http://{request.host}"}:
                abort(403)

    @app.get("/people")
    @app.get("/pending")
    @app.get("/recognitions")
    @app.get("/history")
    def records():
        return send_from_directory(ROOT / "web", "records.html")

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "web", "index.html")

    @app.get("/api/status")
    def status():
        return jsonify({"camera": camera.status(), "models_ready": faces.ready,
                        "head_model_ready": camera.heads.ready,
                        "body_model_ready": camera.bodies.ready,
                        "audio": audio.status(), "settings": store.settings()})

    @app.post("/api/camera/start")
    def start():
        try:
            camera.start()
            return jsonify({"ok": True})
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.delete("/api/approaches")
    def clear_approaches():
        return jsonify({"deleted": camera.clear_history()})

    @app.get("/api/visits")
    @app.get("/api/recognitions")
    @app.get("/api/approaches")
    def approaches():
        filters = {key: request.args.get(key, "").strip()
                   for key in ("name", "category", "direction", "level", "motion", "event", "method", "review")}
        try:
            page = int(request.args.get("page", 1))
            size = int(request.args.get("size", 20))
            if not 1 <= page <= 1_000_000 or not 1 <= size <= 100:
                raise ValueError
            for key in ("start", "end", "min", "max"):
                if request.args.get(key):
                    filters[key] = int(request.args[key])
            if not 0 <= filters.get("min", 0) <= filters.get("max", 100) <= 100:
                raise ValueError
            if filters.get("start", 0) >= filters.get("end", 253402300800):
                raise ValueError
        except ValueError:
            return jsonify({"error": "请检查时间、接近度范围和页码"}), 400
        if request.path == "/api/recognitions":
            return jsonify(store.recognitions(filters, page, size))
        if request.path == "/api/visits":
            return jsonify(store.visits(filters, page, size))
        return jsonify(store.approaches(filters, page, size))

    @app.get("/api/visits/<int:visit_id>")
    def visit_details(visit_id):
        return jsonify(store.visit_details(visit_id))

    @app.get("/api/visits/<int:visit_id>/image")
    def visit_image(visit_id):
        image = store.visit_image(visit_id)
        if not image:
            abort(404)
        return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    def selected_person():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "person_id" not in body:
            abort(400)
        value = body["person_id"]
        if value is not None and (not isinstance(value, str) or not value):
            abort(400)
        return value

    @app.patch("/api/visits/<int:visit_id>")
    def correct_visit(visit_id):
        try:
            store.correct_visit(visit_id, selected_person())
        except KeyError:
            abort(404)
        return jsonify({"ok": True})

    @app.get("/api/people/<owner>/samples")
    def samples(owner):
        return jsonify(store.sample_groups(owner))

    @app.get("/api/people/<owner>/samples/<group_id>/<kind>")
    def sample_image(owner, group_id, kind):
        path = store.sample_image(owner, group_id, kind)
        if not path or not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/jpeg", max_age=0)

    @app.patch("/api/people/<owner>/samples/<group_id>")
    def move_sample(owner, group_id):
        try:
            store.move_group(owner, group_id, selected_person())
        except KeyError:
            abort(404)
        return jsonify({"ok": True})

    @app.get("/api/recognitions/<int:key>/image")
    def recognition_image(key):
        image = store.recognition_image(key)
        if not image:
            abort(404)
        return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.patch("/api/recognitions/<int:key>")
    def review_recognition(key):
        review = (request.get_json(silent=True) or {}).get("review")
        if review not in ("correct", "wrong", "unreviewed"):
            return jsonify({"error": "请选择复核结果"}), 400
        if not store.review_recognition(key, review):
            abort(404)
        return jsonify({"ok": True})

    @app.delete("/api/recognitions/<int:key>")
    def delete_recognition(key):
        store.delete_recognition(key)
        return jsonify({"ok": True})

    @app.post("/api/camera/stop")
    def stop():
        try:
            camera.stop()
            return jsonify({"ok": True})
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @app.get("/api/cameras")
    def cameras():
        return jsonify(camera_devices())

    @app.get("/camera-frame.jpg")
    def camera_frame():
        with camera.lock:
            jpg = camera.latest_jpg
        return Response(jpg or b"", status=200 if jpg else 503, mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/video")
    def video():
        def stream():
            previous = None
            while True:
                with camera.lock:
                    jpg = camera.latest_jpg
                if jpg and jpg is not previous:
                    previous = jpg
                    yield (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                           + jpg + b"\r\n")
                time.sleep(0.08)
        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/dashboard/summary")
    def dashboard_summary():
        return jsonify(store.dashboard_summary())

    @app.get("/api/people/summary")
    def people_summary():
        return jsonify(store.people_summary())

    @app.route("/api/people", methods=["GET", "POST"])
    def people():
        if request.method == "GET":
            return jsonify(store.people())
        body = request.get_json(silent=True) or {}
        try:
            person_id = store.add_person(body.get("name", ""), body.get("category", ""), body.get("priority", 1))
            return jsonify({"id": person_id}), 201
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/people/<person_id>", methods=["PATCH", "DELETE"])
    def person(person_id):
        if request.method == "DELETE":
            store.delete_person(person_id)
            return jsonify({"ok": True})
        try:
            store.update_person(person_id, request.get_json(silent=True) or {})
            return jsonify({"ok": True})
        except KeyError:
            abort(404)
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/people/<person_id>/photos")
    @app.post("/api/people/<person_id>/body-photos")
    def upload_face(person_id):
        if not store.person(person_id):
            abort(404)
        body_photo = request.path.endswith("/body-photos")
        if body_photo and not camera.bodies.ready:
            return jsonify({"error": "人体模型不可用，请检查模型文件"}), 503
        if not body_photo and not faces.ready:
            return jsonify({"error": "人脸模型尚未安装"}), 503
        file = request.files.get("photo")
        if not file:
            return jsonify({"error": "请选择照片"}), 400
        encoded = np.frombuffer(file.read(), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.shape[0] * image.shape[1] > 24_000_000:
            return jsonify({"error": "无法读取照片或尺寸过大"}), 400
        if body_photo:
            boxes = camera.bodies.detect(image)
            if len(boxes) != 1:
                return jsonify({"error": "请上传仅包含一名站立人员的全身照"}), 400
            x1, y1, x2, y2 = boxes[0]
            crop = image[y1:y2, x1:x2]
            if crop.shape[0] < 80 or crop.shape[1] < 24:
                return jsonify({"error": "人体太小，请选择更清晰的全身照"}), 400
            sample_id = store.add_body(person_id, crop, camera.bodies.embedding(crop))
            return jsonify({"id": sample_id}), 201
        found = faces.detect(image)
        if len(found) != 1:
            return jsonify({"error": "照片需要有且仅有一张清晰人脸"}), 400
        if not faces.quality(image, found[0]):
            return jsonify({"error": "人脸太小或模糊，请上传更清晰的照片"}), 400
        crop, embedding = faces.embedding(image, found[0])
        face_id = store.add_face(person_id, crop, embedding)
        return jsonify({"id": face_id}), 201

    @app.get("/api/pending")
    def pending():
        return jsonify(store.pending())

    @app.get("/api/pending/<item_id>/image")
    def pending_image(item_id):
        path = store.pending_image(item_id, request.args.get("kind", "face"))
        if not path:
            abort(404)
        return send_file(path, mimetype="image/jpeg")

    @app.post("/api/pending/<item_id>/assign")
    def assign_pending(item_id):
        person_id = (request.get_json(silent=True) or {}).get("person_id")
        try:
            store.assign_pending(item_id, person_id)
            return jsonify({"ok": True})
        except KeyError:
            abort(404)

    @app.delete("/api/pending/<item_id>")
    def delete_pending(item_id):
        store.delete_pending(item_id)
        return jsonify({"ok": True})

    @app.put("/api/camera/mute-zones")
    def mute_zones():
        zones = request.get_json(silent=True)
        if not isinstance(zones, list) or len(zones) > 12:
            return jsonify({"error": "最多设置 12 个屏蔽区"}), 400
        for rect in zones:
            if not isinstance(rect, list) or len(rect) != 4 or not all(
                    type(v) in (int, float) and 0 <= v <= 1 for v in rect):
                return jsonify({"error": "屏蔽区坐标无效"}), 400
            x1, y1, x2, y2 = rect
            if x1 >= x2 or y1 >= y2:
                return jsonify({"error": "屏蔽区必须有宽度和高度"}), 400
        store.set_mute_zones(zones)
        return jsonify({"mute_zones": store.settings()["mute_zones"]})

    @app.route("/api/settings", methods=["GET", "PATCH"])
    def settings():
        if request.method == "GET":
            return jsonify(store.settings())
        body = request.get_json(silent=True) or {}
        try:
            editable = {"camera_index", "camera_id", "mirror", "audio_mode", "audio_device", "volume", "far_boundary", "near_boundary",
                        "left_boundary", "right_boundary", "match_threshold", "unknown_alert", "colleague_alert",
                        "leader_alert", "other_alert", "self_alert", "seat_scale", "audio_device_name"}
            if not set(body) <= editable:
                raise ValueError("Invalid setting")
            for key in ("far_boundary", "near_boundary", "left_boundary", "right_boundary", "match_threshold", "volume"):
                if key in body and not 0 <= float(body[key]) <= 1:
                    raise ValueError(f"{key} must be between 0 and 1")
            if "audio_mode" in body and body["audio_mode"] not in {"off", "headphones", "speaker"}:
                raise ValueError("Invalid audio mode")
            for key in ("unknown_alert", "colleague_alert", "leader_alert", "other_alert", "self_alert"):
                if key in body and body[key] not in {"off", "visual", "sound"}:
                    raise ValueError(f"Invalid {key}")
            if "camera_index" in body and not 0 <= int(body["camera_index"]) <= 10:
                raise ValueError("Invalid camera index")
            if "camera_id" in body:
                if not isinstance(body["camera_id"], str):
                    raise ValueError("Invalid camera ID")
                selected_camera = next((d for d in camera_devices() if d["id"] == body["camera_id"]), None)
                if selected_camera is None:
                    raise ValueError("所选摄像头已断开，请刷新设备列表")
                body["camera_index"] = selected_camera["index"]
            if "mirror" in body and not isinstance(body["mirror"], bool):
                raise ValueError("Invalid mirror setting")
            if "seat_scale" in body:
                body["seat_scale"] = float(body["seat_scale"])
                if not 0.15 <= body["seat_scale"] <= 1:
                    raise ValueError("请在正常坐姿下重新校准")
            if "audio_device_name" in body:
                name = body["audio_device_name"]
                matches = [d for d in audio.devices() if d["name"] == name]
                if len(matches) == 1:
                    body["audio_device"] = str(matches[0]["id"])
                elif name != store.settings()["audio_device_name"]:
                    raise ValueError("设备已断开或有同名设备，请重新选择")
            elif "audio_device" in body:
                selected = next((d for d in audio.devices() if str(d["id"]) == str(body["audio_device"])), None)
                if not selected:
                    raise ValueError("设备已断开，保留原来的输出设置")
                body["audio_device_name"] = selected["name"]
            merged = store.settings() | body
            if ("audio_mode" in body or "audio_device" in body) and merged["audio_mode"] == "headphones" and speaker_name(merged["audio_device_name"]):
                raise ValueError("仅耳机模式请选择耳机")
            if merged["far_boundary"] >= merged["near_boundary"] or merged["left_boundary"] >= merged["right_boundary"]:
                raise ValueError("Boundary order is invalid")
            store.set_settings(body)
            if "audio_device" in body or "audio_mode" in body:
                audio.last_error = ""
            if "camera_id" in body:
                camera.restart()
            return jsonify(store.settings())
        except (ValueError, TypeError, RuntimeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/audio/devices")
    def audio_devices():
        return jsonify(audio.devices())

    @app.post("/api/audio/upload/<level>")
    def audio_upload(level):
        if level not in {"soft", "urgent"}:
            abort(404)
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "请选择 WAV 文件"}), 400
        content = file.read()
        try:
            with wave.open(io.BytesIO(content), "rb") as wav:
                if wav.getsampwidth() != 2 or wav.getnchannels() not in (1, 2) or wav.getnframes() > wav.getframerate() * 10:
                    raise ValueError("需要最长 10 秒的 16 位 PCM WAV")
        except (wave.Error, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        folder = store.root / "audio"
        folder.mkdir(exist_ok=True)
        name = f"{uuid.uuid4().hex}.wav"
        (folder / name).write_bytes(content)
        store.set_settings({f"audio_{level}_file": name, f"audio_{level}_label": file.filename})
        return jsonify({"ok": True, "label": file.filename})

    @app.post("/api/audio/test/<level>")
    def test_audio(level):
        if level not in {"soft", "urgent"}:
            abort(404)
        if store.settings()["audio_mode"] == "off":
            return jsonify({"error": "请先选择播放模式"}), 409
        if not audio.status()["ready"]:
            return jsonify({"error": "所选音频设备不可用"}), 409
        audio.play(level)
        return jsonify({"ok": True})

    return app


def main():
    parser = argparse.ArgumentParser(description="Local workstation rear-view radar")
    parser.add_argument("--no-camera", action="store_true", help="Start web UI without opening a camera")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app()
    if not args.no_camera:
        app.extensions["radar"]["camera"].start()
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)
    finally:
        app.extensions["radar"]["camera"].stop()


if __name__ == "__main__":
    main()
