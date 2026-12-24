import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from boss_radar.app import create_app
from boss_radar.core import ROOT, Store
from boss_radar.runtime import Audio, Camera, open_capture


class RadarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_review_unknown_face_then_assign_to_person(self):
        person_id = self.store.add_person("王经理", "leader")
        vector = np.zeros(128, dtype=np.float32)
        vector[0] = 1
        face = np.zeros((112, 112, 3), dtype=np.uint8)
        candidate = self.store.add_pending(face, vector)
        self.assertEqual(len(self.store.pending()), 1)
        self.store.assign_pending(candidate, person_id)
        self.assertEqual(self.store.pending(), [])
        self.assertEqual(len(self.store.face_samples()), 1)
        self.store.delete_person(person_id)
        self.assertEqual(self.store.face_samples(), [])

    def test_leader_alert_escalates_once_per_zone(self):
        class NoFaces:
            ready = False
        class FakeAudio:
            def __init__(self): self.levels = []
            def play(self, level): self.levels.append(level)
        audio = FakeAudio()
        camera = Camera(self.store, NoFaces(), audio)
        person_id = self.store.add_person("领导", "leader")
        track = {"person_id": person_id, "box": [100, 50, 200, 300], "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        camera._alert(track)
        self.assertEqual(audio.levels, ["soft"])
        track["box"][3] = 450
        camera._alert(track)
        self.assertEqual(audio.levels, ["soft", "urgent"])
        self.assertEqual(len(camera.events), 2)

    def test_recognition_upgrade_warns_at_same_distance(self):
        class NoFaces:
            ready = False
        class FakeAudio:
            def __init__(self): self.levels = []
            def play(self, level): self.levels.append(level)
        audio = FakeAudio()
        camera = Camera(self.store, NoFaces(), audio)
        person_id = self.store.add_person("领导", "leader")
        track = {"person_id": None, "box": [100, 50, 200, 450], "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        track["person_id"] = person_id
        camera._alert(track)
        self.assertEqual(audio.levels, ["urgent"])

    def test_self_can_be_managed_without_alerts(self):
        class NoFaces:
            ready = False
        class FakeAudio:
            def __init__(self): self.levels = []
            def play(self, level): self.levels.append(level)
        audio = FakeAudio()
        camera = Camera(self.store, NoFaces(), audio)
        app = create_app(store=self.store, camera=camera)
        client = app.test_client()
        response = client.post("/api/people", json={"name": "我", "category": "self"})
        self.assertEqual(response.status_code, 201)
        person_id = response.json["id"]
        self.assertEqual(self.store.person(person_id)["category"], "self")
        self.assertEqual(client.get("/api/settings").json["self_alert"], "off")
        track = {"person_id": person_id, "box": [100, 50, 200, 450], "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        self.assertEqual(list(camera.events), [])
        self.assertEqual(audio.levels, [])
        self.assertEqual(client.patch(f"/api/people/{person_id}", json={"category": "colleague"}).status_code, 200)
        self.assertEqual(self.store.person(person_id)["category"], "colleague")

    def test_audio_does_not_switch_to_another_device(self):
        class FakeAudio(Audio):
            def devices(self): return [{"id": 2, "name": "Mac Speakers"}]
        audio = FakeAudio(self.store)
        self.store.set_settings({"audio_mode": "headphones", "audio_device": "2", "audio_device_name": "USB Headphones"})
        self.assertFalse(audio.status()["ready"])

    def test_bundled_alert_files_are_supported_pcm(self):
        for name in ("soft.wav", "urgent.wav"):
            with wave.open(str(ROOT / "assets" / "audio" / name), "rb") as wav:
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertIn(wav.getnchannels(), (1, 2))
                self.assertLess(wav.getnframes() / wav.getframerate(), 10)

    def test_camera_waits_for_first_frame_without_switching_index(self):
        calls = []
        class WarmingCamera:
            def __init__(self): self.reads = 0
            def isOpened(self): return True
            def set(self, *_): return True
            def read(self):
                self.reads += 1
                return (False, None) if self.reads == 1 else (True, np.zeros((4, 4, 3), dtype=np.uint8))
            def release(self): pass
        def factory(index, backend):
            calls.append((index, backend))
            return WarmingCamera()
        cap, frame, error = open_capture(0, capture_factory=factory, sleeper=lambda _: None, attempts=1, warmup_reads=2)
        self.assertIsNotNone(cap)
        self.assertEqual(frame.shape, (4, 4, 3))
        self.assertEqual(error, "")
        self.assertTrue(all(index == 0 for index, _ in calls))

    def test_api_rejects_unlisted_file_setting(self):
        app = create_app(store=self.store)
        client = app.test_client()
        self.assertEqual(client.patch("/api/settings", json={"audio_soft_file": "../../secret"}).status_code, 400)
        self.assertEqual(client.patch("/api/settings", json={"mirror": False}).status_code, 200)
        self.assertFalse(client.get("/api/settings").json["mirror"])
        self.assertEqual(client.patch("/api/settings", json={"mirror": "false"}).status_code, 400)
        self.assertEqual(client.post("/api/people", json={"name": "同事", "category": "colleague"}).status_code, 201)

    def test_camera_id_resolves_current_index_and_never_falls_back(self):
        class NoFaces:
            ready = False
        camera = Camera(self.store, NoFaces(), Audio(self.store))
        self.store.set_settings({"camera_id": "mac-id", "camera_index": 0})
        devices = [{"index": 0, "id": "phone-id", "name": "Phone"},
                   {"index": 1, "id": "mac-id", "name": "Mac"}]
        with patch("boss_radar.runtime.camera_devices", return_value=devices), \
                patch("boss_radar.runtime.open_capture", return_value=(None, None, "offline")) as capture:
            camera.running = True
            camera._run()
            capture.assert_called_once_with(1, avfoundation_only=True)
            self.assertFalse(camera.status()["has_frame"])
        with patch("boss_radar.runtime.camera_devices", return_value=devices[:1]), \
                patch("boss_radar.runtime.open_capture") as capture:
            camera.running = True
            camera._run()
            capture.assert_not_called()
            self.assertIn("未连接", camera.status()["error"])

    def test_camera_settings_restart_running_capture(self):
        class NoFaces:
            ready = False
        camera = Camera(self.store, NoFaces(), Audio(self.store))
        app = create_app(store=self.store, camera=camera)
        client = app.test_client()
        devices = [{"index": 1, "id": "mac-id", "name": "Mac"}]
        with patch("boss_radar.app.camera_devices", return_value=devices), \
                patch.object(camera, "restart") as restart:
            response = client.patch("/api/settings", json={"camera_id": "mac-id", "mirror": False})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.store.settings()["camera_index"], 1)
            restart.assert_called_once()
            self.assertEqual(client.patch("/api/settings", json={"camera_id": "phone-id"}).status_code, 400)

    def test_camera_selection_clears_old_error_when_stopped(self):
        class NoFaces:
            ready = False
        camera = Camera(self.store, NoFaces(), Audio(self.store))
        camera.error = "摄像头 2 暂时无法打开"
        camera.restart()
        self.assertEqual(camera.status()["error"], "")


if __name__ == "__main__":
    unittest.main()
