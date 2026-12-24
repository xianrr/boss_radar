import tempfile
import unittest
import wave
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
