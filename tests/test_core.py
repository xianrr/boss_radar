import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from boss_radar.app import create_app
from boss_radar.body import BodyEngine
from boss_radar.core import ROOT, Store, distance_score
from boss_radar.runtime import Audio, Camera, open_capture, proximity_from_detection, proximity_zone, usable_body_sample


class RadarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_partial_body_does_not_create_pending_until_head_is_visible(self):
        class Bodies:
            ready = True
            match = staticmethod(BodyEngine.match)
            def detect(self, frame): return [[0, 0, 163, 307]]
            def embedding(self, crop): return np.array([1., 0.])
        class Heads:
            ready = True
            boxes = []
            def detect(self, frame): return self.boxes
        class Faces:
            def detect(self, frame): return []
        heads = Heads()
        camera = Camera(self.store, Faces(), Audio(self.store), heads, Bodies())
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("boss_radar.runtime.time.monotonic", return_value=10) as clock:
            camera._process(frame)
            clock.return_value = 10.5
            camera._process(frame)
            self.assertEqual(len(camera.events), 1)
            self.assertFalse(self.store.pending())
            heads.boxes = [[74, 39, 141, 181]]
            clock.return_value = 11
            camera._process(frame)
            self.assertFalse(self.store.pending())
            heads.boxes = [[50, 15, 110, 90]]
            clock.return_value = 11.5
            camera._process(frame)
            self.assertEqual(len(self.store.pending()), 1)
        self.assertFalse(usable_body_sample([0, 0, 120, 250], [90, 10, 150, 80]))

    def test_body_then_face_in_one_visit_and_identity_confirmation(self):
        class Bodies:
            ready = True
            match = staticmethod(BodyEngine.match)
            def detect(self, frame): return [[100, 80, 180, 300]]
            def embedding(self, crop): return np.array([1., 0.])
        class Heads:
            ready = True
            def detect(self, frame): return [[113, 84, 167, 150]]
        class Faces:
            ready = True
            visible = False
            def detect(self, frame): return [np.array([110, 100, 60, 60])] if self.visible else []
            def embedding(self, frame, face): return frame[100:160, 110:170], np.array([0., 1.])
            def quality(self, frame, face): return True
            def best_match(self, vector, samples, threshold):
                return (samples[0][1]["id"], 0.9) if samples else (None, 0)
        faces = Faces()
        camera = Camera(self.store, faces, Audio(self.store), Heads(), Bodies())
        client = create_app(store=self.store, camera=camera, faces=faces).test_client()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch("boss_radar.runtime.time.monotonic", return_value=10) as timer:
            camera._process(frame)
            camera._process(frame)
            self.assertEqual(camera.events[0]["category"], "unknown")
            pending = self.store.pending()
            self.assertEqual(len(pending), 1)
            self.assertTrue(pending[0]["has_body"])
            self.assertEqual(client.get("/api/people/summary").json,
                             {"people": 0, "faces": 0, "body_only": 1})
            faces.visible = True
            camera._process(frame)
            self.assertTrue(self.store.pending()[0]["has_face"])
            self.assertEqual(client.get("/api/people/summary").json,
                             {"people": 0, "faces": 1, "body_only": 0})
            owner = self.store.add_person("甲", "leader")
            self.store.assign_pending(pending[0]["id"], owner)
            self.assertEqual(self.store.person(owner)["body_count"], 1)
            self.assertEqual(self.store.person(owner)["face_count"], 1)
            self.assertEqual(client.get("/api/people/summary").json,
                             {"people": 1, "faces": 0, "body_only": 0})
            camera.stop()
            faces.visible = False
            camera._process(frame)
            timer.return_value = 10.5
            camera._process(frame)
            track = camera.status()["tracks"][0]
            self.assertEqual(track["candidate"], "甲")
            self.assertEqual(self.store.pending(), [])
            match = client.get("/api/recognitions?method=body").json["items"][0]
            self.assertEqual(match["name"], "甲")
            path = "/api/recognitions/"+str(match["id"])
            self.assertEqual(client.get(path+"/image").mimetype, "image/jpeg")
            self.assertEqual(client.patch(path, json={"review":"wrong"}).status_code, 200)
            self.assertEqual(client.get("/api/recognitions?review=wrong").json["total"], 1)
            counts = client.get("/api/dashboard/summary").json
            self.assertEqual((counts["recognitions"], counts["unreviewed"]), (1, 0))
            self.assertEqual(track["category"], "unknown")
            other = self.store.add_person("乙", "colleague")
            self.store.delete_person(owner)
            self.store.add_face(other, frame, np.array([0., 1.]))
            faces.visible = True
            for _ in range(3):
                camera._process(frame)
            track = camera.status()["tracks"][0]
            self.assertEqual(track["name"], "乙")
            self.assertIsNone(track["candidate"])
            self.assertEqual(client.get("/api/recognitions?method=face").json["total"], 1)
            self.assertEqual(client.get("/api/pending").json, [])

    def test_sample_correction_and_visit_images(self):
        camera = Camera(self.store, None, Audio(self.store))
        client = create_app(store=self.store, camera=camera).test_client()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        sample = (frame[:64, :48], np.ones(2))
        first, second = [self.store.add_person(name, "colleague") for name in ("甲", "乙")]
        tracks = [dict(box=[left, 10, left+60, 200], person_id=None, proximity=.5,
                       alert_zone=-1, alert_identity=None) for left in (10, 320)]
        for track in tracks:
            camera._alert(track, frame=frame)
        visit, other = ["/api/visits/"+str(t["visit_id"]) for t in tracks]
        group = self.store.save_visit(face=sample, body=sample, visit_id=tracks[0]["visit_id"])
        client.post(f"/api/pending/{group}/assign", json={"person_id": first})
        camera._alert(dict(tracks[0], proximity=.9))
        self.assertEqual([r["name"] for r in client.get(visit).json], ["甲", "甲"])
        self.assertEqual(client.get(other).json[0]["name"], "未知")
        self.assertEqual(client.get(visit+"/image").mimetype, "image/jpeg")
        url = f"/api/people/{first}/samples"
        self.assertEqual(client.get(url).json[0]["kinds"], ["face", "body"])
        with client.get(f"{url}/{group}/body") as response:
            self.assertEqual(response.status_code, 200)
        client.patch(f"{url}/{group}", json={"person_id": second})
        self.assertEqual(client.get(visit).json[0]["name"], "乙")
        self.assertEqual(self.store.face_samples()[0][1]["id"], second)
        self.assertEqual(client.patch(f"{url}/{group}", json={"person_id": None}).status_code, 404)
        client.patch(f"/api/people/{second}/samples/{group}", json={"person_id": None})
        self.assertEqual(client.get(visit).json[0]["name"], "未知")
        self.assertEqual(self.store.pending()[0]["id"], group)
        client.patch(visit, json={"person_id": first})
        self.store.assign_pending(group, second)
        self.assertEqual(client.get(visit).json[0]["name"], "甲")
        client.delete("/api/approaches")
        self.assertEqual(client.get(visit+"/image").status_code, 404)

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

    def test_clear_history_preserves_tracking_and_ignores_old_exit(self):
        person_id = self.store.add_person("同事", "colleague")
        self.store.set_mute_zones([[0, 0, 0.5, 0.5]])
        camera = Camera(self.store, None, Audio(self.store))
        client = create_app(store=self.store, camera=camera).test_client()
        track = {"id": 1, "person_id": person_id, "box": [50, 50, 250, 300],
                 "proximity": 0.6, "alert_zone": -1, "alert_identity": None}
        camera.tracks[1] = track
        camera._alert(track)
        self.assertEqual(client.delete("/api/approaches").json["deleted"], 1)
        self.assertIn(1, camera.tracks)
        camera.stop()
        self.assertEqual(client.get("/api/approaches").json["total"], 0)
        self.assertIsNotNone(self.store.person(person_id))
        self.assertEqual(len(self.store.settings()["mute_zones"]), 1)
        self.assertEqual(client.delete("/api/approaches").json["deleted"], 0)

    def test_masks_follow_camera_and_mirror_and_reject_invalid_rectangles(self):
        client = create_app(store=self.store).test_client()
        self.store.set_settings({"camera_id": "first"})
        endpoint = "/api/camera/mute-zones"
        zones = [[0.125, 0.25, 0.375, 0.75], [0.5, 0.1, 0.75, 0.2]]
        self.assertEqual(client.put(endpoint, json=zones).status_code, 200)
        for invalid in ([[0, 0, 2, 1]], [[0, 0, 0, 1]], [[False, 0, 1, 1]], [None]):
            self.assertEqual(client.put(endpoint, json=invalid).status_code, 400)
        self.assertEqual(Store(self.tmp.name).settings()["mute_zones"], zones)
        self.store.set_settings({"camera_id": "second"})
        self.assertEqual(self.store.settings()["mute_zones"], [])
        self.store.set_settings({"camera_id": "first", "mirror": False})
        self.assertEqual(self.store.settings()["mute_zones"][0], [0.625, 0.25, 0.875, 0.75])
        self.assertEqual(client.put(endpoint, json=[]).json["mute_zones"], [])

    def test_muted_head_still_recognized_and_alerts_resume_on_exit(self):
        self.store.set_settings({"audio_mode": "headphones"})
        self.store.set_mute_zones([[0.1, 0.1, 0.4, 0.5]])
        person_id = self.store.add_person("领导", "leader")
        audio = Audio(self.store)
        camera = Camera(self.store, None, audio)
        track = {"id": 1, "person_id": None, "box": [70, 80, 360, 450],
                 "head_box": [100, 100, 200, 200], "proximity": 0.9, "size": 0.62,
                 "score": 0.8, "alert_zone": -1, "alert_identity": None, "last": 10}
        camera.tracks[1] = track
        with patch.object(audio, "play") as play, patch("boss_radar.runtime.time.monotonic", return_value=10):
            camera._alert(track)
            track["person_id"] = person_id
            camera._alert(track)
            current = camera.status()["tracks"][0]
            self.assertTrue(current["muted"])
            self.assertEqual(current["name"], "领导")
            self.assertFalse(camera.events)
            play.assert_not_called()
            track["head_box"] = [230, 100, 330, 200]
            camera._alert(track)
            camera._alert(track)
            play.assert_called_once_with("urgent")
            self.assertEqual(len(camera.events), 1)
            self.assertFalse(camera.status()["tracks"][0]["muted"])
            camera.stop()
        rows = self.store.approaches({}, 1, 20)["items"]
        self.assertEqual([r["event"] for r in rows], ["disappeared", "update", "update", "appeared"])
        self.assertEqual(rows[-1]["level"], "none")

    def test_leader_alert_escalates_once_per_zone(self):
        self.store.set_settings({"audio_mode": "headphones"})
        class NoFaces:
            ready = False
        class FakeAudio:
            def __init__(self): self.levels = []
            def play(self, level): self.levels.append(level)
        audio = FakeAudio()
        camera = Camera(self.store, NoFaces(), audio)
        person_id = self.store.add_person("领导", "leader")
        track = {"person_id": person_id, "box": [100, 50, 200, 300], "proximity": 0.62,
                 "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        camera._alert(track)
        self.assertEqual(audio.levels, ["soft"])
        track["proximity"] = 0.9
        camera._alert(track)
        self.assertEqual(audio.levels, ["soft", "urgent"])
        self.assertEqual(len(camera.events), 2)
        self.assertEqual([e["level"] for e in camera.events], ["urgent", "soft"])

    def test_recognition_upgrade_warns_at_same_distance(self):
        self.store.set_settings({"audio_mode": "headphones"})
        class NoFaces:
            ready = False
        class FakeAudio:
            def __init__(self): self.levels = []
            def play(self, level): self.levels.append(level)
        audio = FakeAudio()
        camera = Camera(self.store, NoFaces(), audio)
        person_id = self.store.add_person("领导", "leader")
        track = {"person_id": None, "box": [100, 50, 200, 450], "proximity": 0.9,
                 "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        track["person_id"] = person_id
        camera._alert(track)
        self.assertEqual(audio.levels, ["urgent"])

    def test_one_visit_with_movement_details_and_alerts(self):
        camera = Camera(self.store, None, Audio(self.store))
        track = {"id": 1, "person_id": None, "box": [320, 20, 448, 200],
                 "alert_zone": -1, "alert_identity": None, "last": 10}
        camera.tracks[1] = track
        for score in [.55, .57, .61, .50, .91, .81]:
            track["proximity"] = score
            camera._alert(track)
        self.assertEqual(len(camera.events), 2)
        camera._finish_tracks(11.9)
        self.assertEqual(self.store.visits({}, 1, 20)["total"], 1)
        camera._finish_tracks(12)
        camera.stop()
        client = create_app(store=self.store, camera=camera).test_client()
        rows = client.get("/api/approaches").json["items"]
        self.assertEqual([r["event"] for r in rows], ["disappeared", "update", "update", "appeared"])
        self.assertEqual(rows[0]["motion"], "approaching")
        self.assertEqual(rows[0]["offset_pct"], 10.0)
        self.assertIsNone(rows[-1]["motion"])
        visits = client.get("/api/visits").json
        self.assertEqual(visits["total"], 1)
        details = client.get("/api/visits/"+str(visits["items"][0]["id"])).json
        self.assertEqual([r["proximity"] for r in details], [55, 91, 81, 81])

    def test_simultaneous_visits_keep_separate_details_and_periodic_observations(self):
        camera = Camera(self.store, None, Audio(self.store))
        for key, left in [(1, 10), (2, 520)]:
            camera.tracks[key] = {"id": key, "person_id": None, "box": [left, 10, left+60, 200],
                                  "proximity": .55, "alert_zone": -1, "alert_identity": None}
        with patch("boss_radar.runtime.time.time", return_value=100) as clock:
            for t in camera.tracks.values():
                camera._alert(t)
            clock.return_value = 111
            camera._alert(camera.tracks[1])
            counts = self.store.dashboard_summary()
            self.assertEqual((counts["visits"], counts["active_visits"]), (2, 2))
            clock.return_value = 115
            camera.stop()
        self.assertEqual(self.store.dashboard_summary()["active_visits"], 0)
        client = create_app(store=self.store).test_client()
        visits = client.get("/api/visits").json["items"]
        self.assertEqual(len(visits), 2)
        for visit in visits:
            self.assertEqual(visit["duration"], 15)
            details = client.get("/api/visits/"+str(visit["id"])).json
            self.assertTrue(all(row["direction"] == visit["entry_direction"] for row in details))
            self.assertEqual(len(details), 3 if visit["entry_direction"] == "左" else 2)
        self.assertEqual(client.delete("/api/approaches").json["deleted"], 2)
        self.assertEqual(client.get("/api/approaches").json["total"], 0)

    def test_history_survives_restart_and_filters_unalerted_movements(self):
        person_id = self.store.add_person("小王", "self")
        camera = Camera(self.store, None, Audio(self.store))
        track = {"person_id": person_id, "box": [100, 40, 180, 200], "proximity": 0.55,
                 "alert_zone": -1, "alert_identity": None, "observations": 1}
        camera.tracks[1] = track
        camera._alert(track)
        track["observations"] = 2
        with patch("boss_radar.runtime.time.time", side_effect=[100, 101, 102, 103]):
            camera._alert(track)
            track["proximity"] = 0.69
            camera._alert(track)
            track["box"] = [480, 40, 560, 200]
            track["proximity"] = 0.42
            camera._alert(track)
            camera.stop()
        self.assertFalse(camera.events)
        client = create_app(store=Store(self.tmp.name)).test_client()
        result = client.get("/api/approaches?size=1&page=4").json
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["items"][0]["proximity"], 55)
        query = {"name": "王", "category": "self", "direction": "右", "level": "none",
                 "event": "disappeared", "motion": "receding",
                 "start": 102, "end": 104, "min": 40, "max": 45}
        result = client.get("/api/approaches", query_string=query).json
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["time"], 103)
        visit = client.get("/api/visits", query_string=query).json["items"][0]
        self.assertEqual((visit["entry_direction"],visit["exit_direction"],visit["duration"]), ("左","右",3))
        self.assertEqual(client.get("/api/approaches?min=90&max=10").status_code, 400)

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
        track = {"person_id": person_id, "box": [100, 50, 200, 450], "proximity": 0.9,
                 "alert_zone": -1, "alert_identity": None}
        camera._alert(track)
        self.assertEqual(list(camera.events), [])
        self.assertEqual(audio.levels, [])
        self.assertEqual(client.patch(f"/api/people/{person_id}", json={"category": "colleague"}).status_code, 200)
        self.assertEqual(self.store.person(person_id)["category"], "colleague")

    def test_distance_uses_observed_size_instead_of_inferred_box_bottom(self):
        settings = self.store.settings()
        far_face = {"box": [10, 10, 250, 480], "face": np.array([100, 100, 48, 48])}
        near_face = {"box": [10, 10, 250, 480], "face": np.array([100, 100, 145, 145])}
        self.assertEqual(proximity_zone(proximity_from_detection(far_face), settings), 0)
        self.assertEqual(proximity_zone(proximity_from_detection(near_face), settings), 2)
        self.assertEqual(proximity_zone(proximity_from_detection({"box": [0, 0, 100, 230], "face": None}), settings), 1)
        back_head = {"box": [10, 10, 250, 480], "body_box": None,
                     "head_box": [100, 390, 146, 455], "face": None}
        self.assertEqual(proximity_zone(proximity_from_detection(back_head), settings), 0)

    def test_head_and_body_boxes_remain_distinct(self):
        class NoFaces:
            ready = False
            def detect(self, frame): return []
        class Heads:
            ready = True
            def detect(self, frame): return [[105, 35, 165, 105]]
        class Hog:
            def detectMultiScale(self, frame, **kwargs):
                return np.array([[40, 10, 80, 200]]), None
        camera = Camera(self.store, NoFaces(), Audio(self.store), Heads())
        camera.bodies.ready = False
        camera.hog = Hog()
        camera._process(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(camera.status()["tracks"], [])
        camera._process(np.zeros((480, 640, 3), dtype=np.uint8))
        tracks = camera.status()["tracks"]
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["body_box"], [80, 20, 240, 420])
        self.assertEqual(tracks[0]["head_box"], [105, 35, 165, 105])
        self.assertEqual(tracks[0]["zone"], "中")
        self.assertEqual(tracks[0]["name"], "未知")

    def test_head_without_body_is_tracked(self):
        class NoFaces:
            ready = False
            def detect(self, frame): return []
        class Heads:
            ready = True
            def detect(self, frame): return [[300, 100, 410, 210]]
        class Hog:
            def detectMultiScale(self, frame, **kwargs): return np.empty((0, 4)), None
        camera = Camera(self.store, NoFaces(), Audio(self.store), Heads())
        camera.bodies.ready = False
        camera.hog = Hog()
        camera._process(np.zeros((480, 640, 3), dtype=np.uint8))
        camera._process(np.zeros((480, 640, 3), dtype=np.uint8))
        tracks = camera.status()["tracks"]
        self.assertEqual(len(tracks), 1)
        self.assertIsNone(tracks[0]["body_box"])
        self.assertEqual(tracks[0]["head_box"], [300, 100, 410, 210])
        self.assertEqual(tracks[0]["zone"], "近")

    def test_recognized_face_labels_the_head_track(self):
        person_id = self.store.add_person("测试人员", "colleague")
        class Faces:
            ready = True
            def detect(self, frame): return [np.array([110, 115, 60, 60])]
            def embedding(self, frame, face):
                return np.zeros((112, 112, 3), dtype=np.uint8), np.zeros(128, dtype=np.float32)
            def best_match(self, vector, samples, threshold): return person_id, 0.82
            def quality(self, frame, face): return True
        class Heads:
            ready = True
            def detect(self, frame): return [[100, 100, 180, 190]]
        class Hog:
            def detectMultiScale(self, frame, **kwargs): return np.empty((0, 4)), None
        camera = Camera(self.store, Faces(), Audio(self.store), Heads())
        camera.bodies.ready = False
        camera.hog = Hog()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(3):
            camera._process(frame)
        tracks = camera.status()["tracks"]
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["name"], "测试人员")
        self.assertEqual(tracks[0]["head_box"], [100, 100, 180, 190])

    def test_seat_calibration_and_legacy_thresholds(self):
        with self.store._connect() as db:
            db.execute("DELETE FROM settings WHERE key='distance_version'")
        self.store.set_settings({"far_boundary": 0.1, "near_boundary": 0.44})
        settings = Store(self.tmp.name).settings()
        self.assertEqual(settings, Store(self.tmp.name).settings())
        self.assertAlmostEqual(settings["near_boundary"], distance_score(0.44, 0.62), places=2)
        self.assertAlmostEqual(distance_score(0.5, 0.5), 0.9)
        self.assertGreater(distance_score(0.2, 0.62) - distance_score(0.1, 0.62), 0.2)

    def test_audio_reconnect_and_saved_source(self):
        import io
        class FakeAudio(Audio):
            def devices(self): return self.outputs
        audio = FakeAudio(self.store)
        audio.outputs = [{"id": 1, "name": "AirPods"}]
        client = create_app(store=self.store, audio=audio).test_client()
        self.assertEqual(client.patch("/api/settings", json={"audio_mode": "headphones",
                         "audio_device_name": "AirPods"}).status_code, 200)
        wav = (ROOT / "assets/audio/soft.wav").read_bytes()
        self.assertEqual(client.post("/api/audio/upload/soft", data={"file": (io.BytesIO(wav), "test.wav")}).status_code, 200)
        audio.outputs = [{"id": 1, "name": "屏幕"}]
        self.assertFalse(audio.status()["ready"])
        audio.last_error = "设备已断开"
        audio.outputs.append({"id": 4, "name": "AirPods"})
        self.assertEqual(audio.status()["selected"]["id"], 4)
        self.assertEqual(audio.status()["error"], "")
        settings = Store(self.tmp.name).settings()
        self.assertEqual(settings["audio_soft_label"], "test.wav")
        self.assertTrue((self.store.root / "audio" / settings["audio_soft_file"]).is_file())

    def test_audio_retries_with_fresh_device_lookup_after_portaudio_error(self):
        audio = Audio(self.store)
        self.store.set_settings({"audio_mode": "headphones", "audio_device_name": "AirPods"})
        with patch.object(audio, "_output", side_effect=[RuntimeError("PaErrorCode -9986"), ""]) as run, \
                patch("boss_radar.runtime.time.sleep"):
            audio._play("soft")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args[0], "AirPods")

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
