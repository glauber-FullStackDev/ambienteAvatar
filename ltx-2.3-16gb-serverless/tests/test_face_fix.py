from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

SERVERLESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVERLESS / "src"))
import face_fix
import handler
from jobs import JobRecord
from webhook import build_payload
from runpod_compat import runpod_output

BASE = {"project_id": "p", "job_id": "j", "image_url": "https://example.com/a.png",
        "audio_url": "https://example.com/a.wav", "seed": 42}
TEMPLATE = SERVERLESS / "assets" / "facefix_ltx23_api_v2.json"


class FaceFixTests(unittest.TestCase):
    def test_opt_in_and_validation(self):
        for value in (None, {}, {"enabled": False}):
            self.assertFalse(handler.validate_input({**BASE, "face_fix": value})["_face_fix_enabled"])
        self.assertTrue(handler.validate_input({**BASE, "face_fix": {"enabled": True}})["_face_fix_enabled"])
        for value in ([], "true", {"enabled": None}, {"enabled": True, "seed": 9}):
            with self.subTest(value=value), self.assertRaises(handler.InputError):
                handler.validate_input({**BASE, "face_fix": value})

    def test_response_webhook_and_status_do_not_expose_flag(self):
        results = []
        for enabled in (False, True):
            params = handler.validate_input({**BASE, "face_fix": {"enabled": enabled}})
            record = JobRecord("j", "p", "completed", params, created_at=1, result={"video_url": "video", "last_frame_url": "frame"})
            payload = build_payload("job.completed", record)
            results.append((record.to_dict(), payload["parameters"], runpod_output(record)["parameters"]))
        self.assertEqual(results[0], results[1])
        self.assertNotIn("face_fix", json.dumps(results))

    def test_history_output_must_be_exact_node_and_safe_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "output/facefix/jobs/token"
            directory.mkdir(parents=True)
            (directory / "ok.mp4").touch()
            history = {"outputs": {"26": {"images": [{"filename": "ok.mp4", "subfolder": "facefix/jobs/token", "type": "output"}]}}}
            self.assertEqual(face_fix._output_file(history, root, "token"), (directory / "ok.mp4").resolve())
            history["outputs"]["26"]["images"][0]["subfolder"] = "../../etc"
            with self.assertRaises(ValueError):
                face_fix._output_file(history, root, "token")

    def test_failed_prompt_restarts_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "original.mp4"
            source.touch()
            restart = MagicMock()
            with patch.object(face_fix, "TEMPLATE", TEMPLATE), patch.object(face_fix, "_probe", return_value={}), \
                    patch.object(face_fix.requests, "post", side_effect=TimeoutError("timeout")):
                with self.assertRaises(TimeoutError):
                    face_fix.run_face_fix(source, "j", root, "http://comfy", MagicMock(), restart)
            restart.assert_called_once()
            self.assertFalse(list((root / "input/facefix").iterdir()))

    def test_invalid_video_is_not_published(self):
        base = {"video": {"width": 704, "height": 1280, "nb_read_frames": "73", "avg_frame_rate": "24/1", "duration": "3.041667", "start_time": "0"}}
        changed = {"video": {**base["video"], "nb_read_frames": "72"}}
        with self.assertRaises(ValueError):
            face_fix._same_video(base, changed)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe ausentes")
    def test_corrected_video_remux_and_last_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "original.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=24",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "1",
                            "-c:v", "mpeg4", "-c:a", "aac", str(source)], check=True)
            posted = {}
            def post(url, *, json, timeout):
                posted.update(json["prompt"])
                result = MagicMock()
                result.json.return_value = {"prompt_id": "fix"}
                return result
            def wait(prompt_id):
                self.assertEqual(prompt_id, "fix")
                prefix = posted["26"]["inputs"]["filename_prefix"]
                output = root / "output" / (prefix + "_00001.mp4")
                output.parent.mkdir(parents=True)
                shutil.copyfile(source, output)
                return {"outputs": {"26": {"images": [{"filename": output.name,
                    "subfolder": str(output.parent.relative_to(root / 'output')), "type": "output"}]}}}
            with patch.object(face_fix, "TEMPLATE", TEMPLATE), patch.object(face_fix.requests, "post", side_effect=post):
                video, frame = face_fix.run_face_fix(source, "j", root, "http://comfy", wait, MagicMock())
            self.assertTrue(video.is_file())
            self.assertTrue(frame.is_file())
            face_fix._same_video(face_fix._probe(source), face_fix._probe(video))
            self.assertEqual(json.loads(TEMPLATE.read_text())["1"]["inputs"]["file"], "facefix_teste.mp4")

    def test_disabled_and_failed_use_original_and_same_output_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workflow_file = root / "workflow.json"
            workflow_file.write_text("{}")
            response = MagicMock(ok=True)
            response.json.return_value = {"prompt_id": "generation"}
            original, frame = root / "original.mp4", root / "original.png"
            generated = {"350": {"inputs": {"lora_name": "glauberavatar.safetensors"}},
                         "317": {"inputs": {"unet_name": "ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf"}}}
            results = []
            with patch.object(handler, "COMFYUI_HOME", root), patch.object(handler, "WORKFLOW_PATH", workflow_file), \
                    patch.object(handler, "_ensure_comfyui"), patch.object(handler, "_download"), \
                    patch.object(handler, "build_job_workflow", return_value=generated), \
                    patch.object(handler.requests, "post", return_value=response) as post, \
                    patch.object(handler, "_wait_for_history"), patch.object(handler, "_newest_file", side_effect=[original, frame] * 2), \
                    patch.object(handler, "_s3_client"), patch.object(handler, "_upload_result", side_effect=lambda client, path, key: str(path)), \
                    patch.object(handler, "run_face_fix", side_effect=RuntimeError("no face")) as fix, \
                    patch.object(handler.tracker, "start"), patch.object(handler.tracker, "set_phase"), \
                    patch.object(handler.tracker, "attach_comfy"), patch.object(handler.tracker, "finish"):
                for enabled in (False, True):
                    values = handler.validate_input({**BASE, "face_fix": {"enabled": enabled}})
                    results.append(handler.run_job(values, "j"))
                self.assertEqual(post.call_count, 2)
                fix.assert_called_once()
            self.assertEqual(results[0].keys(), results[1].keys())
            self.assertEqual(results[0]["parameters"], results[1]["parameters"])
            self.assertEqual(results[1]["video_url"], str(original))
            self.assertEqual(results[1]["last_frame_url"], str(frame))


if __name__ == "__main__":
    unittest.main()
