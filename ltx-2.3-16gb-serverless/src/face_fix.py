"""Optional Face Fix stage; never changes the public job result schema."""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable
from uuid import uuid4

import requests

LOG = logging.getLogger("ltx23-16gb-serverless.face_fix")
TEMPLATE = Path(os.environ.get("FACE_FIX_WORKFLOW_PATH", "/opt/defaults/workflows/facefix_ltx23_api_v2.json"))
COMMAND_TIMEOUT = int(os.environ.get("FACE_FIX_MEDIA_TIMEOUT_SECONDS", "600"))


def job_directory(job_id: str) -> str:
    return hashlib.sha256(job_id.encode("utf-8")).hexdigest()


def _probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, timeout=COMMAND_TIMEOUT,
    )
    data = json.loads(result.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if not video or not audio or not video.get("nb_read_frames"):
        raise ValueError("vídeo sem áudio ou sem contagem de frames verificável")
    return {"video": video, "audio": audio, "format": data["format"]}


def _same_video(source: dict[str, Any], candidate: dict[str, Any]) -> None:
    a, b = source["video"], candidate["video"]
    for key in ("width", "height", "nb_read_frames"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Face Fix alterou {key}")
    rate = Fraction(a["avg_frame_rate"])
    if rate <= 0 or rate != Fraction(b["avg_frame_rate"]):
        raise ValueError("Face Fix alterou FPS")
    tolerance = max(0.01, float(1 / rate))
    for key in ("duration", "start_time"):
        if key not in a or key not in b or abs(float(a[key]) - float(b[key])) > tolerance:
            raise ValueError(f"Face Fix alterou {key} do vídeo")


def _output_file(history: dict[str, Any], root: Path, token: str) -> Path:
    node = history.get("outputs", {}).get("26", {})
    entries = [item for group in node.values() if isinstance(group, list) for item in group
               if isinstance(item, dict) and item.get("type") == "output"]
    expected = (root / "output" / "facefix" / "jobs" / token).resolve()
    paths = []
    for entry in entries:
        path = (root / "output" / entry.get("subfolder", "") / entry.get("filename", "")).resolve()
        if path.parent == expected and path.suffix.lower() == ".mp4" and path.is_file():
            paths.append(path)
    if len(paths) != 1:
        raise ValueError("saída Face Fix ausente ou ambígua no histórico do prompt")
    return paths[0]


def run_face_fix(video: Path, job_id: str, root: Path, url: str,
                 wait: Callable[[str], dict[str, Any]], restart: Callable[[str], None]) -> tuple[Path, Path]:
    start = time.monotonic()
    token = uuid4().hex
    work = root / "input" / "facefix" / token
    staged = root / "input" / f"facefix_{token}.mp4"
    output = root / "output" / "facefix" / "jobs" / token
    anchors = root / "output" / "face_fix_standalone"
    before = set(anchors.iterdir()) if anchors.is_dir() else set()
    submitted = False
    try:
        source = _probe(video)
        work.mkdir(parents=True)
        # LoadVideo's combo lists only files directly in the input directory.
        shutil.copyfile(video, staged)
        template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        workflow = copy.deepcopy(template)
        workflow["1"]["inputs"]["file"] = staged.name
        workflow["26"]["inputs"]["filename_prefix"] = f"facefix/jobs/{token}/corrected"
        submitted = True  # even a network timeout could have queued the prompt
        response = requests.post(f"{url}/prompt", json={"prompt": workflow, "client_id": token}, timeout=60)
        response.raise_for_status()
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            raise ValueError("Face Fix não retornou prompt_id")
        history = wait(prompt_id)
        submitted = False
        corrected = _output_file(history, root, token)
        _same_video(source, _probe(corrected))
        # Copy the original audio stream, never the audio produced by the model.
        final = work / "final.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(corrected), "-i", str(video),
                        "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(final)],
                       check=True, capture_output=True, timeout=COMMAND_TIMEOUT)
        final_info = _probe(final)
        _same_video(source, final_info)
        for key in ("duration", "start_time"):
            if (key not in source["audio"] or key not in final_info["audio"] or
                    abs(float(source["audio"][key]) - float(final_info["audio"][key])) > 0.01):
                raise ValueError(f"Face Fix alterou {key} do áudio")
        frame = work / "last_frame.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-1", "-i", str(final),
                        "-update", "1", str(frame)], check=True, capture_output=True, timeout=COMMAND_TIMEOUT)
        if not frame.is_file() or not frame.stat().st_size:
            raise ValueError("último frame corrigido ausente")
        # Move validated artifacts into the job's existing cleanup tree.
        target = root / "output" / "facefix" / "jobs" / job_directory(job_id)
        target.mkdir(parents=True, exist_ok=True)
        final_target, frame_target = target / "final.mp4", target / "last_frame.png"
        os.replace(final, final_target)
        os.replace(frame, frame_target)
        LOG.info("face_fix job=%s status=applied workflow=v2 seconds=%.2f", job_id, time.monotonic() - start)
        return final_target, frame_target
    except Exception:
        if submitted:
            # The single worker must not release its GPU while a lost prompt runs.
            restart("cancelando prompt Face Fix após falha ou timeout")
        raise
    finally:
        staged.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(output, ignore_errors=True)
        if anchors.is_dir():
            for path in set(anchors.iterdir()) - before:
                if path.is_dir() and path.name.startswith("standalone_"):
                    shutil.rmtree(path, ignore_errors=True)
