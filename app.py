import os
import json
import shutil
import tempfile
import asyncio
import subprocess
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask


app = FastAPI(title="Auto Cut Upload API")

# 무거운 ffmpeg 작업 동시 실행 제한 (한 번에 하나)
ffmpeg_semaphore = asyncio.Semaphore(1)


# -----------------------------
# Models
# -----------------------------
class Segment(BaseModel):
    start: float = Field(..., ge=0)
    end: float = Field(..., gt=0)


class CutRequest(BaseModel):
    segments: List[Segment]
    pad_start: float = 0.0
    pad_end: float = 0.0
    merge_gap: float = 0.0
    use_videotoolbox: bool = False
    crf: int = 18
    preset: str = "medium"


class TranscriptWord(BaseModel):
    index: int
    start: float
    end: float
    text: str


class CutFromTranscriptRequest(BaseModel):
    transcript_segments: List[TranscriptWord]
    ranges: List[List[int]]
    pad_start: float = 0.0
    pad_end: float = 0.0
    merge_gap: float = 0.0
    use_videotoolbox: bool = False
    crf: int = 18
    preset: str = "medium"


# -----------------------------
# Utils
# -----------------------------
def ffprobe_has_audio(input_path: str) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        input_path
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and "audio" in r.stdout.lower()


def ffprobe_duration(input_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        input_path
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def save_upload_file(upload: UploadFile, dst_path: str):
    with open(dst_path, "wb") as f:
        shutil.copyfileobj(upload.file, f)


def normalize_segments(segments, video_duration, pad_start=0.0, pad_end=0.0, merge_gap=0.0):
    normalized = []
    for seg in segments:
        start = max(0.0, float(seg["start"]) - pad_start)
        end = min(video_duration, float(seg["end"]) + pad_end)
        if end <= start:
            continue
        normalized.append({"start": round(start, 3), "end": round(end, 3)})

    normalized.sort(key=lambda x: x["start"])
    if not normalized:
        return []

    merged = [normalized[0]]
    for seg in normalized[1:]:
        prev = merged[-1]
        if seg["start"] <= prev["end"] + merge_gap:
            prev["end"] = max(prev["end"], seg["end"])
        else:
            merged.append(seg)

    for seg in merged:
        seg["start"] = round(seg["start"], 3)
        seg["end"] = round(seg["end"], 3)
    return merged


def build_segments_from_ranges(transcript_segments: List[TranscriptWord], ranges: List[List[int]]):
    by_index = {item.index: item for item in transcript_segments}
    out = []
    for pair in ranges:
        if len(pair) != 2:
            raise ValueError(f"잘못된 range 형식: {pair}")
        start_idx, end_idx = pair
        if start_idx not in by_index or end_idx not in by_index:
            raise ValueError(f"존재하지 않는 index 범위: {pair}")
        if end_idx < start_idx:
            raise ValueError(f"end_idx < start_idx: {pair}")
        out.append({"start": by_index[start_idx].start, "end": by_index[end_idx].end})
    return out


def build_filter_complex(segments, has_audio=True):
    parts = []
    for i, seg in enumerate(segments):
        s = seg["start"]
        e = seg["end"]
        parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[v{i}]")
        if has_audio:
            parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")

    if has_audio:
        concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(len(segments)))
        parts.append(f"{concat_inputs}concat=n={len(segments)}:v=1:a=1[vout][aout]")
    else:
        concat_inputs = "".join(f"[v{i}]" for i in range(len(segments)))
        parts.append(f"{concat_inputs}concat=n={len(segments)}:v=1:a=0[vout]")
    return ";".join(parts)


def run_ffmpeg_edit(source_video, output_video, segments, use_videotoolbox=False, crf=18, preset="medium"):
    """블로킹 함수 (executor 스레드에서 실행됨). 진행률을 콘솔에 출력."""
    has_audio = ffprobe_has_audio(source_video)
    filter_complex = build_filter_complex(segments, has_audio=has_audio)

    total_out = sum(seg["end"] - seg["start"] for seg in segments)

    cmd = [
        "ffmpeg", "-y",
        "-i", source_video,
        "-filter_complex", filter_complex,
        "-map", "[vout]"
    ]
    if has_audio:
        cmd += ["-map", "[aout]"]

    if use_videotoolbox:
        cmd += ["-c:v", "h264_videotoolbox", "-b:v", "8M"]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", preset]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]

    cmd += ["-movflags", "+faststart", "-progress", "pipe:1", "-nostats", output_video]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1
    )

    for line in proc.stdout:
        line = line.strip()
        if line.startswith("out_time_ms="):
            try:
                cur_sec = int(line.split("=", 1)[1]) / 1_000_000
                pct = min(100.0, (cur_sec / total_out) * 100) if total_out > 0 else 0
                print(f"[ffmpeg] {pct:6.2f}%  ({cur_sec:.1f}s / {total_out:.1f}s)", flush=True)
            except ValueError:
                pass
        elif line == "progress=end":
            print("[ffmpeg] 100.00%  완료", flush=True)

    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 실패 (returncode={proc.returncode})")


def parse_request(edit_json_str: str, model):
    try:
        raw = json.loads(edit_json_str)
        if isinstance(raw, list):   # n8n이 배열로 감싸 보내도 처리
            raw = raw[0]
        return model(**raw)
    except (json.JSONDecodeError, ValidationError, IndexError, TypeError) as e:
        raise HTTPException(status_code=400, detail=f"edit_json 파싱 오류: {e}")


# -----------------------------
# Routes
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/cut-video/upload")
async def cut_video_upload(video: UploadFile = File(...), edit_json: str = Form(...)):
    req = parse_request(edit_json, CutRequest)

    tmp_dir = tempfile.mkdtemp(prefix="autocut_")
    ext = os.path.splitext(video.filename or "input.mp4")[1] or ".mp4"
    input_path = os.path.join(tmp_dir, f"input{ext}")
    output_path = os.path.join(tmp_dir, "output.mp4")

    try:
        save_upload_file(video, input_path)
        duration = ffprobe_duration(input_path)

        raw_segments = [{"start": s.start, "end": s.end} for s in req.segments]
        final_segments = normalize_segments(
            raw_segments, duration,
            pad_start=req.pad_start, pad_end=req.pad_end, merge_gap=req.merge_gap
        )
        if not final_segments:
            raise HTTPException(status_code=400, detail="유효한 편집 구간이 없습니다.")

        async with ffmpeg_semaphore:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: run_ffmpeg_edit(
                    input_path, output_path, final_segments,
                    req.use_videotoolbox, req.crf, req.preset
                )
            )

        return FileResponse(
            output_path, media_type="video/mp4", filename="output.mp4",
            background=BackgroundTask(shutil.rmtree, tmp_dir, ignore_errors=True)
        )

    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cut-video/upload-from-transcript")
async def cut_video_upload_from_transcript(video: UploadFile = File(...), edit_json: str = Form(...)):
    req = parse_request(edit_json, CutFromTranscriptRequest)

    tmp_dir = tempfile.mkdtemp(prefix="autocut_")
    ext = os.path.splitext(video.filename or "input.mp4")[1] or ".mp4"
    input_path = os.path.join(tmp_dir, f"input{ext}")
    output_path = os.path.join(tmp_dir, "output.mp4")

    try:
        save_upload_file(video, input_path)
        duration = ffprobe_duration(input_path)

        raw_segments = build_segments_from_ranges(req.transcript_segments, req.ranges)
        final_segments = normalize_segments(
            raw_segments, duration,
            pad_start=req.pad_start, pad_end=req.pad_end, merge_gap=req.merge_gap
        )
        if not final_segments:
            raise HTTPException(status_code=400, detail="유효한 편집 구간이 없습니다.")

        async with ffmpeg_semaphore:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: run_ffmpeg_edit(
                    input_path, output_path, final_segments,
                    req.use_videotoolbox, req.crf, req.preset
                )
            )

        return FileResponse(
            output_path, media_type="video/mp4", filename="output.mp4",
            background=BackgroundTask(shutil.rmtree, tmp_dir, ignore_errors=True)
        )

    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))
