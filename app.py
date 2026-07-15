import os
import json
import uuid
import shutil
import tempfile
import subprocess
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError


app = FastAPI(title="Auto Cut Upload API")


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

        normalized.append({
            "start": round(start, 3),
            "end": round(end, 3)
        })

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

        out.append({
            "start": by_index[start_idx].start,
            "end": by_index[end_idx].end
        })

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
    has_audio = ffprobe_has_audio(source_video)
    filter_complex = build_filter_complex(segments, has_audio=has_audio)

    cmd = [
        "ffmpeg",
        "-y",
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

    cmd += ["-movflags", "+faststart", output_video]

    r = subprocess.run(cmd, capture_output=True, text=True)

    if r.returncode != 0:
        raise RuntimeError(r.stderr)

    return {
        "stdout": r.stdout,
        "stderr": r.stderr
    }


def parse_cut_request(edit_json_str: str) -> CutRequest:
    try:
        raw = json.loads(edit_json_str)
        return CutRequest(**raw)
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(status_code=400, detail=f"edit_json 파싱 오류: {e}")


def parse_cut_from_transcript_request(edit_json_str: str) -> CutFromTranscriptRequest:
    try:
        raw = json.loads(edit_json_str)
        return CutFromTranscriptRequest(**raw)
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(status_code=400, detail=f"edit_json 파싱 오류: {e}")


# -----------------------------
# Routes
# -----------------------------
@app.get("/health")
def health():
    return {"ok": True}


@app.post("/cut-video/upload")
async def cut_video_upload(
    video: UploadFile = File(...),
    edit_json: str = Form(...)
):
    """
    multipart/form-data
    - video: 바이너리 영상 파일
    - edit_json: 편집 정보 JSON 문자열
    """
    req = parse_cut_request(edit_json)

    tmp_dir = tempfile.mkdtemp(prefix="autocut_")
    ext = os.path.splitext(video.filename or "input.mp4")[1] or ".mp4"
    input_path = os.path.join(tmp_dir, f"input{ext}")
    output_path = os.path.join(tmp_dir, "output.mp4")

    try:
        save_upload_file(video, input_path)

        duration = ffprobe_duration(input_path)

        raw_segments = [{"start": s.start, "end": s.end} for s in req.segments]
        final_segments = normalize_segments(
            raw_segments,
            duration,
            pad_start=req.pad_start,
            pad_end=req.pad_end,
            merge_gap=req.merge_gap
        )

        if not final_segments:
            raise HTTPException(status_code=400, detail="유효한 편집 구간이 없습니다.")

        run_ffmpeg_edit(
            source_video=input_path,
            output_video=output_path,
            segments=final_segments,
            use_videotoolbox=req.use_videotoolbox,
            crf=req.crf,
            preset=req.preset
        )

        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename="output.mp4"
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cut-video/upload-from-transcript")
async def cut_video_upload_from_transcript(
    video: UploadFile = File(...),
    edit_json: str = Form(...)
):
    """
    multipart/form-data
    - video: 바이너리 영상 파일
    - edit_json: transcript_segments + ranges 포함 JSON 문자열
    """
    req = parse_cut_from_transcript_request(edit_json)

    tmp_dir = tempfile.mkdtemp(prefix="autocut_")
    ext = os.path.splitext(video.filename or "input.mp4")[1] or ".mp4"
    input_path = os.path.join(tmp_dir, f"input{ext}")
    output_path = os.path.join(tmp_dir, "output.mp4")

    try:
        save_upload_file(video, input_path)

        duration = ffprobe_duration(input_path)

        raw_segments = build_segments_from_ranges(req.transcript_segments, req.ranges)
        final_segments = normalize_segments(
            raw_segments,
            duration,
            pad_start=req.pad_start,
            pad_end=req.pad_end,
            merge_gap=req.merge_gap
        )

        if not final_segments:
            raise HTTPException(status_code=400, detail="유효한 편집 구간이 없습니다.")

        run_ffmpeg_edit(
            source_video=input_path,
            output_video=output_path,
            segments=final_segments,
            use_videotoolbox=req.use_videotoolbox,
            crf=req.crf,
            preset=req.preset
        )

        return FileResponse(
            output_path,
            media_type="video/mp4",
            filename="output.mp4"
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
