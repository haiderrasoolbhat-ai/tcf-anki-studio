from __future__ import annotations

import asyncio
import html
import io
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import edge_tts
import genanki
import streamlit as st
from google import genai
from google.genai import types

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "coach_history.sqlite3"
DEFAULT_MODEL = "gemini-3.5-flash"
MAX_UPLOAD_MB = 200
CHUNK_SECONDS = 10 * 60       # 10-minute audio segments
CHUNK_DELAY_SECONDS = 3.2     # spaces generation calls below 20 RPM
MAX_CHUNKS = 36               # maximum 6 hours of media
MAX_MEDIA_DURATION_SECONDS = MAX_CHUNKS * CHUNK_SECONDS
SUPPORTED_AUDIO = {"mp3", "wav", "m4a", "aac", "ogg", "flac", "webm", "mp4"}
SUPPORTED_VIDEO = {"mp4", "mov", "mpeg", "mpg", "webm", "avi", "wmv", "3gpp"}

st.set_page_config(page_title="French AI Speaking Coach", page_icon="🎙️", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 1.6rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 12px; border-radius: 12px;}
.coach-card {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:18px; margin:8px 0;}
.small-muted {color: #888; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

# ---------- Storage ----------
def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        source_name TEXT NOT NULL,
        model TEXT NOT NULL,
        cefr TEXT,
        transcription TEXT,
        corrected_text TEXT,
        analysis_json TEXT NOT NULL
    )""")
    conn.commit()
    return conn


def save_session(source_name: str, model: str, result: dict[str, Any]):
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO sessions(created_at,source_name,model,cefr,transcription,corrected_text,analysis_json) VALUES(?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), source_name, model,
             result.get("estimated_cefr", ""), result.get("transcription", ""),
             result.get("corrected_version", ""), json.dumps(result, ensure_ascii=False)),
        )


def load_history(limit: int = 50):
    with db_connect() as conn:
        return conn.execute(
            "SELECT id,created_at,source_name,model,cefr,transcription,corrected_text,analysis_json FROM sessions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


# ---------- Helpers ----------
def get_mime_type(filename: str, supplied: str | None = None) -> str:
    if supplied and supplied != "application/octet-stream":
        return supplied
    suffix = Path(filename).suffix.lower()
    known = {
        ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
        ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac",
        ".webm": "video/webm", ".mp4": "video/mp4", ".mov": "video/quicktime",
        ".mpeg": "video/mpeg", ".mpg": "video/mpeg", ".avi": "video/x-msvideo",
        ".wmv": "video/x-ms-wmv", ".3gp": "video/3gpp",
    }
    return known.get(suffix, mimetypes.guess_type(filename)[0] or "application/octet-stream")


def extract_json(text: str) -> dict[str, Any]:
    """Parse JSON even if the model wraps it in a Markdown code fence."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            raise ValueError("The AI returned text instead of the required JSON. Try again or use another model.")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("The AI response was not a JSON object.")
    parsed.setdefault("transcription", "")
    parsed.setdefault("estimated_cefr", "Not enough information")
    parsed.setdefault("overall_feedback", "")
    parsed.setdefault("corrected_version", "")
    parsed.setdefault("natural_version", "")
    parsed.setdefault("strengths", [])
    parsed.setdefault("errors", [])
    parsed.setdefault("pronunciation_notes", [])
    parsed.setdefault("vocabulary_upgrades", [])
    parsed.setdefault("flashcards", [])
    return parsed


def build_prompt(task: str, target_level: str, context: str, include_visuals: bool) -> str:
    return f"""You are a rigorous but encouraging French-language teacher and TCF Canada oral-expression examiner.
The student's target level is {target_level}. Analyse the attached recording. The media may be audio or video.

IMPORTANT RULES:
- Transcribe only what the student actually says. Never silently repair the transcription.
- Do not invent speech, errors, pronunciation problems, or timestamps.
- Distinguish genuine errors from acceptable regional or informal French.
- Evaluate the student's French, not the quality of the recording.
- If a sound cannot be judged reliably, say that pronunciation cannot be assessed from this clip.
- If video visuals are available, use them only to understand context; judge spoken French from the audio. Visual details are optional: {include_visuals}.
- Do not claim exact phoneme-level pronunciation analysis unless the recording supports it.
- If the student gives a very short answer, clearly state that the CEFR estimate is low-confidence.
- Produce flashcards from recurring/useful mistakes, not from every harmless stylistic difference.

Question/task (if supplied): {task or 'No task supplied'}
Additional context: {context or 'None'}

Return ONLY valid JSON using this exact structure:
{{
  "transcription": "verbatim French transcription",
  "estimated_cefr": "A1/A2/B1/B2/C1/C2 or Not enough information, with low-confidence noted if appropriate",
  "overall_feedback": "short overall assessment in clear English",
  "strengths": ["specific strength"],
  "errors": [
    {{"original": "exact words spoken", "correction": "correct French", "category": "Grammar/Conjugation/Gender/Preposition/Vocabulary/Word order/Pronunciation/Register", "explanation": "why it is wrong and the rule", "better_expression": "more natural alternative or empty string", "severity": "minor/moderate/major"}}
  ],
  "corrected_version": "complete corrected version preserving the student's intended meaning and level",
  "natural_version": "a more natural, fluent version suitable for the target level",
  "pronunciation_notes": [{{"item": "word or sound", "feedback": "what can reliably be heard", "practice_tip": "specific exercise"}}],
  "vocabulary_upgrades": [{{"basic": "word or phrase", "upgrade": "better expression", "example": "French example sentence", "meaning": "English meaning"}}],
  "flashcards": [{{"front": "question or prompt", "back": "answer and short explanation", "tag": "grammar/vocabulary/phrase/pronunciation"}}]
}}

Be specific and pedagogical. Explain each meaningful error in English, while keeping examples and corrections in French."""


def _get_ffmpeg_executable() -> str:
    """Find FFmpeg from imageio-ffmpeg (recommended) or system PATH."""
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    raise RuntimeError(
        "FFmpeg is not installed. Add 'imageio-ffmpeg>=0.5.1' to requirements.txt "
        "and redeploy, or install FFmpeg on your server."
    )


def probe_media_duration(media_path: str) -> float:
    """Read media duration from FFmpeg metadata without decoding the whole file."""
    ffmpeg = _get_ffmpeg_executable()
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", media_path],
        capture_output=True, text=True, timeout=90,
    )
    metadata = (completed.stderr or "") + (completed.stdout or "")
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", metadata)
    if not match:
        raise RuntimeError(
            "Could not read the media duration. The file may be damaged or unsupported. "
            "Try MP4, MP3, WAV or M4A."
        )
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def split_media_into_audio_chunks(
    media_bytes: bytes,
    filename: str,
    chunk_seconds: int = CHUNK_SECONDS,
) -> tuple[str, list[Path], float]:
    """Extract mono 16-kHz audio and split it into manageable MP3 segments."""
    temp_dir = tempfile.mkdtemp(prefix="french_coach_")
    source_path = os.path.join(temp_dir, Path(filename).name or "upload.bin")
    ffmpeg = _get_ffmpeg_executable()

    try:
        with open(source_path, "wb") as f:
            f.write(media_bytes)

        duration = probe_media_duration(source_path)
        if duration <= 0:
            raise RuntimeError("The uploaded recording appears to be empty.")
        if duration > MAX_MEDIA_DURATION_SECONDS:
            raise RuntimeError(
                f"This recording is {duration / 3600:.1f} hours long. "
                f"The current app limit is {MAX_CHUNKS} ten-minute chunks "
                f"({MAX_MEDIA_DURATION_SECONDS / 3600:.0f} hours)."
            )

        output_pattern = os.path.join(temp_dir, "audio_chunk_%03d.mp3")
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", source_path,
            "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", "16000",
            "-c:a", "libmp3lame", "-b:a", "64k",
            "-f", "segment", "-segment_time", str(chunk_seconds),
            "-reset_timestamps", "1", output_pattern,
        ]
        try:
            subprocess.run(
                command, check=True, capture_output=True, text=True,
                timeout=max(600, int(duration * 2)),
            )
        except subprocess.CalledProcessError as exc:
            details = (exc.stderr or str(exc))[-1800:]
            if "Stream map" in details or "matches no streams" in details:
                raise RuntimeError("No audio track was found in this file.") from exc
            raise RuntimeError(f"FFmpeg could not extract the audio: {details}") from exc

        chunks = sorted(Path(temp_dir).glob("audio_chunk_*.mp3"))
        if not chunks:
            raise RuntimeError(
                "No audio chunks were created. Check that the file contains an audio track."
            )
        if len(chunks) > MAX_CHUNKS:
            raise RuntimeError(f"The recording produced too many chunks ({len(chunks)}).")
        return temp_dir, chunks, duration
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _generate_json_with_retry(client, model: str, prompt: str, media_part, attempts: int = 4):
    """Retry transient Gemini quota/server errors with exponential backoff."""
    last_error = None
    for attempt in range(attempts):
        try:
            return client.models.generate_content(
                model=model,
                contents=[prompt, media_part],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                ),
            )
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            retryable = any(token in message for token in (
                "429", "resource_exhausted", "rate limit", "too many requests",
                "500", "502", "503", "504", "internal", "temporarily unavailable",
                "timeout", "deadline exceeded",
            ))
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(min(30, 2 ** (attempt + 1)))
    raise last_error


def analyse_media(api_key: str, model: str, media_bytes: bytes, filename: str,
                  mime_type: str, prompt: str) -> dict[str, Any]:
    """
    Analyse media with Gemini.

    Small audio segments are sent inline instead of being uploaded to the
    Gemini Files API. This avoids FileService.CreateFile authentication
    failures and is ideal for the 10-minute MP3 chunks used by this app.
    Larger media uses the Files API because inline requests have size limits.
    """
    client = genai.Client(api_key=api_key)
    remote_file = None
    temp_path = None

    # Gemini inline media requests are limited in size. Keep a safety margin.
    use_inline = (
        mime_type.startswith("audio/")
        and len(media_bytes) <= 18 * 1024 * 1024
    )

    try:
        if use_inline:
            media_part = types.Part.from_bytes(
                data=media_bytes,
                mime_type=mime_type,
            )
        else:
            suffix = Path(filename).suffix or ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(media_bytes)
                temp_path = tmp.name

            remote_file = client.files.upload(
                file=temp_path,
                config={"mime_type": mime_type},
            )

            deadline = time.time() + 300
            while getattr(getattr(remote_file, "state", None), "name", "") == "PROCESSING":
                if time.time() > deadline:
                    raise TimeoutError(
                        "Gemini is still processing this media after 5 minutes. "
                        "Try again later."
                    )
                time.sleep(2)
                remote_file = client.files.get(name=remote_file.name)

            state = getattr(getattr(remote_file, "state", None), "name", "")
            if state and state not in {"ACTIVE", "SUCCEEDED"}:
                raise RuntimeError(
                    f"Gemini media processing failed (state: {state}). "
                    "Try converting the source file to MP3, WAV or MP4."
                )

            media_part = types.Part.from_uri(
                file_uri=remote_file.uri,
                mime_type=mime_type,
            )

        response = _generate_json_with_retry(client, model, prompt, media_part)
        if not response.text:
            raise RuntimeError(
                "Gemini returned an empty response. Check model access and try again."
            )
        return extract_json(response.text)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if remote_file is not None:
            try:
                client.files.delete(name=remote_file.name)
            except Exception:
                pass


def _format_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _deduplicate_dicts(items: list[Any], keys: tuple[str, ...]) -> list[Any]:
    seen: set[tuple[str, ...]] = set()
    output: list[Any] = []
    for item in items:
        if not isinstance(item, dict):
            if item not in output:
                output.append(item)
            continue
        marker = tuple(str(item.get(key, "")).strip().casefold() for key in keys)
        if marker not in seen:
            seen.add(marker)
            output.append(item)
    return output


def merge_chunk_results(chunk_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-chunk feedback into the app's existing report schema."""
    merged: dict[str, Any] = {
        "transcription": "", "estimated_cefr": "Not enough information",
        "overall_feedback": "", "strengths": [], "errors": [],
        "corrected_version": "", "natural_version": "",
        "pronunciation_notes": [], "vocabulary_upgrades": [], "flashcards": [],
        "processing_mode": "Audio extracted and analysed in sequential chunks",
        "chunk_count": len(chunk_results),
    }
    transcript_parts, corrected_parts, natural_parts, feedback_parts = [], [], [], []
    levels: list[str] = []

    for index, item in enumerate(chunk_results):
        start = index * CHUNK_SECONDS
        end = start + CHUNK_SECONDS
        marker = f"[{_format_clock(start)}–{_format_clock(end)}]"
        if item.get("transcription"):
            transcript_parts.append(f"{marker}\n{item['transcription']}")
        if item.get("corrected_version"):
            corrected_parts.append(f"{marker}\n{item['corrected_version']}")
        if item.get("natural_version"):
            natural_parts.append(f"{marker}\n{item['natural_version']}")
        if item.get("overall_feedback"):
            feedback_parts.append(f"**Segment {index + 1}:** {item['overall_feedback']}")
        level = str(item.get("estimated_cefr", "")).strip().upper()
        if level in {"A1", "A2", "B1", "B2", "C1", "C2"}:
            levels.append(level)
        for key in ("strengths", "errors", "pronunciation_notes", "vocabulary_upgrades", "flashcards"):
            value = item.get(key, []) or []
            if isinstance(value, list):
                merged[key].extend(value)

    merged["transcription"] = "\n\n".join(transcript_parts)
    merged["corrected_version"] = "\n\n".join(corrected_parts)
    merged["natural_version"] = "\n\n".join(natural_parts)
    merged["overall_feedback"] = "\n\n".join(feedback_parts)
    merged["strengths"] = _deduplicate_dicts(merged["strengths"], ("item", "strength", "description"))
    merged["errors"] = _deduplicate_dicts(merged["errors"], ("original", "correction", "category"))
    merged["pronunciation_notes"] = _deduplicate_dicts(merged["pronunciation_notes"], ("item", "feedback"))
    merged["vocabulary_upgrades"] = _deduplicate_dicts(merged["vocabulary_upgrades"], ("basic", "upgrade"))
    merged["flashcards"] = _deduplicate_dicts(merged["flashcards"], ("front", "back"))
    if levels:
        # Median-like middle value avoids a single outlier dominating the summary.
        order = {name: i for i, name in enumerate(("A1", "A2", "B1", "B2", "C1", "C2"))}
        sorted_levels = sorted(levels, key=lambda value: order[value])
        merged["estimated_cefr"] = sorted_levels[len(sorted_levels) // 2] + " (approximate; assessed across segments)"
    return merged


def analyse_long_media(
    api_key: str,
    model: str,
    media_bytes: bytes,
    filename: str,
    task: str,
    target_level: str,
    context: str,
    include_visuals: bool = False,
    progress_callback=None,
    status_callback=None,
) -> dict[str, Any]:
    """Process long audio/video as 10-minute audio chunks; video visuals are optional for short clips."""
    temp_dir = None
    try:
        suffix = Path(filename).suffix.lower()
        is_video = suffix in {".mp4", ".mov", ".mpeg", ".mpg", ".webm", ".avi", ".wmv", ".3gp"}

        # If the user explicitly wants visual context, send a short video as video.
        # Gemini video-with-audio limits vary by model; stay under a conservative 40-minute bound.
        if is_video and include_visuals:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".mp4") as tmp:
                tmp.write(media_bytes)
                video_path = tmp.name
            try:
                duration = probe_media_duration(video_path)
            finally:
                os.remove(video_path)
            if duration <= 40 * 60:
                if progress_callback:
                    progress_callback(0.15, "Uploading video to Gemini for visual and audio context…")
                prompt = build_prompt(task, target_level, context, True)
                return analyse_media(
                    api_key, model, media_bytes, filename,
                    get_mime_type(filename), prompt,
                )
            if status_callback:
                status_callback(
                    "This video is longer than the conservative visual-analysis limit. "
                    "The app will extract its audio and analyse the French speech in chunks."
                )

        # Fast path for short WAV recordings (especially Streamlit microphone input).
        # Read duration from the WAV header and send the original bytes inline to Gemini.
        # This avoids launching FFmpeg, probing, transcoding, and creating a temporary chunk.
        if not is_video and suffix == ".wav" and len(media_bytes) <= 18 * 1024 * 1024:
            try:
                with wave.open(io.BytesIO(media_bytes), "rb") as wav_file:
                    short_audio_duration = wav_file.getnframes() / float(wav_file.getframerate())
            except (wave.Error, EOFError, ZeroDivisionError):
                short_audio_duration = None

            if short_audio_duration is not None and 0 < short_audio_duration <= 60:
                if progress_callback:
                    progress_callback(0.15, "Sending short microphone recording directly to Gemini…")
                if status_callback:
                    status_callback(f"Analysing {short_audio_duration:.1f} seconds of audio directly; no conversion or chunking needed.")
                prompt = build_prompt(task, target_level, context, False)
                result = analyse_media(
                    api_key, model, media_bytes, filename, "audio/wav", prompt
                )
                if progress_callback:
                    progress_callback(1.0, "Analysis complete.")
                return result

        # Audio-first pipeline: works for long audio and long videos and avoids video-frame tokens.
        temp_dir, chunks, duration = split_media_into_audio_chunks(media_bytes, filename)
        total = len(chunks)
        chunk_results: list[dict[str, Any]] = []
        client_hint = (
            "Audio was extracted from a video. Ignore visual content; assess only the student's speech."
            if is_video else "Assess only the student's speech."
        )

        for index, chunk_path in enumerate(chunks):
            start_seconds = index * CHUNK_SECONDS
            end_seconds = min(duration, start_seconds + CHUNK_SECONDS)
            segment_context = (
                f"{context}\n\n{client_hint}\n"
                f"This is segment {index + 1} of {total} from a longer recording. "
                f"Its approximate original position is {_format_clock(start_seconds)} to {_format_clock(end_seconds)}. "
                "Analyse only the audio in this segment. Do not invent content from other segments. "
                "Do not assume the segment begins or ends at a sentence boundary."
            )
            prompt = build_prompt(task, target_level, segment_context, False)
            if progress_callback:
                progress_callback(index / total, f"Analysing audio segment {index + 1} of {total}…")
            if status_callback:
                status_callback(f"Processing segment {index + 1}/{total} · {_format_clock(start_seconds)}–{_format_clock(end_seconds)}")
            chunk_results.append(
                analyse_media(
                    api_key=api_key,
                    model=model,
                    media_bytes=chunk_path.read_bytes(),
                    filename=f"audio_segment_{index + 1:03d}.mp3",
                    mime_type="audio/mpeg",
                    prompt=prompt,
                )
            )
            if index < total - 1:
                time.sleep(CHUNK_DELAY_SECONDS)

        if progress_callback:
            progress_callback(1.0, "Combining segment reports…")
        return merge_chunk_results(chunk_results)
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


def speak_french(text: str, voice: str = "fr-FR-HenriNeural") -> bytes:
    if not text.strip():
        return b""
    async def _make_audio():
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            path = tmp.name
        try:
            await edge_tts.Communicate(text, voice, rate="-5%").save(path)
            return Path(path).read_bytes()
        finally:
            Path(path).unlink(missing_ok=True)
    return asyncio.run(_make_audio())


def make_anki_package(result: dict[str, Any], deck_name: str) -> bytes:
    model = genanki.Model(
        int(time.time()) % 2_000_000_000,
        "French AI Coach Basic",
        fields=[{"name": "Front"}, {"name": "Back"}, {"name": "Tag"}],
        templates=[{"name": "Card 1", "qfmt": "<div class='front'>{{Front}}</div>",
                    "afmt": "{{FrontSide}}<hr id='answer'><div>{{Back}}</div><small>{{Tag}}</small>"}],
        css=".card {font-family: Arial; font-size: 20px; text-align: left; color: #222; background: #fff;} .front {font-weight:600;}",
    )
    deck = genanki.Deck(int(time.time()) % 2_000_000_000 + 1, deck_name)
    cards: list[dict[str, str]] = []
    for item in result.get("errors", []) or []:
        if not isinstance(item, dict):
            continue
        front = item.get("original", "").strip()
        correction = item.get("correction", "").strip()
        if front and correction:
            back = f"<b>Correction:</b> {html.escape(correction)}<br><br><b>Why:</b> {html.escape(item.get('explanation',''))}"
            cards.append({"front": front, "back": back, "tag": item.get("category", "mistake")})
    for item in result.get("flashcards", []) or []:
        if isinstance(item, dict) and item.get("front") and item.get("back"):
            cards.append({"front": str(item["front"]), "back": str(item["back"]), "tag": str(item.get("tag", "French"))})
    # Deduplicate by front text.
    seen = set()
    for item in cards:
        key = item["front"].casefold()
        if key in seen:
            continue
        seen.add(key)
        deck.add_note(genanki.Note(model=model, fields=[item["front"], item["back"], item["tag"]]))
    if not seen:
        deck.add_note(genanki.Note(model=model, fields=["No significant error detected", "Review your corrected version and keep practising.", "French"] ))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".apkg") as tmp:
        path = tmp.name
    try:
        genanki.Package(deck).write_to_file(path)
        return Path(path).read_bytes()
    finally:
        Path(path).unlink(missing_ok=True)


def render_list(items: Any, empty_text: str):
    if not items:
        st.caption(empty_text)
        return
    for item in items:
        if isinstance(item, dict):
            title = item.get("item") or item.get("basic") or item.get("original") or item.get("front") or "Feedback"
            st.markdown(f"**{title}**")
            for key, value in item.items():
                if key not in {"item", "basic", "original", "front"} and value:
                    st.markdown(f"- **{key.replace('_',' ').title()}:** {value}")
        else:
            st.markdown(f"- {item}")


# ---------- Session state ----------
for key, default in {"result": None, "source_name": "", "audio_corrected": None, "audio_natural": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Configuration")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input("Gemini API key", value=secret_key, type="password", help="Prefer Streamlit Secrets for deployment. Never commit your key to GitHub.")
    model = st.text_input("Gemini model ID", value=DEFAULT_MODEL, help="If this model is unavailable to your API key, enter a model enabled in Google AI Studio.")
    target_level = st.selectbox("Target French level", ["A2", "B1", "B2", "C1", "C2"], index=2)
    voice = st.selectbox("French correction voice", ["fr-FR-HenriNeural", "fr-FR-DeniseNeural", "fr-FR-EloiseNeural"], index=0)
    st.divider()
    st.caption("API key is used only for your Gemini request. The app does not write it to the database.")

# ---------- Main interface ----------
st.title("🎙️ French AI Speaking Coach")
st.write("Speak French or upload a recording, get detailed corrections, and turn your mistakes into an Anki deck. Long recordings are split into 10-minute audio segments automatically.")

practice_tab, history_tab, setup_tab = st.tabs(["🎤 Practice", "📈 My history", "ℹ️ Setup"])

with practice_tab:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("1. Give your answer")
        task = st.text_area("Question / speaking task (optional)", placeholder="Ex: Pensez-vous que les réseaux sociaux sont bénéfiques pour les jeunes ?", height=100)
        context = st.text_input("Extra context (optional)", placeholder="Ex: TCF Canada, tâche 3; I am aiming for B2")
        include_visuals = st.checkbox("Use visual context from the video if relevant", value=False)
        st.markdown("**Record directly in your browser**")
        recording = st.audio_input("Record your French answer", key="french_recording")
        st.markdown("**Or upload an audio/video file**")
        uploaded = st.file_uploader("Audio or video", type=sorted(SUPPORTED_AUDIO | SUPPORTED_VIDEO), help="Supported examples: MP3, WAV, M4A, MP4, MOV, WEBM. Long recordings are automatically split into 10-minute audio segments.")
        selected_file = uploaded if uploaded is not None else recording
        if uploaded is not None:
            source_name = uploaded.name
            media_bytes = uploaded.getvalue()
            mime_type = get_mime_type(uploaded.name, uploaded.type)
        elif recording is not None:
            source_name = "microphone_recording.wav"
            media_bytes = recording.getvalue()
            mime_type = "audio/wav"
        else:
            source_name, media_bytes, mime_type = "", b"", ""
        if media_bytes:
            st.caption(f"Selected: {source_name} · {len(media_bytes) / (1024*1024):.1f} MB · {mime_type}")
        analyse_clicked = st.button("✨ Analyse my French", type="primary", use_container_width=True, disabled=not bool(media_bytes))

    with right:
        st.subheader("2. AI feedback")
        st.info("Your result will appear here after analysis: exact transcript, corrections, explanations, CEFR estimate and Anki cards.")
        st.caption("Tip: answer naturally for 30–120 seconds. The app assesses the speech it can actually hear; it does not guess missing words.")

    if analyse_clicked:
        if not api_key.strip():
            st.error("Add your Gemini API key in the sidebar or Streamlit Secrets.")
        elif len(media_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File is larger than the app's {MAX_UPLOAD_MB} MB upload limit. Please use a shorter or compressed clip.")
        else:
            progress = st.progress(0.0)
            progress_label = st.empty()
            status_label = st.empty()

            def update_progress(value: float, message: str):
                progress.progress(max(0.0, min(1.0, value)))
                progress_label.caption(message)

            def update_status(message: str):
                status_label.info(message)

            try:
                result = analyse_long_media(
                    api_key=api_key.strip(),
                    model=model.strip(),
                    media_bytes=media_bytes,
                    filename=source_name,
                    task=task,
                    target_level=target_level,
                    context=context,
                    include_visuals=include_visuals,
                    progress_callback=update_progress,
                    status_callback=update_status,
                )
                st.session_state.result = result
                st.session_state.source_name = source_name
                st.session_state.audio_corrected = None
                st.session_state.audio_natural = None
                save_session(source_name, model.strip(), result)
                progress.progress(1.0)
                status_label.success("All segments analysed and combined.")
                st.success("Analysis complete. Your result has been saved to local history.")
            except Exception as exc:
                error_text = str(exc)
                st.error(f"Analysis failed: {error_text}")
                if "ACCESS_TOKEN_TYPE_UNSUPPORTED" in error_text or "401" in error_text or "UNAUTHENTICATED" in error_text:
                    st.warning(
                        "Gemini authentication was rejected. Revoke any API key "
                        "you have shared publicly, create a fresh Gemini API key "
                        "in Google AI Studio, update Streamlit → Manage app → "
                        "Settings → Secrets (GEMINI_API_KEY), then reboot the app. "
                        "Do not paste the key into chat or GitHub."
                    )
                st.caption(
                    "Small audio chunks are sent inline to Gemini, avoiding the "
                    "Gemini Files upload endpoint. Check model access, API key, "
                    "quota, FFmpeg dependency and file format. If a long recording "
                    "fails, retry; completed chunks are not yet resumed automatically."
                )

    result = st.session_state.result
    if result:
        st.divider()
        st.subheader("Your speaking report")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated level", result.get("estimated_cefr") or "—")
        m2.metric("Detected errors", len(result.get("errors") or []))
        m3.metric("Anki cards", len(result.get("errors") or []) + len(result.get("flashcards") or []))
        st.markdown("### 📝 What you actually said")
        st.write(result.get("transcription") or "No transcript returned.")
        st.markdown("### 🎯 Overall feedback")
        st.write(result.get("overall_feedback") or "No overall feedback returned.")
        with st.expander("✅ What you did well", expanded=True):
            render_list(result.get("strengths"), "No specific strengths were returned.")
        st.markdown("### 🔎 Mistakes and corrections")
        errors = result.get("errors") or []
        if not errors:
            st.success("No significant errors were identified in this recording.")
        for i, err in enumerate(errors, start=1):
            if not isinstance(err, dict):
                continue
            with st.expander(f"{i}. {err.get('original','Mistake')} → {err.get('correction','Correction')}", expanded=True):
                st.markdown(f"**You said:** {err.get('original','')}")
                st.markdown(f"**Correct:** {err.get('correction','')}")
                st.markdown(f"**Category:** {err.get('category','') } · **Severity:** {err.get('severity','')}")
                st.write(err.get("explanation", ""))
                if err.get("better_expression"):
                    st.markdown(f"**More natural:** {err['better_expression']}")
        st.markdown("### ✍️ Corrected answer")
        st.write(result.get("corrected_version") or "Not available.")
        st.markdown("### 🌟 More natural French")
        st.write(result.get("natural_version") or "Not available.")
        st.markdown("### 🗣️ Pronunciation feedback")
        render_list(result.get("pronunciation_notes"), "No reliable pronunciation notes were identified.")
        st.markdown("### 📚 Vocabulary upgrades")
        render_list(result.get("vocabulary_upgrades"), "No vocabulary upgrades suggested.")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🔊 Listen to corrected answer", use_container_width=True):
                try:
                    st.session_state.audio_corrected = speak_french(result.get("corrected_version", ""), voice)
                except Exception as exc:
                    st.error(f"Text-to-speech failed: {exc}")
            if st.session_state.audio_corrected:
                st.audio(st.session_state.audio_corrected, format="audio/mp3")
        with c2:
            if st.button("🔊 Listen to natural version", use_container_width=True):
                try:
                    st.session_state.audio_natural = speak_french(result.get("natural_version", ""), voice)
                except Exception as exc:
                    st.error(f"Text-to-speech failed: {exc}")
            if st.session_state.audio_natural:
                st.audio(st.session_state.audio_natural, format="audio/mp3")
        st.caption("Voice note: this uses a French text-to-speech voice, not a clone of your own voice.")

        st.markdown("### 🧠 Your Anki deck")
        st.write("Cards are generated from detected mistakes and useful vocabulary/grammar points.")
        try:
            apkg = make_anki_package(result, f"French AI Coach - {datetime.now():%Y-%m-%d}")
            st.download_button("⬇️ Download Anki deck (.apkg)", data=apkg,
                               file_name=f"french_ai_coach_{datetime.now():%Y%m%d_%H%M}.apkg",
                               mime="application/apkg", type="primary", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not create Anki deck: {exc}")
        export_data = json.dumps(result, ensure_ascii=False, indent=2)
        st.download_button("Download analysis as JSON", data=export_data,
                           file_name="french_speaking_analysis.json", mime="application/json")

with history_tab:
    st.subheader("Previous practice sessions")
    rows = load_history()
    if not rows:
        st.info("No saved sessions yet. Complete a practice analysis to start your history.")
    else:
        st.caption("History is stored in a local SQLite database. On Streamlit Community Cloud, local files may not persist across app restarts/redeployments.")
        for row in rows:
            sid, created, source, used_model, cefr, transcript, corrected, raw = row
            with st.expander(f"{created} · {source} · {cefr or 'Level unknown'}"):
                st.markdown("**Transcript**")
                st.write(transcript or "—")
                st.markdown("**Corrected version**")
                st.write(corrected or "—")
                st.caption(f"Model: {used_model} · Session #{sid}")
                st.download_button("Download this session JSON", data=raw,
                                   file_name=f"french_session_{sid}.json", mime="application/json", key=f"history_{sid}")

with setup_tab:
    st.subheader("Long recording support")
    st.markdown("Audio and video are converted to mono 16-kHz MP3 and analysed in sequential 10-minute segments. A one-hour recording normally creates about six Gemini analysis calls. Calls are spaced out and transient quota/server errors are retried. When visual context is selected, videos up to 40 minutes are sent as video; longer videos are analysed audio-only.")
    st.info("Add `imageio-ffmpeg>=0.5.1` to your existing requirements.txt, then redeploy. This supplies FFmpeg on Streamlit Cloud for extracting and splitting audio.")
    st.subheader("Run locally")
    st.code("""python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py""", language="bash")
    st.subheader("Deploy on Streamlit Community Cloud")
    st.markdown("1. Push `app.py` and `requirements.txt` to a GitHub repository.\n2. Create a Streamlit app from that repository.\n3. Open **App settings → Secrets** and add:")
    st.code('GEMINI_API_KEY = "paste-your-key-here"', language="toml")
    st.markdown("4. Save and reboot the app. Do not commit `.streamlit/secrets.toml` or your API key to GitHub.")
    st.warning("The app uses Google Gemini for media analysis and Edge TTS for playback. TTS is a synthetic French voice, not the student's cloned voice. Local SQLite history on free Streamlit hosting is not guaranteed to survive restarts; use a hosted database for durable multi-device history.")
    st.markdown("**Gemini model access varies by Google AI Studio project.** If the default model is unavailable, change the model ID in the sidebar to one listed as available to your API key in Google AI Studio.")
