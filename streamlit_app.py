import os
import re
import csv
import io
import time
import shutil
import tempfile
import asyncio
import streamlit as st
import edge_tts
import genanki

st.set_page_config(page_title="TCF Canada — Anki Audio Studio", page_icon="🇫🇷", layout="centered")

st.title("🇫🇷 TCF Canada — Anki Audio Deck Studio")
st.markdown(
    "Upload any **CSV** or **TSV** flashcard file (2 columns: `Front`, `Back`, plus optional `Tags`). "
    "Edge-TTS audio tracks are synthesized automatically and packaged into a ready-to-share **`.apkg`** Anki file."
)

uploaded_file = st.file_uploader("Upload CSV or TSV file", type=["csv", "tsv", "txt"])

col1, col2 = st.columns(2)
with col1:
    default_name = ""
    if uploaded_file is not None:
        default_name = os.path.splitext(uploaded_file.name)[0].replace("_", " ")
    deck_name = st.text_input("Anki Deck Name", value=default_name, placeholder="e.g. TCF Canada — Tâche 3")

with col2:
    speech_rate = st.selectbox(
        "Speech Speed",
        options=["-12%", "-8%", "+0%"],
        index=1,
        format_func=lambda x: {
            "-12%": "-12% (Slow / Beginner)",
            "-8%": "-8% (Clear / Recommended)",
            "+0%": "0% (Normal Native Speed)",
        }[x],
    )

VOICE_OPTIONS = {
    "fr-FR-HenriNeural": "Henri (fr-FR-HenriNeural — French Male)",
    "fr-BE-GerardNeural": "Gérard (fr-BE-GerardNeural — French BE Male)",
    "fr-FR-DeniseNeural": "Denise (fr-FR-DeniseNeural — French Female)",
    "fr-CA-SylvieNeural": "Sylvie (fr-CA-SylvieNeural — French CA Female)",
    "fr-CA-JeanNeural": "Jean (fr-CA-JeanNeural — French CA Male)",
    "en-US-AndrewNeural": "Andrew (en-US-AndrewNeural — English US Male)",
    "en-US-JennyNeural": "Jenny (en-US-JennyNeural — English US Female)",
    "en-GB-RyanNeural": "Ryan (en-GB-RyanNeural — English UK Male)",
    "en-GB-SoniaNeural": "Sonia (en-GB-SoniaNeural — English UK Female)",
    "en-CA-LiamNeural": "Liam (en-CA-LiamNeural — English CA Male)",
    "en-CA-ClaraNeural": "Clara (en-CA-ClaraNeural — English CA Female)",
}
voice_keys = list(VOICE_OPTIONS.keys())

default_front_idx = 0  # fr-FR-HenriNeural
default_back_idx = 1   # fr-BE-GerardNeural
file_key = uploaded_file.name if uploaded_file is not None else "none"

if uploaded_file is not None:
    try:
        preview_text = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
        first_line = preview_text.splitlines()[0] if preview_text.splitlines() else ""
        delim = "\t" if uploaded_file.name.lower().endswith(".tsv") or "\t" in first_line else ","
        hdr = [h.strip().lower() for h in next(csv.reader(io.StringIO(first_line), delimiter=delim), [])]
        if len(hdr) >= 1 and (hdr[0] == "en" or any(k in hdr[0] for k in ("english", "anglais"))):
            default_front_idx = voice_keys.index("en-US-AndrewNeural")
        if len(hdr) >= 2 and (hdr[1] == "fr" or any(k in hdr[1] for k in ("french", "français", "francais"))):
            default_back_idx = voice_keys.index("fr-FR-HenriNeural")
        elif len(hdr) >= 2 and (hdr[1] == "en" or any(k in hdr[1] for k in ("english", "anglais"))):
            default_back_idx = voice_keys.index("en-US-AndrewNeural")
    except Exception:
        pass

col3, col4 = st.columns(2)
with col3:
    voice_front = st.selectbox(
        "Front Card Voice (Prompt / Question)",
        options=voice_keys,
        index=default_front_idx,
        key=f"voice_front_{file_key}",
        format_func=lambda k: VOICE_OPTIONS[k],
    )
with col4:
    voice_back = st.selectbox(
        "Back Card Voice (Answer / Model)",
        options=voice_keys,
        index=default_back_idx,
        key=f"voice_back_{file_key}",
        format_func=lambda k: VOICE_OPTIONS[k],
    )

def clean_for_tts(text: str, is_french: bool = True) -> str:
    t = text.strip()
    if is_french:
        t = re.sub(r"^(Candidat|Examinateur|Ami\(e\)|Responsable)(?:\s*\([^)]+\))?\s*:\s*", "", t, flags=re.MULTILINE)
        t = re.sub(r"\(e\)", "", t)
        t = re.sub(r"\(ne\)", "", t)
        t = re.sub(r"s'il/elle", "s'il", t)
        t = re.sub(r"il/elle", "il", t)
        t = re.sub(r"le/la", "le", t)
        t = re.sub(r"\bEx\.\s*:", "Exemple :", t)
    t = (
        t.replace(" + ", " plus ")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("…", "...")
        .replace("«", "")
        .replace("»", "")
    )
    t = re.sub(r"\s*\n+\s*", " ... ", t)
    return t.strip()

def format_html(text: str) -> str:
    return text.strip().replace("\n", "<br><br>")

def parse_cards(raw_bytes: bytes, filename: str):
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    if not lines:
        return []
    delimiter = "\t" if filename.lower().endswith(".tsv") or "\t" in lines[0] else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        return []

    header_keywords = ("front", "back", "consigne", "prompt", "question", "recto", "verso", "english", "french", "anglais", "français")
    first_row = " ".join(c.strip().lower() for c in rows[0][:2])
    start_idx = 1 if any(k in first_row for k in header_keywords) else 0

    cards = []
    for row in rows[start_idx:]:
        if len(row) >= 2 and row[0].strip() and row[1].strip():
            front = row[0].strip()
            back = row[1].strip()
            tags = row[2].strip() if len(row) >= 3 and row[2].strip() else "TCF_Canada"
            cards.append((front, back, tags))
    return cards

async def synthesize_clip(text: str, voice: str, rate: str, filepath: str, retries: int = 4):
    is_fr = voice.startswith("fr-")
    cleaned = clean_for_tts(text, is_french=is_fr)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(cleaned, voice, rate=rate)
            await communicate.save(filepath)
            if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
                return
        except Exception as e:
            last_err = e
            if attempt < retries:
                await asyncio.sleep(1.5 * attempt)
    raise RuntimeError(f"TTS failed after {retries} attempts for voice '{voice}': {last_err}")

async def build_apkg(cards, final_deck_name: str, safe_stem: str, v_front: str, v_back: str, rate: str, progress_bar):
    ts = int(time.time())
    model_id = 1607500000 + (ts % 100000)
    deck_id = 2059600000 + (ts % 100000)

    anki_model = genanki.Model(
        model_id,
        f"TCF Streamlit Model ({safe_stem})",
        fields=[
            {"name": "Front"},
            {"name": "FrontAudio"},
            {"name": "Back"},
            {"name": "BackAudio"},
            {"name": "Tags"},
        ],
        templates=[
            {
                "name": "Card 1",
                "qfmt": """
                    <div style="font-family: 'Segoe UI', Arial, sans-serif; text-align: center; padding: 24px; max-width: 720px; margin: auto;">
                        <div style="font-size: 12px; color: #6c757d; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 14px;">{{Tags}}</div>
                        <div style="font-size: 20px; font-weight: 600; color: #1f2937; line-height: 1.55; margin-bottom: 18px;">{{Front}}</div>
                        <div>{{FrontAudio}}</div>
                    </div>
                """,
                "afmt": """
                    {{FrontSide}}
                    <hr id="answer" style="border: none; border-top: 1px solid #e5e7eb; margin: 20px auto; max-width: 720px;">
                    <div style="font-family: 'Segoe UI', Arial, sans-serif; text-align: center; padding: 16px 24px; max-width: 720px; margin: auto;">
                        <div style="font-size: 21px; font-weight: 600; color: #0f62fe; line-height: 1.6; margin-bottom: 18px;">{{Back}}</div>
                        <div>{{BackAudio}}</div>
                    </div>
                """,
            }
        ],
    )

    deck = genanki.Deck(deck_id, final_deck_name)
    temp_dir = tempfile.mkdtemp(prefix="tcf_anki_")
    media_files = []

    try:
        total = len(cards)
        for idx, (front, back, tags) in enumerate(cards, start=1):
            q_file = f"{safe_stem}_{ts}_q_{idx:03d}.mp3"
            a_file = f"{safe_stem}_{ts}_a_{idx:03d}.mp3"
            q_path = os.path.join(temp_dir, q_file)
            a_path = os.path.join(temp_dir, a_file)

            await synthesize_clip(front, v_front, rate, q_path)
            await asyncio.sleep(0.35)
            await synthesize_clip(back, v_back, rate, a_path)
            await asyncio.sleep(0.35)
            media_files.extend([q_path, a_path])

            deck.add_note(genanki.Note(
                model=anki_model,
                fields=[format_html(front), f"[sound:{q_file}]", format_html(back), f"[sound:{a_file}]", tags],
                tags=tags.split(),
            ))
            progress_bar.progress(idx / total, text=f"Synthesizing audio: {idx} / {total} cards...")

        apkg_path = os.path.join(temp_dir, f"{safe_stem}_Audio.apkg")
        pkg = genanki.Package(deck)
        pkg.media_files = media_files
        pkg.write_to_file(apkg_path)

        with open(apkg_path, "rb") as f:
            apkg_bytes = f.read()

        local_dir = r"C:\AudioProject\audio_tcf_canada"
        if os.path.exists(local_dir):
            with open(os.path.join(local_dir, f"{safe_stem}_Audio.apkg"), "wb") as lf:
                lf.write(apkg_bytes)

        return apkg_bytes
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if uploaded_file is not None:
    cards = parse_cards(uploaded_file.getvalue(), uploaded_file.name)
    st.info(f"Loaded **{len(cards)} flashcards** from `{uploaded_file.name}`.")

    if len(cards) > 0 and st.button("🚀 Generate .APKG Audio Deck", type="primary", use_container_width=True):
        raw_stem = os.path.splitext(uploaded_file.name)[0]
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_") or "TCF_Deck"
        final_name = deck_name.strip() or raw_stem

        progress_bar = st.progress(0, text="Starting Edge-TTS synthesis...")
        try:
            apkg_data = asyncio.run(
                build_apkg(cards, final_name, safe_stem, voice_front, voice_back, speech_rate, progress_bar)
            )
            progress_bar.empty()
            st.success(f"✅ Generated `{safe_stem}_Audio.apkg` ({len(cards) * 2} audio tracks bundled)!")
            st.download_button(
                label=f"⬇️ Download {safe_stem}_Audio.apkg",
                data=apkg_data,
                file_name=f"{safe_stem}_Audio.apkg",
                mime="application/octet-stream",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error generating deck: {e}")
