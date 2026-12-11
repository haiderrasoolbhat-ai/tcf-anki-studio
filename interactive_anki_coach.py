# ==============================================================================
# TCF Canada — Interactive Anki Audio Flashcard Player & AI Speaking Examiner
# 1. Reads any .apkg file (or CSV/TSV) uploaded by you or your students
# 2. Plays the Front Question audio (or generates it via Edge-TTS)
# 3. Student records their spoken French answer via browser microphone
# 4. Groq Whisper transcribes their speech & AI detects mistakes against the Back answer
# 5. Speaker (Henri - fr-FR-HenriNeural) reads the correct model answer aloud
# 6. Spaced Repetition buttons (Again / Hard / Good / Easy) move to the next card
# ==============================================================================

import os
import re
import csv
import io
import html
import zipfile
import sqlite3
import tempfile
import asyncio
import streamlit as st
import edge_tts
from groq import Groq

st.set_page_config(page_title="TCF Canada — Interactive Anki Coach", page_icon="🎧", layout="centered")

# --- Styling to look like Anki ---
st.markdown("""
<style>
.anki-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 28px 24px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
    text-align: center;
    margin-bottom: 18px;
}
.anki-tag {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #64748b;
    margin-bottom: 10px;
}
.anki-front {
    font-size: 21px;
    font-weight: 600;
    color: #0f172a;
    line-height: 1.5;
}
.anki-back {
    font-size: 20px;
    font-weight: 600;
    color: #1d4ed8;
    line-height: 1.55;
    margin-top: 14px;
}
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def strip_html_and_sound(raw_field: str):
    """Extracts [sound:filename.mp3] if present and returns clean text + audio filename."""
    sound_match = re.search(r"\[sound:([^\]]+)\]", raw_field)
    sound_file = sound_match.group(1) if sound_match else None
    text = re.sub(r"\[sound:[^\]]+\]", "", raw_field)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).strip()
    return text, sound_file

def clean_for_tts(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^(Candidat|Examinateur|Ami\(e\)|Responsable)(?:\s*\([^)]+\))?\s*:\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"\(e\)", "", t)
    t = re.sub(r"\(ne\)", "", t)
    t = re.sub(r"s'il/elle", "s'il", t)
    t = re.sub(r"il/elle", "il", t)
    t = re.sub(r"le/la", "le", t)
    t = re.sub(r"\bEx\.\s*:", "Exemple :", t)
    t = t.replace(" + ", " plus ").replace("’", "'").replace("…", "...").replace("«", "").replace("»", "")
    t = re.sub(r"\s*\n+\s*", " ... ", t)
    return t.strip()

async def synthesize_henri(text: str, rate: str = "-8%") -> bytes:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()
    try:
        communicate = edge_tts.Communicate(clean_for_tts(text), "fr-FR-HenriNeural", rate=rate)
        await communicate.save(tmp.name)
        with open(tmp.name, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)

def parse_apkg(raw_bytes: bytes):
    """Unpacks an Anki .apkg archive, reads notes from SQLite, and extracts embedded MP3s."""
    tmp_dir = tempfile.mkdtemp(prefix="apkg_reader_")
    apkg_path = os.path.join(tmp_dir, "deck.apkg")
    with open(apkg_path, "wb") as f:
        f.write(raw_bytes)

    media_map = {}
    with zipfile.ZipFile(apkg_path, "r") as z:
        z.extractall(tmp_dir)
        media_json_path = os.path.join(tmp_dir, "media")
        if os.path.exists(media_json_path):
            import json
            with open(media_json_path, "r", encoding="utf-8") as mf:
                num_to_name = json.load(mf)
            for num_key, real_name in num_to_name.items():
                extracted_file = os.path.join(tmp_dir, num_key)
                if os.path.exists(extracted_file):
                    with open(extracted_file, "rb") as af:
                        media_map[real_name] = af.read()

    db_path = os.path.join(tmp_dir, "collection.anki21")
    if not os.path.exists(db_path):
        db_path = os.path.join(tmp_dir, "collection.anki2")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT flds, tags FROM notes ORDER BY id ASC")
    rows = cur.fetchall()
    conn.close()

    cards = []
    for flds_str, tags_str in rows:
        fields = flds_str.split("\x1f")
        # Handle both 2-field standard Anki notes and our 5-field Studio notes
        if len(fields) >= 4 and ("[sound:" in fields[1] or "[sound:" in fields[3]):
            front_txt, _ = strip_html_and_sound(fields[0])
            _, front_snd = strip_html_and_sound(fields[1])
            back_txt, _ = strip_html_and_sound(fields[2])
            _, back_snd = strip_html_and_sound(fields[3])
        else:
            front_txt, front_snd = strip_html_and_sound(fields[0])
            back_txt, back_snd = strip_html_and_sound(fields[1]) if len(fields) > 1 else ("", None)

        if front_txt and back_txt:
            cards.append({
                "front": front_txt,
                "back": back_txt,
                "tags": tags_str.strip() or "TCF Canada",
                "front_audio": media_map.get(front_snd),
                "back_audio": media_map.get(back_snd),
            })
    return cards

def parse_csv_tsv(raw_bytes: bytes, filename: str):
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    if not lines:
        return []
    delimiter = "\t" if filename.lower().endswith(".tsv") or "\t" in lines[0] else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    first_col = rows[0][0].strip().lower()
    start_idx = 1 if any(k in first_col for k in ("front", "consigne", "prompt", "question", "recto")) else 0
    cards = []
    for r in rows[start_idx:]:
        if len(r) >= 2 and r[0].strip() and r[1].strip():
            cards.append({
                "front": r[0].strip(),
                "back": r[1].strip(),
                "tags": r[2].strip() if len(r) >= 3 and r[2].strip() else "TCF Canada",
                "front_audio": None,
                "back_audio": None,
            })
    return cards

# --- Session State Initialization ---
if "cards" not in st.session_state:
    st.session_state.cards = []
if "queue" not in st.session_state:
    st.session_state.queue = []
if "revealed" not in st.session_state:
    st.session_state.revealed = False
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "henri_answer_audio" not in st.session_state:
    st.session_state.henri_answer_audio = None
if "deck_title" not in st.session_state:
    st.session_state.deck_title = ""

# --- Sidebar: Deck Upload & API Settings ---
with st.sidebar:
    st.header("📚 Load Anki Deck")
    uploaded_deck = st.file_uploader(
        "Upload .apkg (or .csv / .tsv)",
        type=["apkg", "csv", "tsv"],
        help="Upload any .apkg deck generated earlier or a CSV/TSV file."
    )

    if uploaded_deck is not None:
        if st.button("Load / Restart Deck", type="primary", use_container_width=True):
            raw = uploaded_deck.getvalue()
            if uploaded_deck.name.lower().endswith(".apkg"):
                parsed = parse_apkg(raw)
            else:
                parsed = parse_csv_tsv(raw, uploaded_deck.name)

            st.session_state.cards = parsed
            st.session_state.queue = list(range(len(parsed)))
            st.session_state.revealed = False
            st.session_state.analysis = None
            st.session_state.henri_answer_audio = None
            st.session_state.deck_title = os.path.splitext(uploaded_deck.name)[0].replace("_", " ")
            st.rerun()

    st.divider()
    api_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    if not api_key:
        api_key = st.text_input("Groq API Key", type="password", help="Get a free key at console.groq.com/keys")

# --- Main Study Area ---
st.title("🎧 TCF Canada — Interactive Anki Coach")

if not st.session_state.cards:
    st.info("👈 Upload any **`.apkg`** Anki deck (or `.csv`/`.tsv` file) in the left sidebar and click **Load / Restart Deck** to start practicing.")
    st.stop()

if not st.session_state.queue:
    st.success(f"🎉 Congratulations! You completed all cards in **{st.session_state.deck_title}**!")
    if st.button("🔁 Study Deck Again", type="primary"):
        st.session_state.queue = list(range(len(st.session_state.cards)))
        st.session_state.revealed = False
        st.session_state.analysis = None
        st.session_state.henri_answer_audio = None
        st.rerun()
    st.stop()

current_idx = st.session_state.queue[0]
card = st.session_state.cards[current_idx]
remaining = len(st.session_state.queue)
total_cards = len(st.session_state.cards)

st.caption(f"Deck: **{st.session_state.deck_title}**  |  Cards remaining in session: **{remaining} / {total_cards}**")

# 1. FRONT OF CARD (Question + Speaker Henri Audio)
st.markdown(f"""
<div class="anki-card">
    <div class="anki-tag">{html.escape(card['tags'])}</div>
    <div class="anki-front">{html.escape(card['front']).replace(chr(10), '<br>')}</div>
</div>
""", unsafe_allow_html=True)

# Auto-generate Henri's Question Audio if not already cached on the card
if card["front_audio"] is None:
    with st.spinner("Henri is reading the question..."):
        card["front_audio"] = asyncio.run(synthesize_henri(card["front"]))

st.markdown("**🔊 Question (Henri) :**")
st.audio(card["front_audio"], format="audio/mp3", autoplay=True)

# 2. STUDENT VOICE RECORDING
st.markdown("**🎤 Record your French answer :**")
student_recording = st.audio_input(
    "Tap the mic to speak your answer, then tap Stop",
    key=f"mic_{current_idx}_{remaining}"
)

col_check, col_skip = st.columns([2, 1])
with col_check:
    check_btn = st.button("📝 Check My Answer & Reveal", type="primary", use_container_width=True)
with col_skip:
    reveal_only_btn = st.button("👁️ Show Answer Only", use_container_width=True)

if reveal_only_btn:
    st.session_state.revealed = True
    if st.session_state.henri_answer_audio is None:
        with st.spinner("Henri is preparing the answer..."):
            st.session_state.henri_answer_audio = asyncio.run(synthesize_henri(card["back"]))

if check_btn:
    if student_recording is None:
        st.warning("Please record your voice first, or click **Show Answer Only**.")
    elif not api_key:
        st.error("Missing Groq API key. Add `GROQ_API_KEY` in Streamlit Secrets or enter it in the sidebar.")
    else:
        try:
            client = Groq(api_key=api_key)
            with st.spinner("1/2 Transcribing your French speech with Whisper..."):
                transcript = client.audio.transcriptions.create(
                    file=("answer.wav", student_recording.getvalue()),
                    model="whisper-large-v3-turbo",
                    language="fr",
                    response_format="text",
                )

            with st.spinner("2/2 Checking mistakes against the model answer..."):
                prompt = (
                    "Tu es un examinateur du TCF Canada (Expression Orale, niveau B2/C1). "
                    "Compare la réponse orale transcrite de l'étudiant avec la réponse modèle attendue.
"
                    "Réponds en français de manière claire et encourageante :
"
                    "- **Ce que tu as dit :** (répète la transcription)
"
                    "- **Erreurs détectées :** Liste les fautes de grammaire, conjugaison, genre, prépositions ou vocabulaire. S'il n'y a aucune erreur, écris 'Aucune erreur détectée, bravo !'
"
                    "- **Correction et conseil B2 :** Explique brièvement comment rendre la phrase plus naturelle."
                )
                user_content = (
                    f"Consigne / Question : {card['front']}
"
                    f"Réponse modèle attendue : {card['back']}
"
                    f"Transcription de l'étudiant : {transcript}"
                )
                resp = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.2,
                )
                st.session_state.analysis = {
                    "transcript": transcript,
                    "feedback": resp.choices[0].message.content,
                }

            with st.spinner("Henri is preparing the model answer audio..."):
                st.session_state.henri_answer_audio = asyncio.run(synthesize_henri(card["back"]))

            st.session_state.revealed = True
        except Exception as e:
            st.error(f"Error during evaluation: {e}")

# 3. REVEALED BACK OF CARD (Mistake Analysis + Model Answer + Henri Audio + Anki Rating Buttons)
if st.session_state.revealed:
    st.divider()

    if st.session_state.analysis:
        st.subheader("🔍 AI Mistake Analysis")
        st.info(f"**Transcription :** {st.session_state.analysis['transcript']}")
        st.markdown(st.session_state.analysis["feedback"])

    st.markdown(f"""
    <div class="anki-card">
        <div class="anki-tag">Réponse Modèle (TCF B2)</div>
        <div class="anki-back">{html.escape(card['back']).replace(chr(10), '<br>')}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**🔊 Henri says the answer :**")
    if st.session_state.henri_answer_audio:
        st.audio(st.session_state.henri_answer_audio, format="audio/mp3", autoplay=True)

    st.markdown("**How well did you do? (Anki Spaced Repetition)**")
    b1, b2, b3, b4 = st.columns(4)

    def advance_card(action: str):
        finished_idx = st.session_state.queue.pop(0)
        if action == "again":
            # Put card back 2 positions later (or at the end)
            insert_pos = min(2, len(st.session_state.queue))
            st.session_state.queue.insert(insert_pos, finished_idx)
        elif action == "hard":
            insert_pos = min(4, len(st.session_state.queue))
            st.session_state.queue.insert(insert_pos, finished_idx)
        # "good" and "easy" remove it from the current session queue
        st.session_state.revealed = False
        st.session_state.analysis = None
        st.session_state.henri_answer_audio = None
        st.rerun()

    with b1:
        if st.button("🔴 Again (<1m)", use_container_width=True):
            advance_card("again")
    with b2:
        if st.button("🟠 Hard (6m)", use_container_width=True):
            advance_card("hard")
    with b3:
        if st.button("🟢 Good (10m)", use_container_width=True):
            advance_card("good")
    with b4:
        if st.button("🔵 Easy (4d)", use_container_width=True):
            advance_card("easy")
