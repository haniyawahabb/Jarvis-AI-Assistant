import io, json, re
import streamlit as st
from gtts import gTTS
from google import genai
from google.genai import types
from huggingface_hub import InferenceClient

st.set_page_config(page_title="Jarvis", page_icon="🤖")

MODEL = "gemini-3.5-flash-lite"
SYSTEM = """You are Jarvis, a friendly and knowledgeable personal assistant.
Reply in the user's language (English, Urdu or Roman Urdu). Answer clearly and completely.
If the user asks who made, created or built you, reply: "Created by Haniya Wahab".
You can read PDFs and pictures, hear voice messages, and create pictures.
Always return JSON with these keys:
"heard": the words in the newest voice message, or "" if there is none.
"reply": your answer. For a voice message in Urdu, write it in Urdu script.
"image_prompt": only if the user asks you to create or draw a picture, a short English
description of it, otherwise ""."""

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
state = st.session_state
state.setdefault("chat", [])
state.setdefault("memory", [])


def show(item):
    with st.chat_message(item["role"]):
        if item.get("text"):
            st.markdown(item["text"])
        if item.get("image"):
            st.image(item["image"])
            st.download_button("Download", item["image"], "jarvis.png", "image/png",
                               key=f"dl{item['id']}")
        if item.get("audio"):
            st.audio(item["audio"], format="audio/mp3", autoplay=item.pop("play", False))


def add(role, **data):
    state.chat.append({"role": role, "id": len(state.chat), **data})


st.markdown("<h2 style='text-align:center;letter-spacing:12px;font-weight:200'>JARVIS</h2>",
            unsafe_allow_html=True)
for item in state.chat:
    show(item)

prompt = st.chat_input("Kuch bhi likho...", accept_file="multiple",
                       file_type=["pdf", "png", "jpg", "jpeg", "webp"], accept_audio=True)

if prompt:
    text = prompt.text.strip()
    parts, kept = [], []
    start = len(state.chat)
    for f in prompt.files:
        if f.size > 10 * 1024 * 1024:
            st.error("File 10 MB se choti honi chahiye.")
            st.stop()
        part = types.Part.from_bytes(data=f.getvalue(), mime_type=f.type)
        parts.append(part)
        kept.append(part)
        add("user", text="📎 " + f.name)
    if prompt.audio:
        parts.append(types.Part.from_bytes(data=prompt.audio.getvalue(), mime_type="audio/wav"))
        add("user", text="🎙️ Voice message")
    if text:
        parts.append(types.Part(text=text))
        add("user", text=text)
    if not parts:
        st.stop()
    for item in state.chat[start:]:
        show(item)

    try:
        with st.spinner("Soch raha hoon..."):
            response = client.models.generate_content(
                model=MODEL,
                contents=state.memory + [types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(system_instruction=SYSTEM,
                                                   response_mime_type="application/json"))
            out = json.loads(response.text)
        reply = out.get("reply") or "..."
        answer = {"text": reply}

        if prompt.audio:
            spoken = re.sub(r"[*#`_]", "", reply)
            lang = "ur" if re.search(r"[\u0600-\u06FF]", spoken) else "en"
            mp3 = io.BytesIO()
            gTTS(spoken, lang=lang).write_to_fp(mp3)
            answer.update(audio=mp3.getvalue(), play=True)

        if out.get("image_prompt"):
            try:
                with st.spinner("Pic ban rahi hai..."):
                    hf = InferenceClient(api_key=st.secrets["HF_TOKEN"])
                    image = hf.text_to_image(out["image_prompt"],
                                             model="black-forest-labs/FLUX.1-schnell")
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                    answer["image"] = buffer.getvalue()
            except Exception as e:
                answer["text"] = f"Pic nahi ban saki: {e}"

        add("assistant", **answer)
        said = " ".join(x for x in [text, out.get("heard", "")] if x) or "(file shared)"
        state.memory += [
            types.Content(role="user", parts=kept + [types.Part(text=said)]),
            types.Content(role="model", parts=[types.Part(text=reply)])]
        st.rerun()
    except Exception as e:
        st.error(f"Error: {e}")
