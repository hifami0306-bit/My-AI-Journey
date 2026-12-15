import streamlit as st
from google import genai
import speech_recognition as sr
import sqlite3
import pypdf
import os
import uuid
import urllib.parse
import requests
import io
import time
import tempfile
import numpy as np
import fitz
from PIL import Image
from gtts import gTTS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# DATABASE SETUP
# ==========================================
DB_NAME = 'chat_history_v10.db'

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS messages (session_id TEXT, role TEXT, content TEXT)''')
    conn.commit()
    conn.close()

def create_new_session():
    session_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO sessions (id, title) VALUES (?, ?)", (session_id, "New Chat"))
    conn.commit()
    conn.close()
    return session_id

def get_all_sessions():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, title FROM sessions ORDER BY rowid DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def update_session_title(session_id, first_message):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    title = first_message[:20] + "..." if len(first_message) > 20 else first_message
    c.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, session_id))
    conn.commit()
    conn.close()

def save_message(session_id, role, content):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO messages VALUES (?, ?, ?)", (session_id, role, content))
    conn.commit()
    conn.close()

def load_messages(session_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT role, content FROM messages WHERE session_id = ?", (session_id,))
    rows = c.fetchall()
    conn.close()
    return [{"role": r, "content": c} for r, c in rows]

def clear_messages():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("DELETE FROM messages")
    conn.commit()
    conn.close()

init_db()
st.set_page_config(page_title="My AI Bot", layout="centered")

# ==========================================
# SESSION STATE
# ==========================================
if "current_session" not in st.session_state:
    sessions = get_all_sessions()
    if not sessions:
        st.session_state.current_session = create_new_session()
    else:
        st.session_state.current_session = sessions[0][0]

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    if os.path.exists("talha.jpg.jpeg"):
        st.image("talha.jpg.jpeg", width=150)
    elif os.path.exists("talha.jpg"):
        st.image("talha.jpg", width=150)
        
    st.title("Muhammad Talha")
    st.write("---")
    
    st.subheader("🔐 Admin Login")
    admin_password = st.text_input("Admin Password ", type="password")
    is_admin = (admin_password == "1134")
    
    if is_admin:
        st.success("Admin Mode ON 🟢")
        st.subheader("📄 PDF ya Photos (10-15) Upload Karein")
        uploaded_files = st.file_uploader(
            "PDF ya Photos yahan dalein", 
            type=["pdf", "jpg", "jpeg", "png"], 
            accept_multiple_files=True, 
            key="pdf_uploader"
        )
        
        if st.button("Clear Chat 🗑️", use_container_width=True):
            clear_messages()
            if "vectorstore" in st.session_state:
                del st.session_state.vectorstore
            st.rerun()
    else:
        uploaded_files = None
        st.info("Customer Mode: File upload ke liye Admin Login karein.")

    st.write("---")
    
    st.subheader("🎨 AI Mode")
    image_mode = st.toggle("Image Generation ON karein")
    
    if image_mode:
        st.selectbox("Aspect Ratio", ["1:1 (Square)", "16:9 (Landscape)", "9:16 (Portrait)"], key="aspect_ratio")
        st.selectbox("Style", ["Realistic", "Anime", "3D Render", "Cyberpunk", "Fantasy"], key="image_style")
    
    st.write("---")
    
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session = create_new_session()
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()
        
    st.subheader("🕰️ Chat History")
    all_sessions = get_all_sessions()
    for sess_id, title in all_sessions:
        is_current = "🟢 " if sess_id == st.session_state.current_session else "💬 "
        if st.button(f"{is_current}{title}", key=sess_id, use_container_width=True):
            st.session_state.current_session = sess_id
            if "vectorstore" in st.session_state:
                del st.session_state.vectorstore
            st.rerun()

    st.write("---")
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", key="voice_recorder")

API_KEY = st.secrets["API_KEY"]
os.environ["GOOGLE_API_KEY"] = API_KEY

# ==========================================
# MAIN SCREEN
# ==========================================
st.title("🤖 MY Advanced AI Chatbot")

# ==========================================
# FILE PROCESSING (Multiple PDF/Photo via Gemini Vision)
# ==========================================
if uploaded_files and not image_mode:
    current_files_key = ",".join([f.name for f in uploaded_files])
    if "current_files_key" not in st.session_state or st.session_state.current_files_key != current_files_key:
        st.session_state.current_files_key = current_files_key
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
            
        with st.spinner("Files process ho rahi hain..."):
            try:
                text = ""
                client = genai.Client(api_key=API_KEY)
                total_files = len(uploaded_files)
                progress_bar = st.progress(0)

                for idx, file in enumerate(uploaded_files):
                    st.info(f"Processing: {file.name} ({idx+1}/{total_files})")
                    
                    # PDF
                    if file.type == "application/pdf":
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                            tmp_file.write(file.getvalue())
                            tmp_file_path = tmp_file.name

                        doc = fitz.open(tmp_file_path)
                        for page_num in range(len(doc)):
                            page = doc.load_page(page_num)
                            page_text = page.get_text()
                            if len(page_text.strip()) < 50:
                                pix = page.get_pixmap(dpi=150)
                                img = Image.open(io.BytesIO(pix.tobytes("png")))
                                response = client.models.generate_content(
                                    model="gemini-3.8-flash",
                                    contents=["Is tasveer mein jo likha hai, usay text mein badal do.", img]
                                )
                                page_text = response.text
                            text += page_text + "\n"
                        doc.close()
                    
                    # Photo (JPG/PNG)
                    else:
                        img = Image.open(file)
                        response = client.models.generate_content(
                            model="gemini-3.8-flash",
                            contents=["Is tasveer mein jo likha hai, usay text mein badal do.", img]
                        )
                        text += response.text + "\n"
                    
                    progress_bar.progress((idx + 1) / total_files)

                if len(text.strip()) < 50:
                    st.error("⚠️ In files se koi text nahi mila.")
                else:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
                    chunks = text_splitter.split_text(text)
                    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
                    st.session_state.vectorstore = vectorstore
                    st.success(f"✅ {total_files} files tayyar hain! Ab sawal poochhein.")
            except Exception as e:
                st.error(f"Process error: {e}")

# Chat Display
messages = load_messages(st.session_state.current_session)
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Voice Logic
prompt = None
if audio_value:
    r = sr.Recognizer()
    with sr.AudioFile(audio_value) as source:
        audio_data = r.record(source)
        try:
            st.info("Awaaz ko text mein badla ja raha hai...")
            text = r.recognize_google(audio_data, language='ur-PK') 
            st.success(f"Aap ne kaha: {text}")
            prompt = text 
        except Exception:
            st.error("Awaaz samajh nahi aayi.")

# Text Input Logic
text_prompt = st.chat_input("Apna sawal likhein ya Image ka prompt dein...")
if text_prompt:
    prompt = text_prompt

# ==========================================
# AI RESPONSE LOGIC
# ==========================================
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if len(messages) == 0:
        update_session_title(st.session_state.current_session, prompt)
        
    save_message(st.session_state.current_session, "user", prompt)

    with st.chat_message("assistant"):
        try:
            # ================= IMAGE GENERATION =================
            if image_mode:
                with st.spinner("Tasveer ban rahi hai... (High Quality mode)"):
                    
                    aspect = st.session_state.get("aspect_ratio", "1:1 (Square)")
                    if "16:9" in aspect: base_w, base_h = 1920, 1080
                    elif "9:16" in aspect: base_w, base_h = 1080, 1920
                    else: base_w, base_h = 1024, 1024
                        
                    style = st.session_state.get("image_style", "Realistic")
                    quality_boost = "masterpiece, best quality, ultra-detailed, 8k resolution, cinematic lighting, sharp focus, "
                    
                    if style == "Realistic": s_prompt = quality_boost + "photorealistic, professional photography, hyper-realistic"
                    elif style == "Anime": s_prompt = quality_boost + "anime style, studio ghibli, vibrant colors, 2d illustration"
                    elif style == "3D Render": s_prompt = quality_boost + "3d render, octane render, unreal engine 5"
                    elif style == "Cyberpunk": s_prompt = quality_boost + "cyberpunk, neon lights, futuristic city"
                    elif style == "Fantasy": s_prompt = quality_boost + "fantasy art, magical, dreamy, epic composition"
                    else: s_prompt = quality_boost
                        
                    final_prompt = prompt + ", " + s_prompt
                    
                    models_to_try = ["flux", "turbo", "sana"]
                    image_loaded = False
                    
                    for model_name in models_to_try:
                        if image_loaded: break
                        try:
                            encoded_prompt = urllib.parse.quote(final_prompt)
                            image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?model={model_name}&width={base_w}&height={base_h}&enhance=true&seed={int(time.time())}"
                            
                            response = requests.get(image_url, timeout=40)
                            if response.status_code == 200:
                                img = Image.open(io.BytesIO(response.content))
                                
                                width, height = img.size
                                cropped_img = img.crop((0, 0, width, height - 45)) 
                                
                                st.image(cropped_img, caption=f"{prompt} (Style: {style})")
                                save_message(st.session_state.current_session, "assistant", f"🎨 Image generated: {prompt}")
                                image_loaded = True
                            
                        except Exception:
                            continue 
                            
                    if not image_loaded:
                        st.error("Image service busy hai. Thodi der baad try karein.")

            # ================= TEXT / PDF / PHOTO CHAT =================
            else:
                client = genai.Client(api_key=API_KEY)
                
                models_to_try = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
                response = None
                last_error = None

                if "vectorstore" in st.session_state:
                    docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                    context = "\n\n".join([doc.page_content for doc in docs])
                    final_prompt = f"Document Context:\n{context}\n\nUser Question: {prompt}"
                    contents = final_prompt
                else:
                    history = load_messages(st.session_state.current_session)
                    contents = [{"role": "user" if m["role"]=="user" else "model", "parts": [{"text": m["content"]}]} for m in history]

                for model_name in models_to_try:
                    if response: break
                    for attempt in range(3):
                        try:
                            response = client.models.generate_content_stream(
                                model=model_name, contents=contents
                            )
                            break 
                        except Exception as e:
                            last_error = e
                            if "503" in str(e) or "UNAVAILABLE" in str(e):
                                time.sleep(2)
                                continue
                            else:
                                break

                if response:
                    def generate_chunks():
                        for chunk in response:
                            if chunk.text:
                                yield chunk.text
                    
                    full_response = st.write_stream(generate_chunks())
                    save_message(st.session_state.current_session, "assistant", full_response)
                    
                    # ================= NAYA: VOICE OUTPUT (gTTS) =================
                    try:
                        # Check karein ke jawab Urdu mein hai ya English mein
                        if any('\u0600' <= c <= '\u06FF' for c in full_response):
                            tts = gTTS(text=full_response, lang='ur', slow=False)
                        else:
                            tts = gTTS(text=full_response, lang='en', slow=False)
                        
                        audio_bytes = io.BytesIO()
                        tts.write_to_fp(audio_bytes)
                        audio_bytes.seek(0)
                        st.audio(audio_bytes, format='audio/mp3')
                    except Exception as e:
                        st.warning(f"Awaaz mein badalne mein masla: {e}")
                else:
                    st.error(f"AI server abhi bohat busy hai. Thodi der baad try karein. (Error: {last_error})")
                    
        except Exception as e:
            st.error(f"Error aya: {e}")
