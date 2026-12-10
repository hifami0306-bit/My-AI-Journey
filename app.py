import streamlit as st
from google import genai
import speech_recognition as sr
import sqlite3
import pypdf
import os
import uuid
import io
import requests
from pollinations import Pollinations
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_NAME = 'chat_history_v2.db'

# --- DATABASE SETUP ---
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

init_db()
st.set_page_config(page_title="My AI Bot", layout="centered")

# --- SESSION STATE SETUP ---
if "current_session" not in st.session_state:
    sessions = get_all_sessions()
    if not sessions:
        st.session_state.current_session = create_new_session()
    else:
        st.session_state.current_session = sessions[0][0]

# --- SIDEBAR ---
with st.sidebar:
    if os.path.exists("talha.jpg.jpeg"):
        st.image("talha.jpg.jpeg", width=150)
    elif os.path.exists("talha.jpg"):
        st.image("talha.jpg", width=150)
        
    st.title("Muhammad Talha")
    st.write("---")
    
    st.subheader("🎨 AI Mode")
    image_mode = st.toggle("Image Generation ON karein")
    
    st.write("---")
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session = create_new_session()
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()
        if image_mode:
    st.subheader("🖼️ Image Settings")
    st.selectbox("Aspect Ratio", ["1:1 (Square)", "16:9 (Landscape)", "9:16 (Portrait)", "4:3 (Classic)", "3:4 (Vertical)"], key="aspect_ratio")
    st.selectbox("Resolution", ["Standard (1080p)", "2K (High Res)", "4K (Ultra HD)"], key="resolution")
    st.selectbox("Style", ["Realistic", "Anime", "3D Render", "Cyberpunk", "Fantasy"], key="image_style")
        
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
    st.subheader("📄 Bari PDF Upload Karein")
    uploaded_file = st.file_uploader("PDF yahan dalein", type=["pdf"], key="pdf_uploader")
    
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", key="voice_recorder")

API_KEY = st.secrets["API_KEY"]
os.environ["GOOGLE_API_KEY"] = API_KEY

# --- MAIN SCREEN ---
st.title("🤖 My Advanced AI Chatbot")

# PDF PROCESSING
if uploaded_file is not None and not image_mode:
    if "current_pdf_name" not in st.session_state or st.session_state.current_pdf_name != uploaded_file.name:
        st.session_state.current_pdf_name = uploaded_file.name
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        with st.spinner("Nayi PDF process ho rahi hai..."):
            try:
                pdf_reader = pypdf.PdfReader(uploaded_file)
                text = ""
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
                
                if len(text.strip()) < 50:
                     st.error("⚠️ Yeh PDF scanned image lag rahi hai. Text wali PDF upload karein.")
                else:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
                    chunks = text_splitter.split_text(text)
                    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
                    st.session_state.vectorstore = vectorstore
                    st.success("PDF tayyar hai!")
            except Exception as e:
                st.error(f"PDF process error: {e}")

# Chat History
messages = load_messages(st.session_state.current_session)
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Voice Input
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

# Text Input
text_prompt = st.chat_input("Apna sawal likhein ya Image ka prompt dein...")
if text_prompt:
    prompt = text_prompt

# AI Response Logic
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if len(messages) == 0:
        update_session_title(st.session_state.current_session, prompt)
        
    save_message(st.session_state.current_session, "user", prompt)

    with st.chat_message("assistant"):
        try:
            # ================= IMAGE GENERATION (Pollinations - Unlimited) =================
            if image_mode:
    with st.spinner("Tasveer ban rahi hai... (Resolution ke hisaab se waqt lag sakta hai)"):
        client_img = Pollinations()
        
        # 1. Aspect Ratio ke hisaab se Width aur Height set karein
        aspect_ratio = st.session_state.get("aspect_ratio", "1:1 (Square)")
        if "16:9" in aspect_ratio:
            base_width, base_height = 1920, 1080
        elif "9:16" in aspect_ratio:
            base_width, base_height = 1080, 1920
        elif "4:3" in aspect_ratio:
            base_width, base_height = 1440, 1080
        elif "3:4" in aspect_ratio:
            base_width, base_height = 1080, 1440
        else:
            base_width, base_height = 1024, 1024 # Square
            
        # 2. Resolution (Quality) ke hisaab se multiply karein
        resolution = st.session_state.get("resolution", "Standard (1080p)")
        if "4K" in resolution:
            multiplier = 2
        elif "2K" in resolution:
            multiplier = 1.5
        else:
            multiplier = 1
            
        final_width = int(base_width * multiplier)
        final_height = int(base_height * multiplier)
        
        # 3. Style ke hisaab se prompt mein keywords add karein
        style = st.session_state.get("image_style", "Realistic")
        style_prompt = ""
        if style == "Realistic":
            style_prompt = ", ultra realistic, 8k uhd, photorealistic, sharp focus, highly detailed, cinematic lighting"
        elif style == "Anime":
            style_prompt = ", anime style, studio ghibli, vibrant colors, 2d illustration"
        elif style == "3D Render":
            style_prompt = ", 3d render, octane render, unreal engine 5, volumetric lighting"
        elif style == "Cyberpunk":
            style_prompt = ", cyberpunk, neon lights, futuristic city, highly detailed"
        elif style == "Fantasy":
            style_prompt = ", fantasy art, magical, dreamy, epic composition, highly detailed"
            
        final_prompt = prompt + style_prompt
        
        # 4. Image Generate Karein
        image_url = client_img.generate_image(
            final_prompt, 
            model="flux", 
            width=final_width, 
            height=final_height
        )
        
        if image_url:
            st.image(image_url, caption=f"{prompt} (Style: {style}, Size: {final_width}x{final_height})")
            save_message(st.session_state.current_session, "assistant", f"🎨 Image generated for: {prompt}")
        else:
            st.error("Image generate nahi ho saki. Thodi der baad try karein.")
            # ================= TEXT CHAT (Multi-Model Fallback) =================
            else:
                client = genai.Client(api_key=API_KEY)
                
                # Models ki list (Agar pehla busy ho to doosra)
                models_to_try = ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
                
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

                # Har model ko try karein
                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content_stream(
                            model=model_name, contents=contents
                        )
                        break # Jawab mil gaya, loop se bahar
                    except Exception as e:
                        last_error = e
                        continue # Agla model try karein

                if response:
                    def generate_chunks():
                        for chunk in response:
                            if chunk.text:
                                yield chunk.text
                    
                    full_response = st.write_stream(generate_chunks())
                    save_message(st.session_state.current_session, "assistant", full_response)
                else:
                    st.error(f"Saare models busy hain. Thodi der baad try karein. Error: {last_error}")
                    
        except Exception as e:
            st.error(f"Error aya: {e}")
