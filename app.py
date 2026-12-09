import streamlit as st # type: ignore
from google import genai
import speech_recognition as sr # type: ignore
import sqlite3
import pypdf # type: ignore
import os
import uuid
import io
from langchain_google_genai import GoogleGenerativeAIEmbeddings # type: ignore
from langchain_community.vectorstores import FAISS # type: ignore
from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore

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
    if os.path.exists("talha.jpg"):
        st.image("talha.jpg.jpeg", width=150)
    elif os.path.exists("talha.jpg"):
        st.image("talha.jpg", width=150)
        
    st.title("Muhammad Talha")
    st.write("---")
    
    # NAYA FEATURE: Image Generation Mode
    st.subheader("🎨 AI Mode")
    image_mode = st.toggle("Image Generation ON karein")
    
    st.write("---")
    
    # New Chat Button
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
    st.subheader("📄 Bari PDF Upload Karein")
    uploaded_file = st.file_uploader("PDF yahan dalein", type=["pdf"], key="pdf_uploader")
    
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", key="voice_recorder")

# API Key
API_KEY = st.secrets["API_KEY"]
os.environ["GOOGLE_API_KEY"] = API_KEY

# --- MAIN SCREEN ---
st.title("🤖 Mera Advanced AI Chatbot")

# PDF PROCESSING (RAG)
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

# Voice Input Logic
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

# AI Response Logic
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if len(messages) == 0:
        update_session_title(st.session_state.current_session, prompt)
        
    save_message(st.session_state.current_session, "user", prompt)

    with st.chat_message("assistant"):
        try:
            client = genai.Client(api_key=API_KEY)
            
            # AGAR IMAGE MODE ON HAI
            if image_mode:
                with st.spinner("Tasveer ban rahi hai... (Thoda waqt lagega)"):
                    response = client.models.generate_images(
                        model='imagen-3.0-generate-001',
                        prompt=prompt,
                        config=genai.types.GenerateImagesConfig(
                            number_of_images=1,
                            output_mime_type="image/jpeg",
                        )
                    )
                    
                    if response.generated_images:
                        image_bytes = response.generated_images[0].image.image_bytes
                        st.image(image_bytes, caption=prompt)
                        save_message(st.session_state.current_session, "assistant", f"🎨 Image generated for: {prompt}")
                    else:
                        st.error("Image generate nahi ho saki. Prompt change karein.")
            
            # AGAR NORMAL CHAT MODE HAI
            elif "vectorstore" in st.session_state:
                docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                context = "\n\n".join([doc.page_content for doc in docs])
                final_prompt = f"Document Context:\n{context}\n\nUser Question: {prompt}"
                
                response = client.models.generate_content_stream(
                    model="gemini-2.0-flash", contents=final_prompt
                )
                
                def generate_chunks():
                    for chunk in response:
                        if chunk.text:
                            yield chunk.text
                
                full_response = st.write_stream(generate_chunks())
                save_message(st.session_state.current_session, "assistant", full_response)
            
            else:
                history = load_messages(st.session_state.current_session)
                gemini_history = [{"role": "user" if m["role"]=="user" else "model", "parts": [{"text": m["content"]}]} for m in history]
                
                response = client.models.generate_content_stream(
                    model="gemini-2.0-flash", contents=gemini_history
                )
                
                def generate_chunks():
                    for chunk in response:
                        if chunk.text:
                            yield chunk.text
                
                full_response = st.write_stream(generate_chunks())
                save_message(st.session_state.current_session, "assistant", full_response)
                    
        except Exception as e:
            st.error(f"Error aya: {e}")
