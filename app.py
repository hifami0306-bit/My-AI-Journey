import streamlit as st # type: ignore
from google import genai
import speech_recognition as sr # type: ignore
import sqlite3
import pypdf # type: ignore
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings # type: ignore
from langchain_community.vectorstores import FAISS # type: ignore
from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS messages (role TEXT, content TEXT)''')
    conn.commit()
    conn.close()

def save_message(role, content):
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute("INSERT INTO messages VALUES (?, ?)", (role, content))
    conn.commit()
    conn.close()

def load_messages():
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute("SELECT role, content FROM messages")
    rows = c.fetchall()
    conn.close()
    return [{"role": r, "content": c} for r, c in rows]

def clear_messages():
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute("DELETE FROM messages")
    conn.commit()
    conn.close()

init_db()
st.set_page_config(page_title="My AI Bot", layout="centered")

# --- SIDEBAR ---
with st.sidebar:
    # Aapki picture ka asal naam jo ab pata chal gaya hai
    st.image("talha.jpg.jpeg", width=150)
        
    st.title("Muhammad Talha")
    st.write("---")
    
    st.subheader("📄 Bari PDF Upload Karein")
    # Yahan uploaded_file define ho raha hai
    uploaded_file = st.file_uploader("PDF yahan dalein", type=["pdf"], key="pdf_uploader")
    
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", key="voice_recorder")
    
    st.write("---")
    if st.button("Clear Chat 🗑️", use_container_width=True):
        clear_messages()
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()

# API Key (Secrets se)
API_KEY = st.secrets["API_KEY"]
os.environ["GOOGLE_API_KEY"] = API_KEY

# --- MAIN SCREEN ---
st.title("🤖 Mera Advanced AI Chatbot")

# PDF PROCESSING (RAG)
if uploaded_file is not None:
    # Check karein ke kya nayi file upload hui hai
    if "current_pdf_name" not in st.session_state or st.session_state.current_pdf_name != uploaded_file.name:
        st.session_state.current_pdf_name = uploaded_file.name
        
        # Purana data aur chat clear karein
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        clear_messages() 
        
        with st.spinner("Nayi PDF process ho rahi hai... (Thoda waqt lag sakta hai)"):
            try:
                pdf_reader = pypdf.PdfReader(uploaded_file)
                text = ""
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
                
                # Check karein ke PDF mein waqai text hai ya woh sirf image (scan) hai
                if len(text.strip()) < 50:
                     st.error("⚠️ Yeh PDF scanned image lag rahi hai, isme text nahi hai. Baraye meharbani text wali PDF (jaise Word se banayi hui) upload karein.")
                else:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
                    chunks = text_splitter.split_text(text)
                    
                    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
                    st.session_state.vectorstore = vectorstore
                    st.success("Nayi PDF tayyar hai! Ab aap iske baare mein sawal pooch sakte hain.")
            except Exception as e:
                st.error(f"PDF process karne mein error aya: {e}")

# Chat History
messages = load_messages()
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
            st.error("Awaaz samajh nahi aayi, dobara koshish karein.")

# Text Input Logic
text_prompt = st.chat_input("Apna sawal likhein...")
if text_prompt:
    prompt = text_prompt

# AI Response Logic
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    save_message("user", prompt)

    with st.chat_message("assistant"):
        try:
            if "vectorstore" in st.session_state:
                docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                context = "\n\n".join([doc.page_content for doc in docs])
                final_prompt = f"Document Context:\n{context}\n\nUser Question: {prompt}"
                
                client = genai.Client(api_key=API_KEY)
                response = client.models.generate_content_stream(
                    model="gemini-3.8-flash", contents=final_prompt
                )
            else:
                client = genai.Client(api_key=API_KEY)
                history = load_messages()
                gemini_history = [{"role": "user" if m["role"]=="user" else "model", "parts": [{"text": m["content"]}]} for m in history]
                
                response = client.models.generate_content_stream(
                    model="gemini-3.8-flash", contents=gemini_history
                )

            def generate_chunks():
                for chunk in response:
                    if chunk.text:
                        yield chunk.text
            
            full_response = st.write_stream(generate_chunks())
            save_message("assistant", full_response)
                    
        except Exception as e:
            st.error(f"Error aya: {e}")
