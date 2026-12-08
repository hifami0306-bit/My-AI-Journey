import streamlit as st # type: ignore
from google import genai
import speech_recognition as sr # type: ignore
import sqlite3
import pypdf # type: ignore
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings # type: ignore
from langchain_community.vectorstores import FAISS # type: ignore
from langchainj_text_splitter import RecursiveCharacterTextSplitter # type: ignore
from langchain_core.prompts import PromptTemplate # type: ignore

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

st.set_page_config(page_title="My AI Bot", page_icon="talha.jpg", layout="centered")

# --- SIDEBAR ---
with st.sidebar:
    st.image("talha.jpg", width=150)
    st.title("Muhammad Talha")
    st.write("---")
    
    st.subheader("📄 Bari PDF Upload Karein")
    uploaded_file = st.file_uploader("PDF yahan dalein", type=["pdf"], label_visibility="collapsed")
    
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", label_visibility="collapsed")
    
    st.write("---")
    if st.button("Clear Chat 🗑️", use_container_width=True):
        clear_messages()
        # Vector DB bhi clear karein
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()

API_KEY = st.secrets["API_KEY"]
os.environ["GOOGLE_API_KEY"] = API_KEY

# Main Screen
st.title("🤖 Mera Advanced AI Chatbot")

# --- PDF PROCESSING (RAG) ---
if uploaded_file is not None and "vectorstore" not in st.session_state:
    with st.spinner("PDF ko process kiya ja raha hai... (Thoda waqt lag sakta hai)"):
        try:
            # 1. PDF se text nikalein
            pdf_reader = pypdf.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            # 2. Text ko chhote hisson (chunks) mein todein
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
            chunks = text_splitter.split_text(text)
            
            # 3. FAISS Vector Database banayein
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
            
            # Memory mein save karein taake baar baar process na ho
            st.session_state.vectorstore = vectorstore
            st.success("PDF tayyar hai! Ab aap iske baare mein sawal pooch sakte hain.")
            
        except Exception as e:
            st.error(f"PDF process karne mein error aya: {e}")

# Chat history
messages = load_messages()
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- VOICE INPUT ---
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
        except sr.UnknownValueError:
            st.error("Awaaz samajh nahi aayi.")
        except sr.RequestError:
            st.error("Internet check karein.")

# --- TEXT INPUT ---
text_prompt = st.chat_input("Apna sawal likhein...")
if text_prompt:
    prompt = text_prompt

# --- AI RESPONSE LOGIC (RAG) ---
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    save_message("user", prompt)

    with st.chat_message("assistant"):
        try:
            # Agar PDF upload hai, to RAG use karein
            if "vectorstore" in st.session_state:
                # 1. PDF ke andar se relevant hissa dhoondein
                docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # 2. Prompt banayein
                final_prompt = f"""Aap ek helpful assistant hain. Neeche diye gaye document ke context ke mutabiq user ke sawal ka jawab dein. 
Agar jawab document mein nahi hai, to saaf keh dein ke "Yeh maloomat document mein nahi hai."
                
Document Context:
{context}

User Question: {prompt}
"""
                # 3. AI se jawab lein
                client = genai.Client(api_key=API_KEY)
                response = client.models.generate_content(
                    model="gemini-1.5-flash", 
                    contents=final_prompt,
                    stream=True
                )
            else:
                # Agar PDF nahi hai, to normal chat history use karein
                client = genai.Client(api_key=API_KEY)
                history = load_messages()
                gemini_history = []
                for msg in history:
                    role = "user" if msg["role"] == "user" else "model"
                    gemini_history.append({"role": role, "parts": [{"text": msg["content"]}]})
                
                response = client.models.generate_content(
                    model="gemini-1.5-flash", 
                    contents=gemini_history,
                    stream=True
                )

            # Streaming output
            def generate_chunks():
                for chunk in response:
                    if chunk.text:
                        yield chunk.text
            
            full_response = st.write_stream(generate_chunks())
            save_message("assistant", full_response)
                    
        except Exception as e:
            st.error(f"Error aya: {e}")
