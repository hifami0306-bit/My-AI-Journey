import streamlit as st
from google import genai
import speech_recognition as sr
import sqlite3
import pypdf # type: ignore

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

with st.sidebar:
    st.image("talha.jpg", width=150)
    st.title("Muhammad Talha")
    st.write("Welcome to my AI project!")
    st.write("---")
    
    st.subheader("📄 PDF Upload")
    uploaded_file = st.file_uploader("Yahan PDF upload karein", type=["pdf"], label_visibility="collapsed")
    
    st.subheader("🎤 Voice Input")
    audio_value = st.audio_input("Record karein", label_visibility="collapsed")
    
    st.write("---")
    if st.button("Clear Chat 🗑️", use_container_width=True):
        clear_messages()
        st.rerun()

API_KEY = st.secrets["API_KEY"]

st.title("🤖 Mera AI Chatbot")
st.write("Aap type karein, bolein, ya PDF upload karein!")

# PDF Text nikalna
pdf_text = ""
if uploaded_file is not None:
    try:
        pdf_reader = pypdf.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            pdf_text += page.extract_text() + "\n"
        st.success("PDF padh li gayi hai! Ab sawal poochhein.")
    except Exception as e:
        st.error(f"PDF error: {e}")

messages = load_messages()
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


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
            st.error("Awaaz samajh nahi aayi, dobara koshish karein.")
        except sr.RequestError:
            st.error("Internet check karein.")

text_prompt = st.chat_input("Apna sawal likhein...")
if text_prompt:
    prompt = text_prompt
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    save_message("user", prompt)

    with st.chat_message("assistant"):
        with st.spinner("AI soch raha hai..."):
            try:
                client = genai.Client(api_key=API_KEY)
                models_to_try = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-1.5-flash"]
                
                response = None
                last_error = None

                history = load_messages()
                gemini_history = []
                for msg in history:
                    role = "user" if msg["role"] == "user" else "model"
                    gemini_history.append({"role": role, "parts": [{"text": msg["content"]}]})
                if pdf_text:
                    final_prompt = f"Yeh document ka text hai:\n{pdf_text}\n\nIs document ke mutabiq is sawal ka jawab dein: {prompt}"
                    gemini_history = [{"role": "user", "parts": [{"text": final_prompt}]}]

                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=gemini_history 
                        )
                        break
                    except Exception as e:
                        last_error = e
                        continue

                if response:
                    st.markdown(f"text\n{response.text}\n")
                    save_message("assistant", response.text)
                else:
                    st.error(f"Models busy hain. Error: {last_error}")
                    
            except Exception as e:
                st.error(f"Error aya: {e}")
