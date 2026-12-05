import os

import streamlit as st
from google import genai
import speech_recognition as sr
import sqlite3
def init_db():
    db_path = os.path.join(os.path.dirname(__file__), 'chat_history.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS messages (role TEXT, content TEXT)''')
    conn.commit()
    conn.close()

def save_message(role, content):
    db_path = os.path.join(os.path.dirname(__file__), 'chat_history.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("INSERT INTO messages VALUES (?, ?)", (role, content))
    conn.commit()
    conn.close()
def load_messages(): 
    db_path = os.path.join(os.path.dirname(__file__), 'chat_history.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT role, content FROM messages")
    rows = c.fetchall()
    conn.close()
    return [{"role": r, "content": c} for r, c in rows]

def clear_messages():
    db_path = os.path.join(os.path.dirname(__file__), 'chat_history.db')
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("DELETE FROM messages")
    conn.commit()
    conn.close()
init_db()
with st.sidebar:
    st.image("talha.jpg", width=150)
    st.title("Muhammad Talha")
    st.write("Welcome to my First AI Integration project.I am learning Python and AI!")
    st.write("---")
    if st.button("clear chat"):
        clear_messages()
        st.rerun()
API_KEY = st.secrets["API_KEY"]
st.title("My first AI Chatbot")
st.write("yeah mera pehla AI project hai.Aap yahan type karke ya bol kar swal pooch sakte hain!")
messages = load_messages()
for message in messages :
    with st.chat_message(message ["role"]):
        st.markdown(message["content"])
st.write ("**Ya par bol kar swal pooch hein:**")
audio_value =st.audio_input("Record karein...")
prompt = None
if audio_value:
    r = sr.Recognizer()
    with sr.AudioFile(audio_value) as source:
        audio_data =r.record(source)
        try:
            st.info("awaaz ko text mein badla ja raha hai...")
            text =r.recognize_google(audio_data,language='ur-pk')
            st.success(f"Aap ne kaha : {text}")
            prompt = text
        except sr.UnknowValueError:
            st.error("Awaaz samajh nahi aayi, baraye meharbani clear bol kar dobara  koshish karein.")
        except sr.RequestError as e:
            st.error(f"Internet connection check karein ya Google servicebusy hai: {e}")
        except Exception as e:
            st.error(f"Audio process karne mein error aya:{e}")
text_prompt = st.chat_input("Apna swal likhein..")
if text_prompt:
    prompt = text_prompt
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
        save_message("user",prompt)
        with st.chat_message("assistant"):
            with st.spinner("AI soch raha hai..."):
                try:
                    client = genai.Client(api_key=API_KEY)
                    models_to_try =[
                        "gemini-3.5-glash-lite",
                        "gemini-3.1-flash-lite",
                        "gemini-2.5-flash-lite",
                        "gemini-1.5-flash"
                    ]
                    response = None
                    last_error = None
                    history = load_messages()
                    gemini_history = []
                    for msg in history:
                        role = "user" if msg["role"] == "user" else "model"
                        gemini_history.append({"role": role, "parts": [{"text": msg ["content"]}]})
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
                        st.markdown(f"'''text\n{response.text}\n'''")
                        save_message("assistant", response.text)
                    else:
                        st.error (f"\saare models busy hain.Thodi der baad try karein:{last_error}")
                except Exception as e:
                    st. error(F"error aya:{e}")




                    












