import streamlit as st
from google import genai
import speech_recognition as sr
import sqlite3

from chatbot import API_KEY
def init_db():
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute(''' CREATE TABLE IF NOT EXISTS messages (role TEXT,content TEXT)''')
    conn.commit()
    conn.close()
def save_message(role,content):
    conn = sqlite3.connect('chat_history.db')
    c = conn.cursor()
    c.execute("INSERT INTO  messages VALUES (??)",(role,content))
    conn.commit()
    conn.close()
def load_message():
    conn =sqlite3.connect('chat_history.db')
    c= conn.cursor()
    c.execute("SELECT role, content FROM messsages")
    rows = c.fetchall()
    conn.close()
    return [{"role": r," content": c} for r, c in rows]
def clear_messages():
    conn =sqlite3.connect('chat_history.db')
    c =conn.cursor()
    c.execute("DELETE FROM messages")
    conn.autocommitconn.close()
init_db()
st.set_page_config(page_title="My AI Bot", page_icon="talha.jpg",layout="centered")
with st.siderbar:
    st.image("talha.jpg", width=150)
    st.title("Muhammad Talha")
    st.write("Welcome to my First AI Integration project.I am learning Python and AI!")
    st.write("---")
    if st.button("clear chat",icon=":material/delete:", use_container_with=True):
        clear_messages()
        st.rerun()
API-KEY = st.secrets["API_key"]
st.title("My first AI Chatbot")
st.write("yeah mera pehla AI project hai.Aap yahan type karke ya bol kar swal pooch sakte hain!")
messages = load_message()
for message in messages :
    with st.chat_message(message ["role"]):
        st.markdown(message["content"])
st.write ("**Ya phir bol kar sqwal poochhein:**")
audio_value =st.audio_input("Record karein...")
prompt = None
if audio_value:
    r = sr.Recognizer()
    with sr.AudioFile(audio_value) as source:
        audio_data =r.record(source)
        try:
            st.info("awaaz ko text mein badla ja raha hai..")
            text =r.recognize_google(audio_data,language='ur-pk')
            st.success(f"aap ne kaha : {text}")
            prompt = text
        except sr.UnknowValueError:
            st.error("Awaaz samajh nahi aayi, dobara koshish karein.")
        except sr.RequestError:
            st.error("Internet connection check karein.")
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
                    client = genai.client(api_key=API_KEY)
                    models_to_try =[
                        "gemini-3.5-glash-lite",
                        "gemini-3.1-flash-lite",
                        "gemini-2.5-flash-lite",
                        "gemini-1.5-flash"
                    ]
                    response = None
                    last_error = None
                    history = load_message()
                    gemini_history = []
                    for msg in history:
                        role = "user" if msg["role"] == "user" else "model"
                        gemini_history.append({"role": role, "parts": [{"text": msg ["content"]}]})
                    for model_name in models_to_try:
                        try:
                            response = client.modls.generate_content(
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




                    












