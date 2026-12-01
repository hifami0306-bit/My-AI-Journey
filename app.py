import  streamlit as st # type: ignore
from google import genai
st.set_page_config(page_title="my Ai bot", page_icon="talha.jpg.jpeg")
with st.sidebar:
    st.image("talha.jpg", width=150)
    st.title("Muhammad Talha")
    st.write("Welcome to my  first AI Integration project.I am learning Python and AI")
    st.write("---")
    if st.button("Clear Chat",icon=":material/delete:",use_container_width=True):
        st.session_state.messages = []
        st.rerun()
import os
image_path = os.path.join(os.path.dirname(__file__), "talha.jpg")
st.image(image_path,width=150)
st.title(" My First AI Chatbot")
st.write("This is my first AI Project ha . Aap yahan kuch bhi pooch sakte hain!")
API_KEY = st.secrets ["API_KEY"]
if "messages" not in st.session_state:
       st.session_state.messages  = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
if prompt := st.chat_input("apna sawal likhein..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("assistant"):
        with st.spinner("AI soch raha hai.."):
            try:
                client = genai.Client(api_key=API_KEY)
                models_to_try =[
                    "gemini-3.5-flash-lite",
                    "gemini-3.1-flash-lite",
                    "gemini-2.5-flash-lite",
                     "gemini-1.5-flash"]
                response = None
                last_error = None
                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content(
                            model =model_name,
                            contents=prompt
                        )
                        break
                    except Exception as e :
                        last_error = e
                        continue
                if response:
                    st.markdown(f"'''text\n{response.text}\n'''")
                    st.session_state.messages.append({"role": "assistant", "content": response.text})
                else:
                    st.error(f"saare models busy hain. thodi der baad try karein. Error:{last_error}")
            except Exception as e :
                st.error(f"error aya: {e}")  
                

            


