import time
import sys

sys.path.append("..")

import base64
import numpy as np
import streamlit as st
from PIL import Image
from io import BytesIO
from src.callbacks import LoggingCallbackHandler
from chatbot import create_chatbot

st.title("RAG Chatbot for a Shopping Mall")
st.divider()

if "message" not in st.session_state:
    st.session_state["message"] = [{"role": "assistant", "content": "Hello! I'm an AI chatbot. How can I help you?"}]

if "chatbot" not in st.session_state:
    st.session_state["chatbot"] = create_chatbot()

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# create the user input widget
prompt = st.chat_input()

# Create the file uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption="Uploaded Image")

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    response_messages = []
    with st.spinner("AI chatbot is thinking..."):
        if uploaded_file is not None:

            def encode_image_base64(image):
                try:
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    image = Image.open(BytesIO(file_bytes))
                    max_size = (2000, 2000)
                    image.thumbnail(max_size, Image.Resampling.LANCZOS)

                    buffer = BytesIO()
                    image.convert("RGB").save(buffer, format="JPEG")
                    resized_image_data = buffer.getvalue()

                    encoded_image = base64.b64encode(resized_image_data)
                    decoded_image = encoded_image.decode("utf8")
                    return decoded_image
                except Exception as e:
                    print(e)
                return None

            response = st.session_state["chatbot"].invoke(
                # if you want to use image, you can send image and question
                {
                    "image": encode_image_base64(uploaded_file),
                    "question": prompt,
                },
                config={
                    "configurable": {
                        "user_id": "123",
                        "conversation_id": "1",
                        "retriever": "hybrid",
                    },
                    "callbacks": [LoggingCallbackHandler()],
                },
            )
        else:
            response = st.session_state["chatbot"].invoke(
                prompt,
                config={
                    "configurable": {
                        "user_id": "123",
                        "conversation_id": "1",
                        "retriever": "text",
                        "prompt": "question",
                    },
                    "callbacks": [LoggingCallbackHandler()],
                },
            )

        def capture(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)

                for char in chunk:
                    time.sleep(0.01)
                    yield char

        st.chat_message("assistant").write_stream(capture(response, response_messages))
        st.session_state["message"].append({"role": "assistant", "content": response})
        st.rerun()
