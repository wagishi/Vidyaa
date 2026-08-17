import streamlit as st

st.set_page_config(
    page_title="VIDYA AI",
    page_icon="🤖",
    layout="wide"
)

st.title("Vidya AI")
st.subheader("Human-Like AI School Assistant")

st.write(
    "Welcome to VIDYA AI — your intelligent school assistant."
)

role = st.selectbox(
    "Select your role",
    [
        "Student",
        "Parent",
        "Teacher",
        "Principal"
    ]
)

st.write(f"Selected role: **{role}**")

message = st.chat_input(
    "Ask VIDYA AI something..."
)

if message:
    st.chat_message("user").write(message)

    st.chat_message("assistant").write(
        "Hello! I am VIDYA AI. My AI brain is coming soon. 🤖"
    )