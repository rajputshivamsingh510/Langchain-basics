import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

try:
    from google.api_core.exceptions import ResourceExhausted  # type: ignore[import]
except ImportError:
    ResourceExhausted = Exception

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
# Explicitly locate .env relative to THIS file, so it's found no matter
# what directory the app is launched from.
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

st.set_page_config(page_title="Mood Assistant", page_icon="🤖", layout="centered")

MODES = {
    "😊 Funny": "You are a funny assistant.",
    "😠 Angry": "You are an angry assistant.",
    "😢 Sad": "You are a sad assistant.",
}
DEFAULT_MODE = "😊 Funny"


@st.cache_resource
def get_model():
    """Create the model once and cache it across reruns/sessions."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error(
            "GOOGLE_API_KEY is not set. Add it to a .env file locally, "
            "or to your deployment platform's secrets/environment variables."
        )
        st.stop()
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)


model = get_model()

# ---------------------------------------------------------------------------
# Session state (chat history + mode persist per browser session)
# ---------------------------------------------------------------------------
if "mode" not in st.session_state:
    st.session_state.mode = DEFAULT_MODE

if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content=MODES[st.session_state.mode])]

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title(f"🤖 {st.session_state.mode.split(' ', 1)[1]} Assistant")
st.caption("Powered by Gemini 2.5 Flash · LangChain")

with st.sidebar:
    st.subheader("Settings")

    selected_mode = st.selectbox(
        "Choose assistant mode",
        options=list(MODES.keys()),
        index=list(MODES.keys()).index(st.session_state.mode),
    )

    # If the mode changed, reset the conversation with the new system prompt
    if selected_mode != st.session_state.mode:
        st.session_state.mode = selected_mode
        st.session_state.messages = [SystemMessage(content=MODES[selected_mode])]
        st.rerun()

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = [
            SystemMessage(content=MODES[st.session_state.mode])
        ]
        st.rerun()

# Render chat history (skip the system message)
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# Chat input box (auto-clears after submit, handles Enter key)
prompt = st.chat_input("Type your message...")

if prompt:
    # Show user message immediately
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and show model response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = model.invoke(st.session_state.messages)
                    st.markdown(response.content)
                    st.session_state.messages.append(
                        AIMessage(content=response.content)
                    )
                    break
                except ResourceExhausted:
                    if attempt < max_retries - 1:
                        wait = 5 * (attempt + 1)
                        st.info(
                            f"Rate limit hit, retrying in {wait}s "
                            f"(attempt {attempt + 1}/{max_retries})..."
                        )
                        time.sleep(wait)
                    else:
                        st.error(
                            "You've hit the Gemini API free-tier rate limit. "
                            "Wait a bit before sending another message, or "
                            "check your quota at https://ai.dev/rate-limit."
                        )
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
                    break