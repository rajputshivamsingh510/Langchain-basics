import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import Optional, List

# ---------------------- PAGE CONFIG ----------------------

st.set_page_config(
    page_title="🎬 Movie Information Extractor",
    page_icon="🎬",
    layout="wide"
)

# ---------------------- LOAD ENV ----------------------

load_dotenv()

# ---------------------- PYDANTIC MODEL ----------------------

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

# ---------------------- MODEL ----------------------

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# ---------------------- PROMPT ----------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert movie information extraction assistant.

Extract movie information from the paragraph.

{format_instructions}
"""
        ),
        (
            "human",
            "{paragraph}"
        )
    ]
)

# ---------------------- UI ----------------------

st.title("🎬 Movie Information Extractor")
st.write("Extract structured movie information using **Gemini + LangChain + Pydantic**.")

paragraph = st.text_area(
    "Movie Paragraph",
    height=250,
    placeholder="Paste the movie description here..."
)

col1, col2 = st.columns(2)

extract = col1.button("🚀 Extract Information", use_container_width=True)
clear = col2.button("🗑 Clear", use_container_width=True)

if clear:
    st.rerun()

# ---------------------- EXTRACTION ----------------------

if extract:

    if paragraph.strip() == "":
        st.warning("Please enter a movie paragraph.")
        st.stop()

    with st.spinner("Analyzing movie..."):

        chain = prompt | model | parser

        movie = chain.invoke(
            {
                "paragraph": paragraph,
                "format_instructions": parser.get_format_instructions()
            }
        )

    st.success("Extraction Complete!")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎥 Basic Information")

        st.metric("Movie Title", movie.title)
        st.metric("Release Year", movie.release_year)
        st.metric("Rating", movie.rating)

        st.write("### 🎭 Director")
        st.info(movie.director)

    with col2:
        st.subheader("🎬 Genres")

        for g in movie.genre:
            st.badge(g)

        st.write("### 👥 Cast")

        for actor in movie.cast:
            st.write(f"• {actor}")

    st.divider()

    st.subheader("📝 Summary")

    st.write(movie.summary)

    st.divider()

    st.subheader("📦 Raw Extracted Object")

    st.json(movie.model_dump())