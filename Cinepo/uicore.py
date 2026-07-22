import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# -------------------- Page Config --------------------

st.set_page_config(
    page_title="🎬 Movie Information Extractor",
    page_icon="🎬",
    layout="wide"
)

# -------------------- Load Environment --------------------

load_dotenv()

# -------------------- Model --------------------

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# -------------------- Prompt --------------------

prompt = ChatPromptTemplate.from_messages(
[
(
"system",
"""
You are an expert Movie Information Extraction Assistant.

Your task is to carefully read the provided movie paragraph and extract the most useful information.

Guidelines:
- Return ONLY the requested information.
- Do NOT add explanations or extra commentary.
- Do NOT make up information that is not explicitly mentioned.
- If any information is unavailable, write "NULL".
- Keep the plot concise (3-5 lines maximum).
- Keep the summary short (2-3 lines).
- Separate multiple items with commas.
- Preserve names exactly as written.

Output Format:

Movie Title:
Release Year:
Genre:
Director:
Main Cast:
Writer:
Producer:
Music Composer:
Language:
Country:

Setting/Location:

Plot:

Themes:

Mood/Tone:

Target Audience:

Ratings:
- Source:
- Value:

Awards:

Notable Features:

Short Summary:
"""
),
(
"human",
"""
Extract information from the following movie paragraph.

Movie Paragraph:

{paragraph}
"""
)
]
)

# -------------------- Title --------------------

st.title("🎬 Movie Information Extraction Assistant")
st.markdown(
    "Extract structured movie information using **LangChain + Gemini 2.5 Flash**."
)

st.divider()

# -------------------- Input --------------------

paragraph = st.text_area(
    "Movie Description",
    height=250,
    placeholder="Paste the movie paragraph here..."
)

col1, col2 = st.columns(2)

extract = col1.button(
    "🚀 Extract Information",
    use_container_width=True
)

clear = col2.button(
    "🗑 Clear",
    use_container_width=True
)

if clear:
    st.rerun()

# -------------------- Processing --------------------

if extract:

    if paragraph.strip() == "":
        st.warning("Please enter a movie paragraph.")
    else:

        with st.spinner("Analyzing movie..."):

            chain = prompt | model

            response = chain.invoke(
                {
                    "paragraph": paragraph
                }
            )

        st.success("Extraction Completed!")

        st.divider()

        st.subheader("📄 Extracted Information")

        st.text(response.content)