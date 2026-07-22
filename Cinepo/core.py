
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


prompt =ChatPromptTemplate.from_messages(
("system",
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
)


para = input("Enter the movie paragraph: ")


final_prompt = prompt.invoke(
 {"paragraph": para}
)


response= model.invoke(final_prompt)


print(response.content)
