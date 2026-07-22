from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from typing import Optional,List
from langchain_core.output_parsers import PydanticOutputParser

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt =ChatPromptTemplate.from_messages([
    ('system', """
Extract movie information from the given paragraph.
{format_instructions}
"""),
(
'human',"{paragraph}"
)
]
)

para = input("Enter the movie paragraph: ")

final_prompt = prompt.invoke(
    {
     "paragraph": para,
     "format_instructions": parser.get_format_instructions()
     }
)

response= model.invoke(final_prompt)

print(response.content)