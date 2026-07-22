from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

#incase you want to embed a query
# vector = embeddings.embed_query("I am living in pathankot city of punjab state in india." )
# print(vector[:5])

#incase you want to embed a document
text=[
    "Hello this is Shivam Singh."
    "I am living in pathankot city of punjab state in india."
    "I am a software engineer."
    ]

vector = embeddings.embed_documents(text)

print(vector[0][:5])

