from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embeddings= HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

vector = embeddings.embed_query("I am living in pathankot city of punjab")

print(vector[:5])