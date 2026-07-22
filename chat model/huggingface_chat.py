from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct" ,
    temperature=0.7,
    max_new_tokens=256,
)
model = ChatHuggingFace(llm=llm)

response= model.invoke("Who is India's prime minister?")

print(response.content)