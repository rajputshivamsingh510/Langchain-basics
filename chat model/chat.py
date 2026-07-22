from dotenv import load_dotenv
import os


from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

response= model.invoke("Who  is  india's prime minister?")

print(response.content)