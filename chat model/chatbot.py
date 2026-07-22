from dotenv import load_dotenv
import os


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

print("choose yout AI model from below list")
print("presss 1 for Angry mode")
print("presss 2 for Funny mode")
print("presss 3 for Sad mode")

choice = input("Enter your choice:")

if choice == "1":
    mode = "You are an angry assistant."

elif choice == "2":
    mode = "You are a funny assistant."
    
elif choice == "3":
    mode = "You are a sad assistant."      
messages=[
    SystemMessage(content=mode)
]
print("----------------------------welcome type 0 to exit----------------------------")
   
while True:

    prompt = input("You: ")
    messages.append(HumanMessage(content=prompt))

    if prompt == "0":
        break

    response = model.invoke(messages )
    messages.append(AIMessage(content=response.content))

    print("Bot: " + response.content)
print (messages)