from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)

chat_history = []

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))   # convert it into a human message 

    result = model.invoke(chat_history)

    chat_history.append(AIMessage(content=result.content))  # convert it into a AI message

    print("AI:", result.content)

print(chat_history)