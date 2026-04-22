import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

gpt_model = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY")
)

llama_model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}")
])

def get_answer(question, model_type):

    if model_type == "GPT OSS":
        chain = prompt | gpt_model
    else:
        chain = prompt | llama_model

    return chain.invoke({"question": question}).content


st.set_page_config(page_title="Q&A Chatbot", layout="centered")

st.title("Unified Q&A Chatbot")
st.write("Ask anything and compare models")

model_choice = st.selectbox(
    "Select Model",
    ["GPT OSS", "Llama 3"]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.chat_input("Type your question")

if user_input:
    st.session_state.messages.append(("You", user_input))

    response = get_answer(user_input, model_choice)

    st.session_state.messages.append(("Bot", response))

for sender, msg in st.session_state.messages:
    if sender == "You":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)