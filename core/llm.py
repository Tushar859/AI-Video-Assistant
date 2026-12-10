import os
from langchain_groq import ChatGroq

# Groq free tier. Change the model in .env via GROQ_MODEL if needed.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def get_llm(temperature: float = 0.3):
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", GROQ_MODEL),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_retries=3,
    )
