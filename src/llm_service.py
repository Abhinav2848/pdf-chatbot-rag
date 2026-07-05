from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, MODEL_NAME


def load_llm():
    """
    Load the Gemini LLM
    """

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key="GOOGLE_API_KEY",
        temperature=0
    )

    return llm