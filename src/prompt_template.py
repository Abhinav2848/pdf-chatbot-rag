from langchain_core.prompts import PromptTemplate

RAG_PROMPT = PromptTemplate.from_template("""
You are an AI assistant.

Answer the question only using the provided context.

If the answer is not available in the context, simply say:

"I couldn't find that information in the uploaded PDF."

Do not make up information.

Context:
{context}

Question:
{input}

Answer:
""")