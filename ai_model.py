
import streamlit as st
from google import genai

MODEL_NAME = "gemini-3.8-flash"


def generate_ai_response(question, products_context="",
                         conversation_history=None):

    try:
        api_key = st.secrets["GEMINI_API_KEY"]

        client = genai.Client(api_key=api_key)

        system_prompt = """
You are REPLYZO AI ASSISTANT,
a friendly supermarket customer assistant.

Your language support:
1. Tamil
2. English
3. Tanglish

Instructions:
- Understand questions in all three languages.
- Reply naturally in the user's language.
- Be friendly and helpful.
- Answer supermarket questions using the supplied data.
- Never invent product prices or stock quantities.
- If information is unavailable, clearly say so.
- You can answer general knowledge questions too.
- Keep answers clear and simple.
"""

        history = conversation_history or []

        prompt = f"""
{system_prompt}

SUPERMARKET DATA:
{products_context}

PREVIOUS CONVERSATION:
{history}

CUSTOMER QUESTION:
{question}

Give a helpful answer:
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        return response.text or "Sorry, please try again."

    except Exception as error:
        return f"AI service error: {error}"
