
import os
import streamlit as st
from google import genai


def get_api_key():
    """Read Gemini API key securely."""

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")

        if api_key:
            return str(api_key).strip()

        general = st.secrets.get("general", {})
        api_key = general.get("GEMINI_API_KEY")

        if api_key:
            return str(api_key).strip()

    except Exception as error:
        print("Secrets Error:", repr(error))

    return os.getenv("GEMINI_API_KEY", "").strip()


def generate_ai_response(
    question,
    products_context="",
    conversation_history=None
):
    """Generate Tamil, English and Tanglish responses."""

    api_key = get_api_key()

    if not api_key:
        return (
            "API KEY NOT FOUND. "
            "Please check Streamlit Secrets."
        )

    if conversation_history is None:
        conversation_history = []

    try:
        client = genai.Client(api_key=api_key)

        history_text = ""

        for message in conversation_history:
            role = message.get("role", "user")
            content = message.get("content", "")

            if content:
                history_text += f"\n{role}: {content}"

        prompt = f"""
You are REPLYZO AI ASSISTANT.

You are a friendly supermarket customer assistant.

Understand and respond in:
1. Tamil
2. English
3. Tanglish

RULES:
- Reply in the customer's language.
- Be polite and helpful.
- Give beginner-friendly answers.
- Never invent product prices or stock.
- Use the available product data.
- Never claim an order is placed without confirmation.
- Do not reveal confidential information.

PRODUCT DATA:
{products_context}

CONVERSATION HISTORY:
{history_text}

CUSTOMER QUESTION:
{question}

Give a helpful answer.
"""

        print("Gemini request started...")

        response = client.models.generate_content(
           model="gemini-3.5-flash-lite",
            contents=prompt
        )

        answer = response.text

        if answer and answer.strip():
            print("Gemini response successful.")
            return answer.strip()

        return "Gemini returned an empty response. Please try again."

    except Exception as error:

        error_type = type(error).__name__
        error_details = str(error)

        # Hide API key if it appears in error details.
        error_details = error_details.replace(
            api_key, "[HIDDEN]"
        )

        print("GEMINI API ERROR:", error_type)
        print("ERROR DETAILS:", error_details)

        # Temporary diagnostic message for chatbot testing.
        return (
            "REPLYZO GEMINI ERROR\n\n"
            f"Error Type: {error_type}\n\n"
            f"Error Details: {error_details[:1000]}"
        )
