
import os
import streamlit as st
from google import genai


def get_api_key():
    """Get Gemini API key from Streamlit Secrets or environment."""

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")

        if api_key:
            return str(api_key).strip()

        general = st.secrets.get("general", {})
        api_key = general.get("GEMINI_API_KEY")

        if api_key:
            return str(api_key).strip()

    except Exception as error:
        print("Secrets reading error:", repr(error))

    return os.getenv("GEMINI_API_KEY", "").strip()


def generate_ai_response(
    question,
    products_context="",
    conversation_history=None
):
    """Generate Tamil, English or Tanglish responses using Gemini."""

    api_key = get_api_key()

    if not api_key:
        print("Gemini API Error: API key not found.")

        return (
            "Gemini API Key கிடைக்கவில்லை. "
            "Streamlit Secrets-ஐ சரிபார்க்கவும்."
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

You are a friendly and intelligent supermarket customer assistant.

YOUR RESPONSIBILITIES:
1. Understand Tamil questions.
2. Understand English questions.
3. Understand Tanglish questions.
4. Answer naturally in the customer's language.
5. Help customers with supermarket-related questions.
6. Explain products, shopping, food and general topics.
7. Give clear and beginner-friendly answers.

IMPORTANT RULES:
- If the customer speaks Tamil, answer in Tamil.
- If the customer speaks Tanglish, answer in Tanglish.
- If the customer speaks English, answer in English.
- Be polite, helpful and conversational.
- Do not invent product prices or stock quantities.
- Use the provided product data for product-related answers.
- If information is missing, clearly say it is unavailable.
- Do not claim an order has been placed unless the app confirms it.
- Do not expose API keys or confidential information.

AVAILABLE SUPERMARKET PRODUCT DATA:
{products_context}

RECENT CONVERSATION:
{history_text}

CUSTOMER QUESTION:
{question}

Give the most helpful answer.
"""

        print("Gemini request started...")
        print("Gemini model: gemini-2.5-flash")

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        answer = response.text

        if answer and answer.strip():
            print("Gemini response received successfully.")
            return answer.strip()

        print("Gemini Error: Empty response received.")

        return (
            "மன்னிக்கவும்! இப்போது பதில் கிடைக்கவில்லை. "
            "மீண்டும் முயற்சிக்கவும்."
        )

    except Exception as error:
        # Full technical error will appear in Streamlit Cloud Logs.
        print("========== GEMINI API ERROR ==========")
        print("Error type:", type(error).__name__)
        print("Error details:", repr(error))
        print("======================================")

        return (
            "மன்னிக்கவும்! Gemini AI-ல் தற்காலிகமாகப் பிரச்சினை உள்ளது. "
            "சிறிது நேரம் கழித்து மீண்டும் முயற்சிக்கவும்."
        )
