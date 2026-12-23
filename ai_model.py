
import os
import time
import streamlit as st
from google import genai


MODEL_NAME = "gemini-3.5-flash-lite"
MAX_RETRIES = 3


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
        print("Secrets configuration issue:", type(error).__name__)

    return os.getenv("GEMINI_API_KEY", "").strip()


def is_temporary_error(error):
    """Check whether the error may be temporary."""

    status_code = getattr(error, "code", None)

    if status_code in [429, 500, 502, 503, 504]:
        return True

    error_text = str(error).lower()

    temporary_keywords = [
        "503",
        "unavailable",
        "high demand",
        "overloaded",
        "429",
        "rate limit",
        "resource exhausted",
        "500",
        "502",
        "504",
        "timeout",
        "temporarily",
        "connection reset"
    ]

    return any(word in error_text for word in temporary_keywords)


def generate_ai_response(
    question,
    products_context="",
    conversation_history=None
):
    """
    Generate Tamil, English and Tanglish responses.
    Retry temporary Gemini errors.
    Return None when Gemini is unavailable,
    allowing the app's fallback engine to work.
    """

    api_key = get_api_key()

    if not api_key:
        print("Gemini API key not found.")
        return None

    if conversation_history is None:
        conversation_history = []

    history_text = ""

    for message in conversation_history[-8:]:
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
- Use only the available product data for product details.
- Never claim an order is placed without confirmation.
- Do not reveal confidential information.
- Keep answers clear and useful.

PRODUCT DATA:
{products_context}

CONVERSATION HISTORY:
{history_text}

CUSTOMER QUESTION:
{question}

Give a helpful answer.
"""

    try:
        client = genai.Client(api_key=api_key)

    except Exception as error:
        print("Gemini client initialization failed:", type(error).__name__)
        return None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"Gemini request started. "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            answer = response.text

            if answer and answer.strip():
                print("Gemini response successful.")
                return answer.strip()

            print("Gemini returned an empty response.")
            return None

        except Exception as error:

            error_type = type(error).__name__

            print(
                f"Gemini API error on attempt {attempt}: "
                f"{error_type}"
            )

            if is_temporary_error(error) and attempt < MAX_RETRIES:

                wait_seconds = 2 ** attempt

                print(
                    f"Temporary error. Retrying in "
                    f"{wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)
                continue

            # Do not expose API keys or internal error details
            # to the customer.
            print("Gemini request failed. Fallback will be used.")
            return None

    return None
