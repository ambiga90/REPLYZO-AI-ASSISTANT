
import json
import os
import re
from difflib import SequenceMatcher

from database import load_products


# -----------------------------------------
# TRAINING DATA FILE
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAINING_FILE = os.path.join(
    BASE_DIR,
    "training_data.json"
)


# -----------------------------------------
# LOAD TRAINING DATA
# -----------------------------------------

def load_training_data():

    if not os.path.exists(TRAINING_FILE):
        print("Training data file not found.")
        return []

    try:
        with open(
            TRAINING_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return data.get("questions", [])

    except Exception as error:

        print("Training Error:", error)
        return []


# -----------------------------------------
# TEXT NORMALIZATION
# -----------------------------------------

def normalize_text(text):

    text = str(text).lower().strip()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text


# -----------------------------------------
# SIMILARITY CALCULATION
# -----------------------------------------

def calculate_similarity(user_question, training_question):

    user_text = normalize_text(user_question)

    training_text = normalize_text(training_question)

    if not user_text or not training_text:
        return 0

    if user_text == training_text:
        return 1.0

    similarity = SequenceMatcher(
        None,
        user_text,
        training_text
    ).ratio()

    user_words = set(user_text.split())
    training_words = set(training_text.split())

    if user_words and training_words:

        common = user_words.intersection(training_words)

        word_score = (
            len(common) /
            max(len(user_words), len(training_words))
        )

        similarity = max(
            similarity,
            word_score * 0.9
        )

    return similarity


# -----------------------------------------
# FIND MATCHING TRAINING QUESTION
# -----------------------------------------

def find_training_match(user_question):

    training_data = load_training_data()

    best_match = None
    best_score = 0

    for item in training_data:

        questions = item.get("question", [])

        for training_question in questions:

            score = calculate_similarity(
                user_question,
                training_question
            )

            if score > best_score:

                best_score = score

                best_match = item

    if best_match and best_score >= 0.65:

        return {
            "product": best_match.get("product"),
            "answer_type": best_match.get("answer_type"),
            "score": best_score
        }

    return None


# -----------------------------------------
# GET LIVE PRODUCT INFORMATION
# -----------------------------------------

def get_live_product_answer(product_name, answer_type):

    df = load_products()

    if df.empty:
        return "Sorry, product database is unavailable."

    result = df[
        df["Product_Name"].astype(str).str.lower()
        == str(product_name).lower()
    ]

    if result.empty:

        return "Sorry, this product was not found."

    product = result.iloc[0]

    name = product["Product_Name"]

    price = float(product["Price"])

    stock = int(product["Stock"])

    offer = str(product["Offer"])

    category = str(product["Category"])

    description = str(product["Description"])

    # PRICE

    if answer_type == "price":

        return f"{name} price is ₹{price:,.2f}."

    # STOCK

    elif answer_type == "stock":

        if stock == 0:
            return f"Sorry, {name} is currently out of stock."

        elif stock <= 10:
            return f"{name} has only {stock} items available. Low stock!"

        return f"Yes! {name} is available. Current stock: {stock}."

    # OFFER

    elif answer_type == "offer":

        if offer == "0%" or offer == "0":

            return f"Sorry, there is no current offer on {name}."

        return f"Great! {name} has a {offer} discount."

    # CATEGORY

    elif answer_type == "category":

        return f"{name} belongs to the {category} category."

    # DESCRIPTION

    elif answer_type == "description":

        return f"{name}: {description}. Price: ₹{price:,.2f}."

    return None


# -----------------------------------------
# MAIN TRAINING ENGINE
# -----------------------------------------

def answer_training_question(user_question):

    match = find_training_match(user_question)

    if not match:
        return None

    answer = get_live_product_answer(
        match["product"],
        match["answer_type"]
    )

    return answer
