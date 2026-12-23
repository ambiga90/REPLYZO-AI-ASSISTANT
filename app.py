import os
import json
import re
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from database import (
    load_products,
    search_product,
    get_total_products,
    get_total_stock,
    get_offers,
    get_stock_status,
    get_product_price,
)

try:
    from ai_model import generate_ai_response
except Exception:
    generate_ai_response = None

try:
    from training_engine import answer_training_question
except Exception:
    answer_training_question = None


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="REPLYZO AI ASSISTANT",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #6C63FF;
    }
    .subtitle {
        color: gray;
        font-size: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">🛒 REPLYZO AI ASSISTANT</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">Smart Supermarket Customer Assistant</div>',
    unsafe_allow_html=True,
)


# =========================================================
# DATABASE
# =========================================================

df = load_products()

if df.empty:
    st.error(
        "Database not found or empty. "
        "Please check data/supermarket.csv."
    )
    st.stop()

df = df.copy()

required_columns = [
    "Product_ID",
    "Product_Name",
    "Category",
    "Price",
    "Stock",
    "Offer",
    "Description",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "Missing columns: " + ", ".join(missing_columns)
    )
    st.stop()

df["Product_ID"] = df["Product_ID"].astype(str)
df["Product_Name"] = df["Product_Name"].astype(str)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
).fillna(0)

df["Stock"] = pd.to_numeric(
    df["Stock"], errors="coerce"
).fillna(0).astype(int)

df["Offer"] = df["Offer"].fillna("0%").astype(str)
df["Category"] = df["Category"].fillna("").astype(str)
df["Description"] = df["Description"].fillna("").astype(str)


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "messages": [],
    "cart": {},
    "orders": [],
    "last_order": None,
    "pending_chat_order": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# COMMON SETTINGS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")

ORDER_COLUMNS = [
    "order_id",
    "order_date",
    "customer_name",
    "mobile",
    "address",
    "total",
    "items",
    "status",
    "payment_method",
    "payment_status",
]


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def money(value):
    return f"₹{float(value):,.2f}".replace(".00", "")


def normalize_text(value):
    value = str(value).lower().strip()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value)


def get_product_by_id(product_id):
    result = df[
        df["Product_ID"].astype(str) == str(product_id)
    ]

    return None if result.empty else result.iloc[0].to_dict()


def product_record(product_name):
    result = df[
        df["Product_Name"].astype(str).str.lower()
        == str(product_name).lower()
    ]

    return None if result.empty else result.iloc[0].to_dict()


def get_image_path(product_name, product_id=None):

    image_map = {
        "rice 5kg": "P001",
        "sugar 1kg": "P002",
        "oil 1l": "P003",
        "cooking oil 1l": "P003",
        "milk 1l": "P004",
        "biscuits": "P005",
        "soap": "P006",
        "shampoo": "P007",
        "tea powder 250g": "P008",
        "coffee 200g": "P009",
        "toothpaste": "P010",
        "wheat flour 1kg": "P011",
        "detergent 1kg": "P012",
        "eggs 12pcs": "P013",
        "apple 1kg": "P014",
        "banana 1kg": "P015",
    }

    image_dir = os.path.join(BASE_DIR, "images")

    image_stem = image_map.get(
        str(product_name).strip().lower()
    )

    stems = [image_stem]

    if product_id is not None:
        stems.append(str(product_id))

    for stem in stems:

        if not stem:
            continue

        for extension in [
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        ]:

            path = os.path.join(
                image_dir,
                stem + extension,
            )

            if os.path.exists(path):
                return path

    return None


def get_offer_percent(offer_text):

    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*%\s*",
        str(offer_text),
    )

    if not match:
        return None

    percentage = float(match.group(1))

    if percentage <= 0 or percentage >= 100:
        return None

    return percentage


def discounted_price(product):

    percentage = get_offer_percent(
        product.get("Offer", "0%")
    )

    if percentage is None:
        return None

    return float(product["Price"]) * (
        1 - percentage / 100
    )


# =========================================================
# ORDER DATABASE
# =========================================================

def load_saved_orders():

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(ORDERS_FILE):
        return pd.DataFrame(columns=ORDER_COLUMNS)

    try:

        saved = pd.read_csv(
            ORDERS_FILE,
            dtype=str,
            keep_default_na=False,
        )

        for column in ORDER_COLUMNS:

            if column not in saved.columns:
                saved[column] = ""

        saved = saved[ORDER_COLUMNS]

        saved["payment_method"] = (
            saved["payment_method"]
            .replace("", "Not recorded")
        )

        saved["payment_status"] = (
            saved["payment_status"]
            .replace("", "Not paid - demo")
        )

        return saved

    except Exception as error:

        st.error(f"Order database error: {error}")

        return pd.DataFrame(columns=ORDER_COLUMNS)


def save_order(order):

    os.makedirs(DATA_DIR, exist_ok=True)

    orders_df = load_saved_orders()

    order_id = str(order["order_id"])

    if not orders_df.empty:

        if (
            orders_df["order_id"].astype(str)
            == order_id
        ).any():

            raise ValueError(
                "This Order ID already exists."
            )

    row = {
        "order_id": order_id,
        "order_date": order["order_date"],
        "customer_name": order["customer_name"],
        "mobile": order["mobile"],
        "address": order["address"],
        "total": float(order["total"]),
        "items": json.dumps(
            order["items"],
            ensure_ascii=False,
        ),
        "status": order.get("status", "Pending"),
        "payment_method": order.get(
            "payment_method", "Not selected"
        ),
        "payment_status": order.get(
            "payment_status", "Not paid - demo"
        ),
    }

    updated = pd.concat(
        [
            orders_df,
            pd.DataFrame([row]),
        ],
        ignore_index=True,
    )

    temp_file = ORDERS_FILE + ".tmp"

    updated[ORDER_COLUMNS].to_csv(
        temp_file,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temp_file, ORDERS_FILE)


def update_saved_order_status(order_id, new_status):

    orders_df = load_saved_orders()

    if orders_df.empty:
        return False

    matches = (
        orders_df["order_id"].astype(str)
        == str(order_id)
    )

    if not matches.any():
        return False

    orders_df.loc[matches, "status"] = new_status

    temp_file = ORDERS_FILE + ".tmp"

    orders_df[ORDER_COLUMNS].to_csv(
        temp_file,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(temp_file, ORDERS_FILE)

    return True


def format_order_items(items_value):

    try:

        items = (
            json.loads(items_value)
            if isinstance(items_value, str)
            else items_value
        )

        if not isinstance(items, dict):
            return str(items_value)

        readable = []

        for product_id, quantity in items.items():

            product = get_product_by_id(product_id)

            name = (
                product["Product_Name"]
                if product
                else f"Product {product_id}"
            )

            readable.append(
                f"{name} × {quantity}"
            )

        return ", ".join(readable)

    except Exception:

        return str(items_value)


# =========================================================
# PRODUCT ALIASES
# =========================================================

ALIASES = {
    "arisi": "Rice 5kg",
    "rice": "Rice 5kg",
    "சாதம்": "Rice 5kg",
    "அரிசி": "Rice 5kg",

    "sakkarai": "Sugar 1kg",
    "sugar": "Sugar 1kg",
    "சர்க்கரை": "Sugar 1kg",

    "ennai": "Oil 1L",
    "oil": "Oil 1L",
    "எண்ணெய்": "Oil 1L",

    "paal": "Milk 1L",
    "milk": "Milk 1L",
    "பால்": "Milk 1L",

    "biscuit": "Biscuits",
    "biscuits": "Biscuits",
    "பிஸ்கட்": "Biscuits",

    "soap": "Soap",
    "சோப்பு": "Soap",

    "shampoo": "Shampoo",
    "ஷாம்பு": "Shampoo",

    "tea": "Tea Powder 250g",
    "tea powder": "Tea Powder 250g",

    "coffee": "Coffee 200g",
    "காபி": "Coffee 200g",

    "toothpaste": "Toothpaste",
    "பற்பசை": "Toothpaste",

    "wheat": "Wheat Flour 1kg",
    "wheat flour": "Wheat Flour 1kg",
    "godhumai maavu": "Wheat Flour 1kg",

    "detergent": "Detergent 1kg",
    "washing powder": "Detergent 1kg",

    "egg": "Eggs 12pcs",
    "eggs": "Eggs 12pcs",
    "முட்டை": "Eggs 12pcs",

    "apple": "Apple 1kg",
    "ஆப்பிள்": "Apple 1kg",

    "banana": "Banana 1kg",
    "வாழைப்பழம்": "Banana 1kg",
}


def find_product(question):

    q = normalize_text(question)

    product_names = sorted(
        df["Product_Name"].astype(str).tolist(),
        key=len,
        reverse=True,
    )

    for name in product_names:

        if normalize_text(name) in q:
            return name

    for alias in sorted(
        ALIASES,
        key=len,
        reverse=True,
    ):

        if normalize_text(alias) in q:
            return ALIASES[alias]

    return None


# =========================================================
# PRODUCT DISPLAY
# =========================================================

def product_card(
    product,
    key_prefix,
    show_add_button=True,
):

    pid = str(product["Product_ID"])
    name = str(product["Product_Name"])

    with st.container(border=True):

        image_path = get_image_path(name, pid)

        if image_path:

            st.image(
                image_path,
                use_container_width=True,
            )

        else:

            st.markdown(
                "<div style='text-align:center;font-size:60px;'>🛒</div>",
                unsafe_allow_html=True,
            )

        st.subheader(name)

        st.caption(
            str(product.get("Category", ""))
        )

        price = float(product["Price"])

        st.markdown(
            f"### {money(price)}"
        )

        stock = int(product["Stock"])

        if stock <= 0:

            st.error("Out of Stock")

        elif stock <= 10:

            st.warning(f"Low Stock: {stock}")

        else:

            st.success(f"In Stock: {stock}")

        offer = str(product.get("Offer", "0%"))

        if offer not in (
            "0%",
            "0",
            "",
            "None",
            "nan",
        ):

            st.markdown(
                f"🎉 Offer: **{offer}**"
            )

            sale_price = discounted_price(product)

            if sale_price is not None:

                st.caption(
                    f"Offer price: {money(sale_price)}"
                )

        st.caption(
            str(product.get("Description", ""))
        )

        if show_add_button and stock > 0:

            if st.button(
                "🛒 Add to Cart",
                key=f"{key_prefix}_{pid}",
                use_container_width=True,
            ):

                current_qty = int(
                    st.session_state.cart.get(pid, 0)
                )

                if current_qty + 1 > stock:

                    st.warning(
                        f"Only {stock} items available."
                    )

                else:

                    st.session_state.cart[pid] = (
                        current_qty + 1
                    )

                    st.toast(
                        f"{name} added to cart!"
                    )

                    st.rerun()


def show_product_cards(
    products,
    key_prefix,
    show_add_button=True,
):

    if products is None or len(products) == 0:

        st.info("No products found.")

        return

    records = (
        products
        if isinstance(products, list)
        else products.to_dict("records")
    )

    columns = st.columns(3)

    for index, product in enumerate(records):

        with columns[index % 3]:

            product_card(
                product,
                f"{key_prefix}_{index}",
                show_add_button,
            )


# =========================================================
# CART FUNCTIONS
# =========================================================

def cart_summary():

    lines = []
    total = 0.0
    valid_items = {}

    for product_id, quantity in list(
        st.session_state.cart.items()
    ):

        product = get_product_by_id(product_id)

        if not product:
            continue

        quantity = int(quantity)

        price = float(product["Price"])

        subtotal = price * quantity

        total += subtotal

        valid_items[str(product_id)] = quantity

        lines.append({
            "product": product,
            "quantity": quantity,
            "subtotal": subtotal,
        })

    return lines, total, valid_items


def add_to_cart(product, quantity):

    product_id = str(product["Product_ID"])

    quantity = max(1, int(quantity))

    current_quantity = int(
        st.session_state.cart.get(product_id, 0)
    )

    requested_total = current_quantity + quantity

    available_stock = int(product["Stock"])

    if available_stock <= 0:

        return (
            False,
            f"{product['Product_Name']} is out of stock.",
        )

    if requested_total > available_stock:

        return (
            False,
            f"Only {available_stock} units are available.",
        )

    st.session_state.cart[product_id] = requested_total

    return (
        True,
        f"✅ {quantity} × {product['Product_Name']} added to cart.",
    )


def remove_from_cart(product):

    product_id = str(product["Product_ID"])

    if product_id not in st.session_state.cart:
        return False

    del st.session_state.cart[product_id]

    return True


# =========================================================
# CHATBOT HELPERS
# =========================================================

def is_any(text, words):

    normalized = normalize_text(text)

    return any(
        normalize_text(word) in normalized
        for word in words
    )


def extract_quantity(question):

    patterns = [
        r"\b(\d+)\s*(?:x|qty|quantity|pcs|pieces|items?)?\b",
        r"\b(?:add|buy|order)\s+(\d+)\b",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            question.lower(),
        )

        if match:

            try:

                value = int(match.group(1))

                if 1 <= value <= 1000:
                    return value

            except ValueError:
                pass

    return 1


def is_add_to_cart_intent(question):

    return is_any(
        question,
        [
            "add to cart",
            "add in cart",
            "add cart",
            "cart la add",
            "cart ku add",
            "add pannunga",
            "add pannu",
            "சேர்த்துவிடு",
            "கார்ட்டில் சேர்",
        ],
    )


def build_product_context():

    rows = []

    for _, product in df.iterrows():

        sale_price = discounted_price(
            product.to_dict()
        )

        line = (
            f"{product['Product_Name']} | "
            f"Category: {product['Category']} | "
            f"Price: {money(product['Price'])} | "
            f"Stock: {int(product['Stock'])} | "
            f"Offer: {product['Offer']}"
        )

        if sale_price is not None:

            line += (
                f" | Offer price: {money(sale_price)}"
            )

        rows.append(line)

    return "\n".join(rows)


def ask_gemini(question):

    if generate_ai_response is None:
        return None

    try:

        history = [
            {
                "role": message.get("role", "user"),
                "content": message.get("content", ""),
            }
            for message in st.session_state.messages[-8:]
        ]

        response = generate_ai_response(
            question,
            products_context=build_product_context(),
            conversation_history=history,
        )

        if not response:
            return None

        text_response = str(response).strip()

        if not text_response:
            return None

        if "API KEY NOT FOUND" in text_response.upper():
            return None

        if "REPLYZO GEMINI ERROR" in text_response.upper():
            return None

        return text_response

    except Exception:

        return None


# =========================================================
# CHAT CHECKOUT
# =========================================================

def start_chat_checkout():

    lines, total, valid_items = cart_summary()

    if not lines:

        return (
            "உங்கள் cart காலியாக உள்ளது. "
            "முதலில் products add செய்யுங்கள்.",
            [],
        )

    st.session_state.pending_chat_order = {
        "step": "name",
        "customer_name": "",
        "mobile": "",
        "address": "",
        "payment_method": "",
        "items": valid_items,
        "total": total,
    }

    return (
        "🧾 Chat Checkout தொடங்கலாம்!\n\n"
        "முதலில் உங்கள் Customer Name-ஐ அனுப்புங்கள்.",
        [],
    )


def create_confirmed_chat_order():

    pending = st.session_state.pending_chat_order

    order_id = (
        "RZ" + uuid.uuid4().hex[:8].upper()
    )

    order = {
        "order_id": order_id,
        "order_date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "customer_name": pending["customer_name"],
        "mobile": pending["mobile"],
        "address": pending["address"],
        "total": float(pending["total"]),
        "items": dict(pending["items"]),
        "status": "Pending",
        "payment_method": pending.get(
            "payment_method", "Cash on Delivery"
        ),
        "payment_status": "Not paid - demo",
    }

    try:

        save_order(order)

    except Exception as error:

        return (
            "❌ Order save செய்ய முடியவில்லை.\n"
            f"Error: {error}\n"
            "உங்கள் cart பாதுகாக்கப்பட்டுள்ளது.",
        )

    st.session_state.orders.append(order)

    st.session_state.last_order = order

    st.session_state.cart = {}

    st.session_state.pending_chat_order = None

    return (
        f"🎉 **Order Confirmed Successfully!**\n\n"
        f"**Order ID:** {order_id}\n"
        f"**Customer:** {order['customer_name']}\n"
        f"**Mobile:** {order['mobile']}\n"
        f"**Total:** {money(order['total'])}\n"
        f"**Payment Method:** {order['payment_method']}\n"
        f"**Payment Status:** Not paid - demo\n\n"
        "உங்கள் Order Admin Orders பகுதியில் பதிவு செய்யப்பட்டது.\n\n"
        "குறிப்பு: இது Demo Order மட்டுமே. "
        "உண்மையான Payment அல்லது Delivery நடைபெறவில்லை."
    )


def handle_pending_chat_checkout(question):

    pending = st.session_state.pending_chat_order

    q = normalize_text(question)

    if is_any(
        q,
        [
            "cancel",
            "cancel order",
            "வேண்டாம்",
            "ரத்து",
            "stop",
        ],
    ):

        st.session_state.pending_chat_order = None

        return (
            "Chat checkout cancel செய்யப்பட்டது. "
            "உங்கள் cart மாற்றப்படவில்லை.",
            [],
        )

    if pending["step"] == "name":

        if len(str(question).strip()) < 2:

            return (
                "தயவுசெய்து சரியான Customer Name அனுப்புங்கள்.",
                [],
            )

        pending["customer_name"] = str(question).strip()

        pending["step"] = "mobile"

        return (
            "நன்றி! இப்போது 10 இலக்க Mobile Number அனுப்புங்கள்.",
            [],
        )

    if pending["step"] == "mobile":

        mobile = re.sub(
            r"\D",
            "",
            str(question),
        )

        if not re.fullmatch(r"[6-9]\d{9}", mobile):

            return (
                "சரியான 10 இலக்க இந்திய Mobile Number அனுப்புங்கள்.",
                [],
            )

        pending["mobile"] = mobile

        pending["step"] = "address"

        return (
            "இப்போது உங்கள் Delivery Address அனுப்புங்கள்.",
            [],
        )

    if pending["step"] == "address":

        address = str(question).strip()

        if len(address) < 5:

            return (
                "முழுமையான Delivery Address அனுப்புங்கள்.",
                [],
            )

        pending["address"] = address

        pending["step"] = "payment"

        return (
            "💳 Payment Method தேர்வு செய்யுங்கள்:\n\n"
            "1. COD – Cash on Delivery\n"
            "2. UPI – Demo\n"
            "3. Card – Demo\n\n"
            "COD / UPI / CARD என்று அனுப்புங்கள்.",
            [],
        )

    if pending["step"] == "payment":

        payment_choices = {
            "cod": "Cash on Delivery",
            "cash": "Cash on Delivery",
            "cash on delivery": "Cash on Delivery",
            "1": "Cash on Delivery",
            "upi": "UPI Demo",
            "2": "UPI Demo",
            "card": "Card Demo",
            "3": "Card Demo",
        }

        payment_method = payment_choices.get(q)

        if not payment_method:

            return (
                "COD, UPI அல்லது CARD என்று தேர்வு செய்யுங்கள்.",
                [],
            )

        pending["payment_method"] = payment_method

        pending["step"] = "confirm"

        item_lines = []

        total = 0.0

        for product_id, quantity in pending["items"].items():

            product = get_product_by_id(product_id)

            if not product:
                continue

            subtotal = (
                float(product["Price"]) * int(quantity)
            )

            total += subtotal

            item_lines.append(
                f"• {product['Product_Name']} × {quantity} "
                f"= {money(subtotal)}"
            )

        pending["total"] = total

        return (
            "📋 **Order Summary – சரிபார்க்கவும்**\n\n"
            f"**Name:** {pending['customer_name']}\n"
            f"**Mobile:** {pending['mobile']}\n"
            f"**Address:** {pending['address']}\n\n"
            + "\n".join(item_lines)
            + f"\n\n**Total: {money(total)}**\n"
            f"**Payment Method:** {payment_method}\n\n"
            "Order place செய்ய YES / CONFIRM அனுப்புங்கள்.\n"
            "Cancel செய்ய CANCEL அனுப்புங்கள்.",
            [],
        )

    if pending["step"] == "confirm":

        if is_any(
            q,
            [
                "yes",
                "confirm",
                "ஆம்",
                "ஆமாம்",
                "சரி",
                "உறுதி",
            ],
        ):

            return create_confirmed_chat_order(), []

        return (
            "Order இன்னும் place செய்யப்படவில்லை. "
            "YES / CONFIRM அல்லது CANCEL அனுப்புங்கள்.",
            [],
        )

    return (
        "தொடர முடியவில்லை. மீண்டும் முயற்சிக்கவும்.",
        [],
    )


# =========================================================
# CHATBOT RESPONSE ENGINE
# =========================================================

def chatbot_response(question):

    q = normalize_text(question)

    if not q:
        return "Please enter your question.", []

    if st.session_state.pending_chat_order:

        return handle_pending_chat_checkout(question)

    # Greetings

    if is_any(
        q,
        [
            "hello",
            "hi",
            "hai",
            "hey",
            "வணக்கம்",
            "vanakkam",
        ],
    ):

        return (
            "வணக்கம்! ❤️ Welcome to REPLYZO Supermarket!\n\n"
            "நான் Products, Price, Stock, Offers, Cart "
            "மற்றும் Checkout செய்ய உதவுவேன்.\n\n"
            "உதாரணம்: Rice price enna? / "
            "2 Rice add pannunga / En cart la enna irukku?",
            [],
        )

    # Cart view

    if is_any(
        q,
        [
            "show cart",
            "view cart",
            "my cart",
            "cart items",
            "cart la enna",
            "cart la irukku",
            "en cart",
            "என் கார்ட்",
            "கார்ட்டில் என்ன",
        ],
    ):

        lines, total, _ = cart_summary()

        if not lines:

            return (
                "🛒 உங்கள் Shopping Cart காலியாக உள்ளது.",
                [],
            )

        details = [
            f"• {line['product']['Product_Name']} × "
            f"{line['quantity']} = {money(line['subtotal'])}"
            for line in lines
        ]

        return (
            "🛒 **Your Shopping Cart**\n\n"
            + "\n".join(details)
            + f"\n\n**Total Amount: {money(total)}**",
            [line["product"] for line in lines],
        )

    # Clear cart

    if is_any(
        q,
        [
            "clear cart",
            "empty cart",
            "remove all cart",
            "cart clear",
            "கார்ட் காலி",
        ],
    ):

        st.session_state.cart = {}

        return (
            "உங்கள் Shopping Cart clear செய்யப்பட்டது.",
            [],
        )

    # Checkout

    if is_any(
        q,
        [
            "checkout",
            "place order",
            "buy now",
            "order now",
            "order place",
            "checkout pannunga",
            "order confirm",
            "ஆர்டர் செய்ய",
        ],
    ):

        return start_chat_checkout()

    # Add to cart

    product_name = find_product(question)

    if product_name and is_add_to_cart_intent(question):

        product = product_record(product_name)

        if not product:

            return "Product not found.", []

        quantity = extract_quantity(question)

        success, message = add_to_cart(
            product,
            quantity,
        )

        return message, [product]

    # Product search

    if product_name:

        product = product_record(product_name)

        if product:

            return (
                f"🛍️ **{product['Product_Name']}**\n\n"
                f"Category: {product['Category']}\n"
                f"Price: {money(product['Price'])}\n"
                f"Stock: {product['Stock']}\n"
                f"Offer: {product['Offer']}\n\n"
                f"Description: {product['Description']}\n\n"
                "Add to cart செய்ய: "
                f"{product['Product_Name']} add pannunga.",
                [product],
            )

    # All products

    if is_any(
        q,
        [
            "all products",
            "show products",
            "product list",
            "எல்லா பொருட்கள்",
        ],
    ):

        return (
            "இதோ எங்களுடைய Products!",
            df.to_dict("records"),
        )

    # Price

    if is_any(
        q,
        [
            "price",
            "cost",
            "விலை",
            "rate",
        ],
    ):

        if product_name:

            product = product_record(product_name)

            if product:

                return (
                    f"{product_name} price: "
                    f"{money(product['Price'])}",
                    [product],
                )

    # Stock

    if is_any(
        q,
        [
            "stock",
            "available",
            "availability",
            "இருப்பு",
        ],
    ):

        if product_name:

            product = product_record(product_name)

            if product:

                return (
                    f"{product_name} stock: "
                    f"{product['Stock']} units.",
                    [product],
                )

    # Offers

    if is_any(
        q,
        [
            "offer",
            "offers",
            "discount",
            "sale",
            "சலுகை",
        ],
    ):

        offers = get_offers()

        if offers.empty:

            return "தற்போது Offers இல்லை.", []

        return (
            "🎉 இதோ எங்களுடைய Special Offers!",
            offers.to_dict("records"),
        )

    # Category

    if is_any(
        q,
        [
            "category",
            "categories",
            "வகைகள்",
        ],
    ):

        categories = df["Category"].unique().tolist()

        return (
            "Available Categories:\n\n"
            + "\n".join(
                f"• {category}"
                for category in categories
            ),
            [],
        )

    # Budget recommendations

    budget_match = re.search(
        r"(?:under|below|within|budget|₹|rs\.?)\s*(\d+)",
        q,
    )

    if budget_match:

        budget = float(budget_match.group(1))

        available = df[
            df["Stock"] > 0
        ].sort_values("Price")

        selected = []

        remaining = budget

        for _, row in available.iterrows():

            price = float(row["Price"])

            if price <= remaining:

                selected.append(row.to_dict())

                remaining -= price

            if len(selected) >= 5:
                break

        total = budget - remaining

        if not selected:

            return (
                f"₹{budget:.0f} Budget-க்குள் "
                "பொருட்கள் கிடைக்கவில்லை.",
                [],
            )

        return (
            f"🛍️ Your Budget: {money(budget)}\n"
            f"Suggested Products Total: {money(total)}\n"
            f"Remaining Budget: {money(remaining)}\n\n"
            "இவை suggestions மட்டுமே. "
            "Cart-ல் தானாக சேர்க்கப்படவில்லை.",
            selected,
        )

    # Similar products

    if is_any(
        q,
        [
            "similar",
            "alternative",
            "related products",
            "வேறு பொருட்கள்",
        ],
    ):

        return (
            "உங்களுக்கு ஏற்ற மற்ற பொருட்கள்:",
            df[df["Stock"] > 0].head(6).to_dict("records"),
        )

    # Help

    if is_any(
        q,
        [
            "help",
            "உதவி",
            "what can you do",
        ],
    ):

        return (
            "🤖 REPLYZO Shopping Assistant:\n\n"
            "1. Product Price\n"
            "2. Stock Availability\n"
            "3. Special Offers\n"
            "4. Product Recommendations\n"
            "5. Budget Shopping\n"
            "6. Product Categories\n"
            "7. Add Products to Cart\n"
            "8. View Cart\n"
            "9. Checkout\n\n"
            "உதாரணம்:\n"
            "• Rice price enna?\n"
            "• 2 Rice add pannunga\n"
            "• En cart la enna irukku?\n"
            "• Enna offers irukku?\n"
            "• Place order",
            [],
        )

    # Gemini fallback

    ai_answer = ask_gemini(question)

    if ai_answer:
        return ai_answer, []

    return (
        "😊 உங்கள் கேள்வியைப் புரிந்துகொள்ள முயற்சிக்கிறேன்.\n\n"
        "Product Name, Price, Stock, Offers அல்லது "
        "Shopping பற்றி கேட்கலாம்.\n\n"
        "உதாரணம்:\n"
        "• Rice 5kg price enna?\n"
        "• 2 Rice 5kg add pannunga\n"
        "• En cart la enna irukku?\n"
        "• Show all products\n"
        "• Place order",
        [],
    )


# =========================================================
# SIDEBAR MENU
# =========================================================

st.sidebar.title("🛒 REPLYZO MENU")

page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Products",
        "Offers",
        "AI Chatbot",
        "Shopping Cart",
        "Admin Orders",
    ],
)

cart_count = sum(
    int(quantity)
    for quantity in st.session_state.cart.values()
)

st.sidebar.metric("Cart Items", cart_count)

st.sidebar.divider()

st.sidebar.caption(
    "REPLYZO – Smart Technology. Smarter Decisions."
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("📊 Supermarket Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Products",
        get_total_products(),
    )

    c2.metric(
        "Total Stock",
        get_total_stock(),
    )

    c3.metric(
        "Active Offers",
        len(get_offers()),
    )

    st.divider()

    st.subheader("📦 Product Stock Overview")

    st.bar_chart(
        df.set_index("Product_Name")["Stock"]
    )

    st.subheader("💰 Product Price Overview")

    st.bar_chart(
        df.set_index("Product_Name")["Price"]
    )


# =========================================================
# PRODUCTS
# =========================================================

elif page == "Products":

    st.header("🛍️ All Supermarket Products")

    search = st.text_input("🔍 Search Product")

    result = (
        search_product(search)
        if search.strip()
        else df
    )

    if result.empty:

        st.warning("No products found.")

    else:

        show_product_cards(
            result.to_dict("records"),
            "products",
        )


# =========================================================
# OFFERS
# =========================================================

elif page == "Offers":

    st.header("🎉 Special Offers")

    offers = get_offers()

    if offers.empty:

        st.info("No active offers.")

    else:

        st.caption(
            "Offer price is calculated only when "
            "the Offer field contains a percentage."
        )

        show_product_cards(
            offers.to_dict("records"),
            "offers",
        )


# =========================================================
# AI CHATBOT
# =========================================================

elif page == "AI Chatbot":

    st.header("🤖 REPLYZO Shopping Assistant")

    st.write(
        "வணக்கம்! Ask me in Tamil, English or Tanglish."
    )

    st.caption(
        "Ask about products, price, stock, offers, "
        "cart and checkout."
    )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.session_state.pending_chat_order = None

        st.rerun()

    for index, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("products"):

                show_product_cards(
                    message["products"],
                    f"chat_{index}",
                )

    question = st.chat_input(
        "Ask your shopping question..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        answer, products = chatbot_response(question)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "products": products,
        })

        st.rerun()


# =========================================================
# SHOPPING CART + CHECKOUT
# =========================================================

elif page == "Shopping Cart":

    st.header("🛒 Your Shopping Cart")

    if st.session_state.last_order:

        order = st.session_state.last_order

        st.success("🎉 Order placed successfully!")

        st.subheader("📦 Order Confirmation")

        st.write(
            f"**Order ID:** {order['order_id']}"
        )

        st.write(
            f"**Customer Name:** {order['customer_name']}"
        )

        st.write(
            f"**Mobile Number:** {order['mobile']}"
        )

        st.write(
            f"**Delivery Address:** {order['address']}"
        )

        st.write(
            f"**Order Total:** {money(order['total'])}"
        )

        st.write(
            f"**Payment Method:** "
            f"{order.get('payment_method', 'Not recorded')}"
        )

        st.write(
            f"**Payment Status:** "
            f"{order.get('payment_status', 'Not paid - demo')}"
        )

        st.caption(
            "Demo order only. No online payment "
            "or real delivery has been arranged."
        )

        if st.button(
            "Dismiss Confirmation",
            key="dismiss_order_confirmation",
        ):

            st.session_state.last_order = None

            st.rerun()

        st.divider()

    cart_lines, total, _ = cart_summary()

    if not cart_lines:

        st.info("Your shopping cart is empty.")

    else:

        for line in cart_lines:

            product = line["product"]

            pid = str(product["Product_ID"])

            quantity = int(line["quantity"])

            c1, c2, c3, c4, c5 = st.columns(
                [3, 1, 1, 1, 1]
            )

            image_path = get_image_path(
                product["Product_Name"],
                pid,
            )

            if image_path:

                c1.image(
                    image_path,
                    width=70,
                )

            c1.write(product["Product_Name"])

            c2.write(f"Qty: {quantity}")

            c3.write(money(line["subtotal"]))

            if c4.button(
                "−",
                key=f"decrease_{pid}",
            ):

                if quantity <= 1:

                    st.session_state.cart.pop(
                        pid,
                        None,
                    )

                else:

                    st.session_state.cart[pid] = (
                        quantity - 1
                    )

                st.rerun()

            if c5.button(
                "Remove",
                key=f"remove_{pid}",
            ):

                st.session_state.cart.pop(
                    pid,
                    None,
                )

                st.rerun()

        st.divider()

        st.subheader(
            f"Total Amount: {money(total)}"
        )

        if st.button("Clear Cart"):

            st.session_state.cart = {}

            st.rerun()

        st.divider()

        st.subheader("🧾 Checkout")

        with st.form(
            "checkout_form",
            clear_on_submit=False,
        ):

            customer_name = st.text_input(
                "Customer Name",
                placeholder="Enter your name",
            )

            mobile = st.text_input(
                "Mobile Number",
                placeholder="10-digit mobile number",
                max_chars=10,
            )

            address = st.text_area(
                "Delivery Address",
                placeholder="Enter your full address",
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Cash on Delivery",
                    "UPI Demo",
                    "Card Demo",
                ],
            )

            place_order = st.form_submit_button(
                "✅ Place Order",
                use_container_width=True,
            )

        if place_order:

            clean_name = customer_name.strip()

            clean_mobile = mobile.strip()

            clean_address = address.strip()

            if not clean_name:

                st.error("Please enter your name.")

            elif not re.fullmatch(
                r"[6-9]\d{9}",
                clean_mobile,
            ):

                st.error(
                    "Enter a valid 10-digit Indian mobile number."
                )

            elif not clean_address:

                st.error(
                    "Please enter your delivery address."
                )

            elif total <= 0:

                st.error("Your cart is empty.")

            else:

                stock_problem = None

                for line in cart_lines:

                    if line["quantity"] > int(
                        line["product"]["Stock"]
                    ):

                        stock_problem = (
                            f"Only {line['product']['Stock']} "
                            f"units of "
                            f"{line['product']['Product_Name']} "
                            "are available."
                        )

                        break

                if stock_problem:

                    st.error(stock_problem)

                else:

                    order_id = (
                        "RZ" + uuid.uuid4().hex[:8].upper()
                    )

                    order_details = {
                        "order_id": order_id,
                        "order_date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "customer_name": clean_name,
                        "mobile": clean_mobile,
                        "address": clean_address,
                        "total": total,
                        "items": dict(
                            st.session_state.cart
                        ),
                        "status": "Pending",
                        "payment_method": payment_method,
                        "payment_status": "Not paid - demo",
                    }

                    try:

                        save_order(order_details)

                        st.session_state.orders.append(
                            order_details
                        )

                        st.session_state.last_order = (
                            order_details
                        )

                        st.session_state.cart = {}

                        st.success(
                            f"Order {order_id} saved successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Order save failed: {error}"
                        )

    st.caption(
        "Demo checkout only. This does not process "
        "real payments or create a real delivery booking."
    )


# =========================================================
# ADMIN ORDER MANAGEMENT
# =========================================================

elif page == "Admin Orders":

    st.header("📋 Admin Order Management")

    st.caption(
        "View customer orders, search by Order ID "
        "and update order status."
    )

    if st.button("🔄 Refresh Orders"):

        st.rerun()

    orders_df = load_saved_orders()

    if orders_df.empty:

        st.info(
            "No orders have been placed yet. "
            "Orders will appear here after checkout."
        )

    else:

        orders_df["total"] = pd.to_numeric(
            orders_df["total"],
            errors="coerce",
        ).fillna(0)

        total_orders = len(orders_df)

        total_sales = float(
            orders_df["total"].sum()
        )

        pending_orders = int(
            (
                orders_df["status"] == "Pending"
            ).sum()
        )

        delivered_orders = int(
            (
                orders_df["status"] == "Delivered"
            ).sum()
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Orders",
            total_orders,
        )

        metric2.metric(
            "Total Sales",
            money(total_sales),
        )

        metric3.metric(
            "Pending Orders",
            pending_orders,
        )

        metric4.metric(
            "Delivered Orders",
            delivered_orders,
        )

        st.divider()

        search_order = st.text_input(
            "🔍 Search by Order ID or Customer Name",
            placeholder="Enter Order ID or customer name",
        )

        filtered_orders = orders_df.copy()

        if search_order.strip():

            term = search_order.strip().lower()

            filtered_orders = filtered_orders[
                filtered_orders["order_id"]
                .astype(str)
                .str.lower()
                .str.contains(term, na=False)
                |
                filtered_orders["customer_name"]
                .astype(str)
                .str.lower()
                .str.contains(term, na=False)
            ]

        status_filter = st.selectbox(
            "Filter by Order Status",
            [
                "All",
                "Pending",
                "Confirmed",
                "Delivered",
                "Cancelled",
            ],
        )

        if status_filter != "All":

            filtered_orders = filtered_orders[
                filtered_orders["status"].astype(str)
                == status_filter
            ]

        st.subheader(
            f"🧾 Orders ({len(filtered_orders)})"
        )

        if filtered_orders.empty:

            st.warning("No matching orders found.")

        else:

            display_orders = filtered_orders.sort_values(
                "order_date",
                ascending=False,
            ).copy()

            display_orders["total"] = (
                display_orders["total"].apply(money)
            )

            display_orders["items"] = (
                display_orders["items"].apply(
                    format_order_items
                )
            )

            display_orders = display_orders.rename(
                columns={
                    "order_id": "Order ID",
                    "order_date": "Order Date",
                    "customer_name": "Customer",
                    "mobile": "Mobile",
                    "address": "Address",
                    "total": "Total Amount",
                    "items": "Products",
                    "status": "Status",
                    "payment_method": "Payment Method",
                    "payment_status": "Payment Status",
                }
            )

            st.dataframe(
                display_orders[
                    [
                        "Order ID",
                        "Order Date",
                        "Customer",
                        "Mobile",
                        "Address",
                        "Products",
                        "Total Amount",
                        "Payment Method",
                        "Payment Status",
                        "Status",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.divider()

        st.subheader("✏️ Update Order Status")

        order_ids = (
            orders_df["order_id"].astype(str).tolist()
        )

        selected_order_id = st.selectbox(
            "Select Order ID",
            order_ids,
        )

        selected_row = orders_df[
            orders_df["order_id"].astype(str)
            == selected_order_id
        ].iloc[0]

        current_status = str(
            selected_row["status"]
        )

        status_options = [
            "Pending",
            "Confirmed",
            "Shipped",
            "Delivered",
            "Cancelled",
        ]

        selected_status = st.selectbox(
            "New Order Status",
            status_options,
            index=(
                status_options.index(current_status)
                if current_status in status_options
                else 0
            ),
        )

        with st.expander(
            "View Selected Order Details"
        ):

            st.write(
                f"**Order ID:** {selected_row['order_id']}"
            )

            st.write(
                f"**Order Date:** {selected_row['order_date']}"
            )

            st.write(
                f"**Customer Name:** {selected_row['customer_name']}"
            )

            st.write(
                f"**Mobile:** {selected_row['mobile']}"
            )

            st.write(
                f"**Address:** {selected_row['address']}"
            )

            st.write(
                f"**Products:** "
                f"{format_order_items(selected_row['items'])}"
            )

            st.write(
                f"**Total:** {money(selected_row['total'])}"
            )

            st.write(
                f"**Payment Method:** "
                f"{selected_row['payment_method']}"
            )

            st.write(
                f"**Payment Status:** "
                f"{selected_row['payment_status']}"
            )

            st.write(
                f"**Current Status:** {current_status}"
            )

        if st.button(
            "💾 Save Order Status",
            use_container_width=True,
        ):

            if update_saved_order_status(
                selected_order_id,
                selected_status,
            ):

                st.success(
                    f"Order {selected_order_id} updated "
                    f"to {selected_status}."
                )

                st.rerun()

            else:

                st.error(
                    "Could not update this order."
                )

        st.caption(
            "Orders are stored in data/orders.csv. "
            "This demo does not process real payments."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "© 2026 REPLYZO AI ASSISTANT | "
    "Smart Technology. Smarter Decisions."
)
