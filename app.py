
import streamlit as st
import pandas as pd
import os
import json
import re
import uuid
from datetime import datetime

from ai_model import generate_ai_response
from training_engine import answer_training_question

from database import (
    load_products,
    search_product,
    get_total_products,
    get_total_stock,
    get_offers,
    get_stock_status,
    get_product_price
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="REPLYZO AI ASSISTANT",
    page_icon="🛒",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")

st.markdown("""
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
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🛒 REPLYZO AI ASSISTANT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Supermarket Customer Assistant</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# DATABASE
# --------------------------------------------------

df = load_products()

if df.empty:
    st.error("Database not found. Please check data/supermarket.csv")
    st.stop()

df = df.copy()

# Ensure required columns exist

required_defaults = {
    "Product_ID": "",
    "Product_Name": "",
    "Price": 0,
    "Stock": 0,
    "Category": "General",
    "Offer": "0%",
    "Description": ""
}

for column, default_value in required_defaults.items():
    if column not in df.columns:
        df[column] = default_value

df["Product_Name"] = df["Product_Name"].astype(str)

df["Product_ID"] = df["Product_ID"].astype(str)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
).fillna(0)

df["Stock"] = pd.to_numeric(
    df["Stock"], errors="coerce"
).fillna(0)

df["Category"] = df["Category"].fillna("General").astype(str)
df["Offer"] = df["Offer"].fillna("0%").astype(str)
df["Description"] = df["Description"].fillna("").astype(str)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "orders" not in st.session_state:
    st.session_state.orders = []

if "last_order" not in st.session_state:
    st.session_state.last_order = None

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def money(value):
    try:
        return f"₹{float(value):,.2f}".replace(".00", "")
    except (ValueError, TypeError):
        return "₹0"


# --------------------------------------------------
# ORDER STORAGE
# --------------------------------------------------

ORDER_COLUMNS = [
    "order_id",
    "order_date",
    "customer_name",
    "mobile",
    "address",
    "total",
    "items",
    "status"
]


def load_saved_orders():

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(ORDERS_FILE):
        return pd.DataFrame(columns=ORDER_COLUMNS)

    try:
        saved = pd.read_csv(ORDERS_FILE)

        for column in ORDER_COLUMNS:
            if column not in saved.columns:
                saved[column] = ""

        return saved[ORDER_COLUMNS]

    except Exception as error:
        st.error(f"Could not read saved orders: {error}")
        return pd.DataFrame(columns=ORDER_COLUMNS)


def save_order(order):

    os.makedirs(DATA_DIR, exist_ok=True)

    row = {
        "order_id": order["order_id"],
        "order_date": order["order_date"],
        "customer_name": order["customer_name"],
        "mobile": order["mobile"],
        "address": order["address"],
        "total": order["total"],
        "items": json.dumps(
            order["items"],
            ensure_ascii=False
        ),
        "status": order["status"]
    }

    file_exists = os.path.exists(ORDERS_FILE)

    pd.DataFrame(
        [row],
        columns=ORDER_COLUMNS
    ).to_csv(
        ORDERS_FILE,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8-sig"
    )


def update_saved_order_status(order_id, new_status):

    orders_df = load_saved_orders()

    if orders_df.empty:
        return False

    match = (
        orders_df["order_id"].astype(str)
        == str(order_id)
    )

    if not match.any():
        return False

    orders_df.loc[match, "status"] = new_status

    orders_df.to_csv(
        ORDERS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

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

            product_match = df[
                df["Product_ID"].astype(str)
                == str(product_id)
            ]

            if not product_match.empty:
                product_name = product_match.iloc[0]["Product_Name"]
            else:
                product_name = f"Product {product_id}"

            readable.append(
                f"{product_name} × {quantity}"
            )

        return (
            ", ".join(readable)
            if readable
            else "No item details"
        )

    except Exception:
        return str(items_value)


# --------------------------------------------------
# PRODUCT IMAGE
# --------------------------------------------------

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
        "tea powder": "P008",
        "coffee 200g": "P009",
        "coffee": "P009",
        "toothpaste": "P010",
        "wheat flour 1kg": "P011",
        "wheat flour": "P011",
        "detergent 1kg": "P012",
        "detergent": "P012",
        "eggs 12pcs": "P013",
        "eggs": "P013",
        "apple 1kg": "P014",
        "apple": "P014",
        "banana 1kg": "P015",
        "banana": "P015"
    }

    # Search both repository root and images folder.
    folders_to_check = [
        BASE_DIR,
        os.path.join(BASE_DIR, "images")
    ]

    stems_to_try = []

    # Product ID gets first priority.
    if product_id:

        product_id = str(product_id).strip()

        stems_to_try.append(product_id)

    # Product name mapping.
    name_key = str(product_name).strip().lower()

    mapped_stem = image_map.get(name_key)

    if mapped_stem:
        stems_to_try.append(mapped_stem)

    # Also try Product_ID from CSV.
    product_match = df[
        df["Product_Name"].str.lower()
        == name_key
    ]

    if not product_match.empty:

        csv_id = str(
            product_match.iloc[0]["Product_ID"]
        ).strip()

        if csv_id:
            stems_to_try.append(csv_id)

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]

    # Remove duplicates while keeping order.
    stems_to_try = list(dict.fromkeys(stems_to_try))

    for folder in folders_to_check:

        if not os.path.isdir(folder):
            continue

        # Case-insensitive filename matching.
        try:
            existing_files = os.listdir(folder)
        except OSError:
            continue

        file_lookup = {
            filename.lower(): filename
            for filename in existing_files
        }

        for stem in stems_to_try:

            for ext in extensions:

                filename = stem + ext

                actual_filename = file_lookup.get(
                    filename.lower()
                )

                if actual_filename:

                    full_path = os.path.join(
                        folder,
                        actual_filename
                    )

                    if os.path.isfile(full_path):
                        return full_path

    return None


# --------------------------------------------------
# FIND PRODUCT
# --------------------------------------------------

def find_product(question):

    q = str(question).lower().strip()

    aliases = {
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
        "பிஸ்கட்": "Biscuits",

        "soap": "Soap",
        "சோப்பு": "Soap",

        "shampoo": "Shampoo",
        "ஷாம்பு": "Shampoo",

        "tea": "Tea Powder 250g",
        "tea powder": "Tea Powder 250g",
        "தேயிலை": "Tea Powder 250g",

        "coffee": "Coffee 200g",
        "காபி": "Coffee 200g",

        "toothpaste": "Toothpaste",
        "பற்பசை": "Toothpaste",

        "wheat": "Wheat Flour 1kg",
        "மாவு": "Wheat Flour 1kg",

        "detergent": "Detergent 1kg",
        "washing powder": "Detergent 1kg",

        "முட்டை": "Eggs 12pcs",
        "egg": "Eggs 12pcs",
        "eggs": "Eggs 12pcs",

        "apple": "Apple 1kg",
        "ஆப்பிள்": "Apple 1kg",

        "banana": "Banana 1kg",
        "வாழைப்பழம்": "Banana 1kg"
    }

    products = sorted(
        df["Product_Name"].astype(str).tolist(),
        key=len,
        reverse=True
    )

    for product in products:

        if product.lower() in q:
            return product

    for alias in sorted(
        aliases,
        key=len,
        reverse=True
    ):

        if alias in q:
            return aliases[alias]

    return None


def product_record(product_name):

    result = df[
        df["Product_Name"].str.lower()
        == str(product_name).lower()
    ]

    if result.empty:
        return None

    return result.iloc[0].to_dict()


# --------------------------------------------------
# PRODUCT CARD
# --------------------------------------------------

def product_card(product, key_prefix):

    pid = str(product.get("Product_ID", "unknown"))
    name = str(product.get("Product_Name", "Product"))

    with st.container(border=True):

        image_path = get_image_path(name, pid)

        if image_path:

            st.image(
                image_path,
                use_container_width=True
            )

        else:

            st.markdown(
                "<div style='text-align:center;font-size:65px;'>🛒</div>",
                unsafe_allow_html=True
            )

            st.caption(
                "Product image not available"
            )

        st.subheader(name)

        st.caption(
            str(product.get("Category", "General"))
        )

        st.markdown(
            f"### {money(product.get('Price', 0))}"
        )

        try:
            stock = int(float(product.get("Stock", 0)))
        except (ValueError, TypeError):
            stock = 0

        if stock == 0:
            st.error("Out of Stock")

        elif stock <= 10:
            st.warning(f"Low Stock: {stock}")

        else:
            st.success(f"In Stock: {stock}")

        offer = str(product.get("Offer", "0%"))

        if offer not in ["0%", "0", "", "nan", "None"]:

            st.markdown(
                f"🎉 Offer: **{offer}**"
            )

        st.caption(
            str(product.get("Description", ""))
        )

        if stock > 0:

            if st.button(
                "🛒 Add to Cart",
                key=f"{key_prefix}_{pid}",
                use_container_width=True
            ):

                st.session_state.cart[pid] = (
                    st.session_state.cart.get(pid, 0) + 1
                )

                st.toast(
                    f"{name} added to cart!"
                )


def show_product_cards(products, key_prefix):

    if products is None or len(products) == 0:
        st.info("No products found.")
        return

    records = (
        products
        if isinstance(products, list)
        else products.to_dict("records")
    )

    cols = st.columns(3)

    for i, product in enumerate(records):

        with cols[i % 3]:

            product_card(
                product,
                f"{key_prefix}_{i}"
            )


# --------------------------------------------------
# CHATBOT RESPONSE ENGINE
# --------------------------------------------------

def chatbot_response(question):

    q = str(question).lower().strip()

    if not q:
        return "Please enter your question.", []

    found = find_product(q)

    # GREETINGS

    greetings = [
        "hello",
        "hi",
        "hai",
        "hey",
        "வணக்கம்",
        "vanakkam"
    ]

    english_greeting = bool(
        re.search(
            r"\b(hello|hi|hai|hey)\b",
            q
        )
    )

    tamil_greeting = any(
        word in q
        for word in ["வணக்கம்", "vanakkam"]
    )

    if english_greeting or tamil_greeting:

        return (
            "வணக்கம்! ❤️ Welcome to REPLYZO Supermarket!\n\n"
            "நான் உங்களுக்கு Products, Price, Stock, Offers "
            "மற்றும் Shopping செய்ய உதவுவேன்.\n\n"
            "என்ன தேவை என்று கேளுங்கள்!"
        ), []

    # ALL PRODUCTS

    if any(word in q for word in [
        "all products",
        "show products",
        "products list",
        "எல்லா பொருட்கள்",
        "என்ன பொருட்கள்",
        "available products",
        "product list"
    ]):

        return (
            f"🛒 எங்களிடம் மொத்தம் {len(df)} Products உள்ளன.\n"
            "கீழே அனைத்து Products-ஐயும் பார்க்கலாம்."
        ), df.to_dict("records")

    # PRODUCT SEARCH

    if found:

        product = product_record(found)

        if product is None:
            return "Product details not found.", []

        price = product["Price"]
        stock = int(product["Stock"])
        offer = str(product["Offer"])

        price_words = [
            "price",
            "cost",
            "rate",
            "vilai",
            "விலை",
            "எவ்வளவு",
            "evlo"
        ]

        stock_words = [
            "stock",
            "available",
            "quantity",
            "irukka",
            "இருக்கா",
            "இருக்கிறதா"
        ]

        offer_words = [
            "offer",
            "discount",
            "சலுகை",
            "தள்ளுபடி"
        ]

        if any(word in q for word in price_words):

            return (
                f"💰 {found} விலை {money(price)}.\n"
                f"📦 Stock: {stock}\n"
                f"🎉 Offer: {offer}\n\n"
                "Product details கீழே!"
            ), [product]

        if any(word in q for word in stock_words):

            return (
                f"📦 {found} Stock Details\n"
                f"Available Quantity: {stock}\n"
                f"Status: {get_stock_status(found)}"
            ), [product]

        if any(word in q for word in offer_words):

            return (
                f"🎉 {found} Offer: {offer}\n"
                f"Regular Price: {money(price)}"
            ), [product]

        return (
            f"🛒 Product: {found}\n"
            f"Category: {product['Category']}\n"
            f"Price: {money(price)}\n"
            f"Stock: {stock}\n"
            f"Offer: {offer}\n"
            f"Description: {product['Description']}"
        ), [product]

    # GENERAL OFFERS

    if any(word in q for word in [
        "offers",
        "offer list",
        "discount",
        "சலுகை",
        "தள்ளுபடி"
    ]):

        offers = get_offers()

        if offers.empty:
            return "தற்போது எந்த Offers-ம் இல்லை.", []

        return (
            "🎉 REPLYZO Supermarket Special Offers!\n"
            "கீழே கிடைக்கும் Offers-ஐ பாருங்கள்."
        ), offers.to_dict("records")

    # CATEGORY INFORMATION

    if any(word in q for word in [
        "category",
        "categories",
        "வகைகள்",
        "என்னென்ன வகை"
    ]):

        categories = df["Category"].unique().tolist()

        return (
            "🛒 Available Product Categories:\n\n"
            + "\n".join(
                "• " + str(c)
                for c in categories
            )
        ), []

    # HEALTHY BREAKFAST

    if any(word in q for word in [
        "healthy breakfast",
        "breakfast",
        "காலை உணவு",
        "காலையில என்ன"
    ]):

        names = [
            "Milk 1L",
            "Eggs 12pcs",
            "Banana 1kg",
            "Wheat Flour 1kg"
        ]

        result = df[
            df["Product_Name"].isin(names)
        ]

        return (
            "🌅 Healthy Breakfast Suggestion!\n\n"
            "Milk, Eggs, Banana மற்றும் Wheat Flour "
            "போன்ற பொருட்களைப் பயன்படுத்தி காலை உணவு "
            "தயாரிக்கலாம்.\n\n"
            "இவை பொதுவான உணவு யோசனைகள்."
        ), result.to_dict("records")

    # RICE SELECTION

    if any(word in q for word in [
        "choose rice",
        "rice selection",
        "which rice",
        "rice quality",
        "அரிசி தேர்வு",
        "எந்த அரிசி"
    ]):

        rice = product_record("Rice 5kg")

        return (
            "🍚 Rice Selection Tips!\n\n"
            "1. அரிசியின் தரத்தைப் பாருங்கள்.\n"
            "2. உங்கள் உணவு முறைக்கு ஏற்ற வகையைத் தேர்வு செய்யுங்கள்.\n"
            "3. Packing date மற்றும் expiry விவரங்களைச் சரிபாருங்கள்.\n\n"
            "எங்கள் கடையில் Premium Ponni Rice கிடைக்கிறது."
        ), [rice] if rice else []

    # DELIVERY INFORMATION

    if any(word in q for word in [
        "delivery",
        "deliver",
        "home delivery",
        "வீட்டுக்கு அனுப்ப",
        "டெலிவரி"
    ]):

        return (
            "🚚 Delivery Information\n\n"
            "எங்களுடைய தற்போதைய Database-ல் Delivery "
            "விவரங்கள் இல்லை.\n\n"
            "Delivery availability மற்றும் charges பற்றி "
            "கடையை நேரடியாகத் தொடர்புகொண்டு உறுதிப்படுத்துங்கள்."
        ), []

    # BUDGET SHOPPING

    budget_match = re.search(
        r"(?:₹|rs\.?|rupees)\s*(\d+)",
        q
    )

    if not budget_match:

        budget_match = re.search(
            r"(\d+)\s*(?:rs|rupees|ரூபாய்)",
            q
        )

    if budget_match and any(word in q for word in [
        "budget",
        "within",
        "shopping",
        "buy",
        "shop",
        "குள்ள",
        "வாங்க"
    ]):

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
                f"₹{budget:.0f} Budget-க்குள் பொருட்கள் கிடைக்கவில்லை."
            ), []

        return (
            f"🛍️ Your Budget: {money(budget)}\n"
            f"Suggested Products Total: {money(total)}\n"
            f"Remaining Budget: {money(remaining)}\n\n"
            "கீழே சில Shopping Suggestions!"
        ), selected

    # SIMILAR PRODUCTS

    if any(word in q for word in [
        "similar",
        "alternative",
        "related products",
        "வேறு பொருட்கள்"
    ]):

        return (
            "🛒 எங்களுடைய Product Categories-ல் "
            "உங்களுக்கு ஏற்ற மற்ற பொருட்களையும் பார்க்கலாம்."
        ), df[
            df["Stock"] > 0
        ].head(6).to_dict("records")

    # GENERAL HELP

    if any(word in q for word in [
        "help",
        "உதவி",
        "what can you do",
        "என்ன செய்ய முடியும்"
    ]):

        return (
            "🤖 REPLYZO Shopping Assistant உங்களுக்கு:\n\n"
            "1. Product Price\n"
            "2. Stock Availability\n"
            "3. Special Offers\n"
            "4. Product Recommendations\n"
            "5. Budget Shopping\n"
            "6. Product Categories\n\n"
            "பற்றி உதவ முடியும்!"
        ), []

    # --------------------------------------------------
    # REPLYZO TRAINING ENGINE
    # --------------------------------------------------

    try:

        training_answer = answer_training_question(question)

        if training_answer:

            # Also display the related product card.
            training_product = find_product(question)

            if training_product:
                training_record = product_record(training_product)

                if training_record:
                    return training_answer, [training_record]

            return training_answer, []

    except Exception as error:

        print(f"Training Engine Error: {error}")

    # --------------------------------------------------
    # DEFAULT RESPONSE - GEMINI AI
    # --------------------------------------------------

    try:

        products_context = json.dumps(
            df.to_dict("records"),
            ensure_ascii=False
        )

        conversation_history = (
            st.session_state.messages[-11:]
        )

        ai_answer = generate_ai_response(
            question=question,
            products_context=products_context,
            conversation_history=conversation_history
        )

        if not ai_answer or not str(ai_answer).strip():

            return (
                "மன்னிக்கவும்! இப்போது பதில் உருவாக்க முடியவில்லை. "
                "மீண்டும் முயற்சிக்கவும்."
            ), []

        return str(ai_answer), []

    except Exception as error:

        print(f"Gemini AI error: {error}")

        return (
            "மன்னிக்கவும்! AI சேவை தற்காலிகமாக கிடைக்கவில்லை.\n\n"
            "Product price, stock, offers போன்ற விவரங்களை இப்போது கேட்கலாம். "
            "சிறிது நேரம் கழித்து மீண்டும் முயற்சிக்கவும்."
        ), []


# --------------------------------------------------
# SIDEBAR MENU
# --------------------------------------------------

st.sidebar.title("🛒 REPLYZO MENU")

page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Products",
        "Offers",
        "AI Chatbot",
        "Shopping Cart",
        "Admin Orders"
    ]
)

cart_count = sum(
    st.session_state.cart.values()
)

st.sidebar.metric(
    "Cart Items",
    cart_count
)

st.sidebar.divider()

st.sidebar.caption(
    "REPLYZO – Smart Technology. Smarter Decisions."
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("📊 Supermarket Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Products",
        get_total_products()
    )

    c2.metric(
        "Total Stock",
        get_total_stock()
    )

    c3.metric(
        "Active Offers",
        len(get_offers())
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


# --------------------------------------------------
# PRODUCTS
# --------------------------------------------------

elif page == "Products":

    st.header("🛍️ All Supermarket Products")

    search = st.text_input(
        "🔍 Search Product"
    )

    if search:
        result = search_product(search)
    else:
        result = df

    if result.empty:

        st.warning("No products found.")

    else:

        show_product_cards(
            result.to_dict("records"),
            "products"
        )


# --------------------------------------------------
# OFFERS
# --------------------------------------------------

elif page == "Offers":

    st.header("🎉 Special Offers")

    offers = get_offers()

    if offers.empty:

        st.info("No active offers.")

    else:

        show_product_cards(
            offers.to_dict("records"),
            "offers"
        )


# --------------------------------------------------
# AI CHATBOT
# --------------------------------------------------

elif page == "AI Chatbot":

    st.header("🤖 REPLYZO Shopping Assistant")

    st.write(
        "வணக்கம்! Ask me in Tamil, English or Tanglish."
    )

    st.caption(
        "Ask about products, price, stock, offers and shopping."
    )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    # Display old messages

    for index, msg in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(msg["role"]):

            st.write(msg["content"])

            if msg.get("products"):

                show_product_cards(
                    msg["products"],
                    f"chat_{index}"
                )

    # New question

    question = st.chat_input(
        "Ask your shopping question..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        answer, products = chatbot_response(question)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "products": products
        })

        st.rerun()


# --------------------------------------------------
# SHOPPING CART
# --------------------------------------------------

elif page == "Shopping Cart":

    st.header("🛒 Your Shopping Cart")

    if st.session_state.last_order:

        order = st.session_state.last_order

        st.success(
            "🎉 Order placed successfully!"
        )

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

        st.caption(
            "Demo order only. No online payment or real delivery has been arranged."
        )

        if st.button(
            "Dismiss Confirmation",
            key="dismiss_order_confirmation"
        ):

            st.session_state.last_order = None
            st.rerun()

        st.divider()

    if not st.session_state.cart:

        st.info("Your shopping cart is empty.")

    else:

        total = 0

        for pid, quantity in list(
            st.session_state.cart.items()
        ):

            result = df[
                df["Product_ID"].astype(str)
                == str(pid)
            ]

            if result.empty:
                continue

            product = result.iloc[0]

            price = float(product["Price"])

            subtotal = price * quantity

            total += subtotal

            c1, c2, c3, c4 = st.columns(
                [3, 1, 1, 1]
            )

            image_path = get_image_path(
                product["Product_Name"],
                str(product["Product_ID"])
            )

            if image_path:
                c1.image(
                    image_path,
                    width=70
                )

            c1.write(
                product["Product_Name"]
            )

            c2.write(
                f"Qty: {quantity}"
            )

            c3.write(
                money(subtotal)
            )

            if c4.button(
                "Remove",
                key=f"remove_{pid}"
            ):

                del st.session_state.cart[pid]
                st.rerun()

        st.divider()

        st.subheader(
            f"Total Amount: {money(total)}"
        )

        col_clear, col_space = st.columns(
            [1, 4]
        )

        with col_clear:

            if st.button("Clear Cart"):

                st.session_state.cart = {}
                st.rerun()

        st.divider()

        st.subheader("🧾 Checkout")

        st.write(
            "Enter your details to place this demo order."
        )

        with st.form(
            "checkout_form",
            clear_on_submit=False
        ):

            customer_name = st.text_input(
                "Customer Name",
                placeholder="Enter your name"
            )

            mobile = st.text_input(
                "Mobile Number",
                placeholder="10-digit mobile number",
                max_chars=10
            )

            address = st.text_area(
                "Delivery Address",
                placeholder="Enter your full delivery address"
            )

            place_order = st.form_submit_button(
                "✅ Place Order",
                use_container_width=True
            )

        if place_order:

            clean_name = customer_name.strip()
            clean_mobile = mobile.strip()
            clean_address = address.strip()

            if not clean_name:

                st.error("Please enter your name.")

            elif not re.fullmatch(
                r"[6-9]\d{9}",
                clean_mobile
            ):

                st.error(
                    "Please enter a valid 10-digit Indian mobile number."
                )

            elif not clean_address:

                st.error(
                    "Please enter your delivery address."
                )

            elif total <= 0:

                st.error(
                    "Your cart is empty. Please add a product before checkout."
                )

            else:

                order_id = (
                    "RZ"
                    + uuid.uuid4().hex[:8].upper()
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
                    "items": dict(st.session_state.cart),
                    "status": "Pending"
                }

                save_order(order_details)

                st.session_state.orders.append(
                    order_details
                )

                st.session_state.last_order = order_details

                st.session_state.cart = {}

                st.rerun()

        st.caption(
            "Demo checkout only. This does not collect payment or create a real delivery booking."
        )


# --------------------------------------------------
# ADMIN ORDER MANAGEMENT
# --------------------------------------------------

elif page == "Admin Orders":

    st.header("📋 Admin Order Management")

    st.caption(
        "View customer orders, search by Order ID and update order status."
    )

    orders_df = load_saved_orders()

    if orders_df.empty:

        st.info(
            "No orders have been placed yet. Orders will appear here after checkout."
        )

    else:

        orders_df["total"] = pd.to_numeric(
            orders_df["total"],
            errors="coerce"
        ).fillna(0)

        total_orders = len(orders_df)

        total_sales = float(
            orders_df["total"].sum()
        )

        pending_orders = int(
            (orders_df["status"] == "Pending").sum()
        )

        delivered_orders = int(
            (orders_df["status"] == "Delivered").sum()
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Orders",
            total_orders
        )

        metric2.metric(
            "Total Sales",
            money(total_sales)
        )

        metric3.metric(
            "Pending Orders",
            pending_orders
        )

        metric4.metric(
            "Delivered Orders",
            delivered_orders
        )

        st.divider()

        search_order = st.text_input(
            "🔍 Search by Order ID or Customer Name",
            placeholder="Example: RZ12345678 or customer name"
        )

        filtered_orders = orders_df.copy()

        if search_order.strip():

            term = search_order.strip().lower()

            filtered_orders = filtered_orders[
                orders_df["order_id"].astype(str).str.lower().str.contains(
                    term,
                    na=False
                )
                |
                orders_df["customer_name"].astype(str).str.lower().str.contains(
                    term,
                    na=False
                )
            ]

        status_filter = st.selectbox(
            "Filter by Order Status",
            [
                "All",
                "Pending",
                "Confirmed",
                "Delivered",
                "Cancelled"
            ]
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
                ascending=False
            ).copy()

            display_orders["total"] = (
                display_orders["total"].apply(money)
            )

            display_orders["items"] = (
                display_orders["items"].apply(format_order_items)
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
                    "status": "Status"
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
                        "Status"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("✏️ Update Order Status")

        order_ids = (
            orders_df["order_id"].astype(str).tolist()
        )

        selected_order_id = st.selectbox(
            "Select Order ID",
            order_ids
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
            "Delivered",
            "Cancelled"
        ]

        selected_status = st.selectbox(
            "New Order Status",
            status_options,
            index=(
                status_options.index(current_status)
                if current_status in status_options
                else 0
            )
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
                f"**Products:** {format_order_items(selected_row['items'])}"
            )

            st.write(
                f"**Total:** {money(selected_row['total'])}"
            )

            st.write(
                f"**Current Status:** {current_status}"
            )

        if st.button(
            "💾 Save Order Status",
            use_container_width=True
        ):

            if update_saved_order_status(
                selected_order_id,
                selected_status
            ):

                st.success(
                    f"Order {selected_order_id} status updated to {selected_status}."
                )

                st.rerun()

            else:

                st.error(
                    "Could not update this order. Please try again."
                )

        st.caption(
            "Order records are stored locally in data/orders.csv. "
            "This demo does not process payments or arrange real delivery."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "© 2026 REPLYZO AI ASSISTANT | Smart Technology. Smarter Decisions."
)
