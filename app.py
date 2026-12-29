
import os
import re
import json
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from database import load_products, save_products

from supermarket_auth import (
    register_supermarket,
    login_supermarket,
    get_supermarket,
    get_all_supermarkets
)

from platform_database import (
    initialize_supermarket,
    load_supermarket_products,
    save_supermarket_products,
    load_supermarket_orders,
    save_supermarket_orders
)

# Optional AI integration
try:
    from ai_model import generate_ai_response
    AI_AVAILABLE = True
except Exception:
    AI_AVAILABLE = False

# Optional training engine
try:
    from training_engine import answer_training_question
    TRAINING_AVAILABLE = True
except Exception:
    TRAINING_AVAILABLE = False


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="REPLYZO AI ASSISTANT",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PATH SETTINGS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

LEGACY_ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")

WEBSITE_URL = "https://replyzo-ai-assistant.streamlit.app/"

os.makedirs(DATA_DIR, exist_ok=True)

ORDER_COLUMNS = [
    "Order_ID",
    "Customer_Name",
    "Mobile",
    "Address",
    "Payment_Method",
    "Payment_Status",
    "Items",
    "Total_Amount",
    "Order_Status",
    "Order_Date"
]

PRODUCT_COLUMNS = [
    "Product_ID",
    "Product_Name",
    "Category",
    "Price",
    "Stock",
    "Offer",
    "Description"
]


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #243b80;
}
.sub-title {
    color: #68738b;
    font-size: 15px;
}
.product-card {
    background: white;
    padding: 15px;
    border-radius: 14px;
    border: 1px solid #e7eaf2;
    margin-bottom: 12px;
}
.price {
    font-size: 22px;
    font-weight: bold;
    color: #1c8b55;
}
.offer {
    color: #e05252;
    font-weight: bold;
}
.footer {
    text-align: center;
    color: #7b8190;
    padding: 20px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SESSION STATE
# =========================================================

DEFAULT_SESSION = {
    "owner": None,
    "cart": {},
    "messages": [],
    "last_order": None,
    "pending_chat_order": {},
    "active_store_id": None
}

for key, value in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def money(amount):
    try:
        return f"₹{float(amount):,.2f}"
    except (ValueError, TypeError):
        return "₹0.00"


def normalize_text(value):
    value = str(value).lower().strip()
    value = re.sub(
        r"[^a-z0-9\u0B80-\u0BFF\s]",
        " ",
        value
    )
    return re.sub(r"\s+", " ", value)


def get_offer_percentage(offer):
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*%",
        str(offer)
    )

    if match:
        percentage = float(match.group(1))
        if 0 < percentage <= 100:
            return percentage

    return 0


def get_discounted_price(product):
    price = float(product["Price"])
    percentage = get_offer_percentage(product["Offer"])

    if percentage > 0:
        return price - (price * percentage / 100)

    return price


def empty_products():
    return pd.DataFrame(columns=PRODUCT_COLUMNS)


def normalize_products(products):
    if products is None:
        return empty_products()

    if not isinstance(products, pd.DataFrame):
        products = pd.DataFrame(products)

    products = products.copy()

    products.columns = [
        str(column).strip()
        for column in products.columns
    ]

    for column in PRODUCT_COLUMNS:
        if column not in products.columns:
            products[column] = ""

    for column in [
        "Product_ID",
        "Product_Name",
        "Category",
        "Offer",
        "Description"
    ]:
        products[column] = (
            products[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    products["Price"] = pd.to_numeric(
        products["Price"],
        errors="coerce"
    ).fillna(0)

    products["Stock"] = pd.to_numeric(
        products["Stock"],
        errors="coerce"
    ).fillna(0).astype(int)

    return products[PRODUCT_COLUMNS]


# =========================================================
# SUPERMARKET CONTEXT
# =========================================================

def get_query_supermarket_id():
    try:
        return str(
            st.query_params.get("supermarket", "")
        ).strip()
    except Exception:
        return ""


def find_registered_supermarket(supermarket_id):
    if not supermarket_id:
        return None

    for store in get_all_supermarkets():
        if str(store.get("supermarket_id")) == str(supermarket_id):
            return store

    return None


query_store_id = get_query_supermarket_id()
logged_owner = st.session_state.owner

if logged_owner:
    ACTIVE_STORE_ID = str(logged_owner["supermarket_id"])
    ACTIVE_STORE = get_supermarket(ACTIVE_STORE_ID)

elif query_store_id:
    ACTIVE_STORE = find_registered_supermarket(query_store_id)
    ACTIVE_STORE_ID = query_store_id if ACTIVE_STORE else None

else:
    ACTIVE_STORE = None
    ACTIVE_STORE_ID = "LEGACY_DEMO"


if query_store_id and not logged_owner and ACTIVE_STORE is None:
    st.error("இந்த QR code-க்கு இணைக்கப்பட்ட supermarket கிடைக்கவில்லை.")
    st.info("Please contact the supermarket owner.")
    st.stop()


# =========================================================
# LOAD ACTIVE PRODUCTS
# =========================================================

def load_active_products():
    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        return normalize_products(load_products())

    if not ACTIVE_STORE_ID:
        return empty_products()

    initialize_supermarket(ACTIVE_STORE_ID)

    return normalize_products(
        load_supermarket_products(ACTIVE_STORE_ID)
    )


try:
    df = load_active_products()
except Exception as error:
    st.error(f"Product database loading error: {error}")
    st.stop()


# =========================================================
# SAVE ACTIVE PRODUCTS
# =========================================================

def save_active_products(products):
    products = normalize_products(products)

    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        result = save_products(products)
    else:
        result = save_supermarket_products(
            ACTIVE_STORE_ID,
            products
        )

    if result is False:
        raise RuntimeError("Product database save failed.")

    return True


# =========================================================
# STORE-SPECIFIC PATHS
# =========================================================

def get_active_image_directories():
    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        return [
            BASE_DIR,
            os.path.join(BASE_DIR, "images")
        ]

    store_folder = os.path.join(
        DATA_DIR,
        "supermarkets",
        ACTIVE_STORE_ID
    )

    return [
        os.path.join(store_folder, "images")
    ]


def get_active_orders_file():
    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        return LEGACY_ORDERS_FILE

    store_folder = os.path.join(
        DATA_DIR,
        "supermarkets",
        ACTIVE_STORE_ID
    )

    os.makedirs(store_folder, exist_ok=True)

    return os.path.join(store_folder, "orders.csv")


IMAGE_DIRS = get_active_image_directories()
ORDERS_FILE = get_active_orders_file()


# =========================================================
# RESET CUSTOMER SESSION WHEN STORE CHANGES
# =========================================================

if st.session_state.active_store_id != ACTIVE_STORE_ID:
    st.session_state.cart = {}
    st.session_state.messages = []
    st.session_state.last_order = None
    st.session_state.pending_chat_order = {}
    st.session_state.active_store_id = ACTIVE_STORE_ID


# =========================================================
# PRODUCT LOOKUP
# =========================================================

def get_product_by_id(product_id):
    result = df[
        df["Product_ID"].astype(str).str.lower()
        == str(product_id).lower()
    ]

    if result.empty:
        return None

    return result.iloc[0]


# =========================================================
# PRODUCT IMAGE FINDER
# =========================================================

def get_product_image(product):
    product_id = str(product["Product_ID"]).strip()
    product_name = str(product["Product_Name"]).strip()

    possible_names = [
        product_id,
        product_name,
        product_name.replace(" ", "_"),
        product_name.replace(" ", ""),
        product_name.replace(" ", "-")
    ]

    extensions = [".jpg", ".jpeg", ".png", ".webp"]

    for image_directory in IMAGE_DIRS:
        if not os.path.isdir(image_directory):
            continue

        try:
            available_files = os.listdir(image_directory)
        except OSError:
            continue

        for available_file in available_files:
            filename, extension = os.path.splitext(available_file)

            if extension.lower() not in extensions:
                continue

            for possible_name in possible_names:
                if filename.lower() == possible_name.lower():
                    full_path = os.path.join(
                        image_directory,
                        available_file
                    )

                    if os.path.isfile(full_path):
                        return full_path

    return None


# =========================================================
# PRODUCT ALIASES
# =========================================================

PRODUCT_ALIASES = {
    "rice": [
        "arisi", "அரிசி", "rice", "pacharisi",
        "ponni rice", "raw rice"
    ],
    "sugar": ["sakkarai", "சர்க்கரை", "sugar"],
    "oil": ["ennai", "எண்ணெய்", "oil", "cooking oil"],
    "milk": ["paal", "பால்", "milk"],
    "biscuits": ["biscuit", "biscuits", "பிஸ்கட்"],
    "soap": ["soap", "சோப்பு"],
    "shampoo": ["shampoo", "ஷாம்பு"],
    "tea": ["tea", "தேயிலை", "tea powder"],
    "coffee": ["coffee", "காபி"],
    "toothpaste": ["toothpaste", "பற்பசை"],
    "wheat flour": ["wheat flour", "atta", "கோதுமை மாவு"],
    "detergent": ["detergent", "washing powder", "சலவை தூள்"],
    "eggs": ["egg", "eggs", "முட்டை"],
    "apple": ["apple", "ஆப்பிள்"],
    "banana": ["banana", "வாழைப்பழம்"]
}


def find_product(question):
    question = normalize_text(question)

    for _, product in df.iterrows():
        product_name = normalize_text(product["Product_Name"])

        if product_name and product_name in question:
            return product

    for alias_group, aliases in PRODUCT_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_text(alias)

            if normalized_alias in question:
                for _, product in df.iterrows():
                    product_name = normalize_text(
                        product["Product_Name"]
                    )

                    if (
                        alias_group in product_name
                        or product_name in normalize_text(alias_group)
                    ):
                        return product

    words = question.split()

    for _, product in df.iterrows():
        product_name = normalize_text(product["Product_Name"])

        for word in words:
            if len(word) >= 3 and word in product_name:
                return product

    return None


# =========================================================
# PRODUCT DETAILS DISPLAY
# =========================================================

def display_chat_product_details(product):
    image_path = get_product_image(product)

    st.markdown("---")
    st.subheader(f"🛒 {product['Product_Name']}")

    if image_path:
        st.image(
            image_path,
            caption=str(product["Product_Name"]),
            width=350
        )
    else:
        st.caption(
            f"Product image unavailable: {product['Product_ID']}"
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Product ID**")
        st.write(product["Product_ID"])

        st.markdown("**Category**")
        st.write(product["Category"])

        st.markdown("**Regular Price**")
        st.write(money(product["Price"]))

    with col2:
        st.markdown("**Current Price**")
        st.markdown(
            f"<h3 style='color:#16834a;'>"
            f"{money(get_discounted_price(product))}</h3>",
            unsafe_allow_html=True
        )

        st.markdown("**Available Stock**")
        st.write(product["Stock"])

        st.markdown("**Offer**")
        st.write(product["Offer"] or "No current offer")

    st.markdown("**Product Description**")
    st.write(product["Description"] or "No description available.")
    st.markdown("---")


# =========================================================
# CART FUNCTIONS
# =========================================================

def add_to_cart(product, quantity=1):
    product_id = str(product["Product_ID"])
    quantity = max(1, int(quantity))

    current_quantity = st.session_state.cart.get(product_id, 0)
    new_quantity = current_quantity + quantity
    available_stock = int(product["Stock"])

    if available_stock <= 0:
        return False, "This product is out of stock."

    if new_quantity > available_stock:
        return False, f"Only {available_stock} items are available."

    st.session_state.cart[product_id] = new_quantity

    return True, (
        f"{quantity} x {product['Product_Name']} added to cart."
    )


def remove_from_cart(product_id):
    st.session_state.cart.pop(product_id, None)


def get_cart_items():
    items = []

    for product_id, quantity in st.session_state.cart.items():
        product = get_product_by_id(product_id)

        if product is None:
            continue

        price = get_discounted_price(product)

        items.append({
            "Product_ID": product_id,
            "Product_Name": product["Product_Name"],
            "Quantity": int(quantity),
            "Price": price,
            "Total": price * int(quantity)
        })

    return items


def get_cart_total():
    return sum(item["Total"] for item in get_cart_items())


def get_cart_count():
    return sum(st.session_state.cart.values())


def show_cart_text():
    items = get_cart_items()

    if not items:
        return "🛒 Your cart is empty."

    lines = ["🛒 **Your Shopping Cart**\n"]

    for item in items:
        lines.append(
            f"- {item['Product_Name']} x "
            f"{item['Quantity']} = {money(item['Total'])}"
        )

    lines.append(
        f"\n**Total Amount: {money(get_cart_total())}**"
    )
    lines.append("\nType **checkout** to place your order.")

    return "\n".join(lines)


# =========================================================
# ORDER MANAGEMENT
# =========================================================

def load_saved_orders():
    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        if not os.path.exists(ORDERS_FILE):
            return pd.DataFrame(columns=ORDER_COLUMNS)

        try:
            orders = pd.read_csv(ORDERS_FILE)
        except Exception:
            return pd.DataFrame(columns=ORDER_COLUMNS)

    else:
        try:
            orders = load_supermarket_orders(ACTIVE_STORE_ID)
        except Exception:
            return pd.DataFrame(columns=ORDER_COLUMNS)

    if orders is None:
        return pd.DataFrame(columns=ORDER_COLUMNS)

    orders = pd.DataFrame(orders)

    for column in ORDER_COLUMNS:
        if column not in orders.columns:
            orders[column] = ""

    return orders[ORDER_COLUMNS]


def save_order(order):
    orders = load_saved_orders()

    orders = pd.concat(
        [orders, pd.DataFrame([order])],
        ignore_index=True
    )

    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        temp_file = ORDERS_FILE + ".tmp"

        os.makedirs(
            os.path.dirname(ORDERS_FILE),
            exist_ok=True
        )

        orders.to_csv(temp_file, index=False)
        os.replace(temp_file, ORDERS_FILE)

    else:
        result = save_supermarket_orders(
            ACTIVE_STORE_ID,
            orders
        )

        if result is False:
            raise RuntimeError("Unable to save supermarket order.")

    return True


def update_order_status(order_id, new_status):
    orders = load_saved_orders()

    if orders.empty:
        return False

    matching = (
        orders["Order_ID"].astype(str) == str(order_id)
    )

    if not matching.any():
        return False

    orders.loc[matching, "Order_Status"] = new_status

    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        temp_file = ORDERS_FILE + ".tmp"
        orders.to_csv(temp_file, index=False)
        os.replace(temp_file, ORDERS_FILE)
    else:
        result = save_supermarket_orders(
            ACTIVE_STORE_ID,
            orders
        )

        if result is False:
            return False

    return True


# =========================================================
# STOCK VALIDATION AND ORDER CREATION
# =========================================================

def create_order(
    customer_name,
    mobile,
    address,
    payment_method
):
    global df

    cart = dict(st.session_state.cart)

    if not cart:
        st.error("Your shopping cart is empty.")
        return None

    # Load the latest saved product data.
    try:
        if ACTIVE_STORE_ID == "LEGACY_DEMO":
            latest_products = normalize_products(load_products())
        else:
            latest_products = normalize_products(
                load_supermarket_products(ACTIVE_STORE_ID)
            )
    except Exception as error:
        st.error(f"Unable to load latest stock: {error}")
        return None

    if latest_products.empty:
        st.error("No products are available.")
        return None

    # Validate all products before changing stock.
    for product_id, quantity in cart.items():
        matching = latest_products[
            latest_products["Product_ID"].astype(str)
            == str(product_id)
        ]

        if matching.empty:
            st.error(
                f"Product {product_id} is no longer available."
            )
            return None

        available_stock = int(matching.iloc[0]["Stock"])

        if available_stock < int(quantity):
            product_name = matching.iloc[0]["Product_Name"]

            st.error(
                f"Insufficient stock for {product_name}. "
                f"Available: {available_stock}, "
                f"Requested: {quantity}"
            )
            return None

    # Prepare order items using the latest prices and offers.
    items = []

    for product_id, quantity in cart.items():
        matching = latest_products[
            latest_products["Product_ID"].astype(str)
            == str(product_id)
        ]

        product = matching.iloc[0]
        price = get_discounted_price(product)

        items.append({
            "Product_ID": str(product["Product_ID"]),
            "Product_Name": str(product["Product_Name"]),
            "Quantity": int(quantity),
            "Price": float(price),
            "Total": float(price * int(quantity))
        })

    # Keep original stock for rollback if order saving fails.
    original_products = latest_products.copy()
    updated_products = latest_products.copy()

    # Deduct stock.
    for product_id, quantity in cart.items():
        mask = (
            updated_products["Product_ID"].astype(str)
            == str(product_id)
        )

        updated_products.loc[mask, "Stock"] = (
            updated_products.loc[mask, "Stock"].astype(int)
            - int(quantity)
        )

    updated_products = normalize_products(updated_products)

    # Save updated stock first.
    try:
        save_active_products(updated_products)
    except Exception as error:
        st.error(f"Stock update failed: {error}")
        return None

    order_id = "RZ" + uuid.uuid4().hex[:8].upper()

    total_amount = sum(
        item["Total"] for item in items
    )

    order = {
        "Order_ID": order_id,
        "Customer_Name": customer_name,
        "Mobile": mobile,
        "Address": address,
        "Payment_Method": payment_method,
        "Payment_Status": "Not Paid - Demo",
        "Items": json.dumps(items, ensure_ascii=False),
        "Total_Amount": total_amount,
        "Order_Status": "Confirmed",
        "Order_Date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    # Save order. Restore stock if order save fails.
    try:
        save_order(order)

    except Exception as error:
        try:
            save_active_products(original_products)
        except Exception as rollback_error:
            st.error(
                "Critical error: order save failed and stock rollback "
                f"also failed: {rollback_error}"
            )

        st.error(f"Order saving failed: {error}")
        return None

    # Update current page data after successful order.
    df = updated_products.copy()

    st.session_state.last_order = order
    st.session_state.cart = {}

    return order


# =========================================================
# PRODUCT CARD
# =========================================================

def display_product_card(product, key_prefix="product"):
    product_id = str(product["Product_ID"])
    image_path = get_product_image(product)

    st.markdown(
        '<div class="product-card">',
        unsafe_allow_html=True
    )

    if image_path:
        st.image(image_path, use_container_width=True)
    else:
        st.caption(f"Image unavailable: {product_id}")

    st.subheader(str(product["Product_Name"]))
    st.caption(f"Category: {product['Category']}")

    price = get_discounted_price(product)

    if get_offer_percentage(product["Offer"]) > 0:
        st.markdown(
            f"""
            <div class="price">{money(price)}</div>
            <div class="offer">
                {product['Offer']}
                <del>{money(product['Price'])}</del>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="price">{money(price)}</div>',
            unsafe_allow_html=True
        )

    st.write(f"Stock: {product['Stock']}")

    if int(product["Stock"]) > 0:
        quantity = st.number_input(
            "Quantity",
            min_value=1,
            max_value=max(1, int(product["Stock"])),
            value=1,
            key=f"{key_prefix}_qty_{product_id}"
        )

        if st.button(
            "🛒 Add to Cart",
            key=f"{key_prefix}_add_{product_id}",
            use_container_width=True
        ):
            success, message = add_to_cart(product, quantity)

            if success:
                st.success(message)
            else:
                st.error(message)

            st.rerun()
    else:
        st.error("Out of stock")

    st.markdown("</div>", unsafe_allow_html=True)


def display_product_grid(products, key_prefix="grid", columns=3):
    if products.empty:
        st.info("No products found.")
        return

    product_columns = st.columns(columns)

    for index, (_, product) in enumerate(products.iterrows()):
        with product_columns[index % columns]:
            display_product_card(
                product,
                key_prefix=f"{key_prefix}_{index}"
            )


# =========================================================
# CHATBOT HELPERS
# =========================================================

def is_any(text, words):
    text = normalize_text(text)

    return any(
        normalize_text(word) in text
        for word in words
    )


def extract_quantity(question):
    question = normalize_text(question)

    patterns = [
        r"\bqty\s*(\d+)\b",
        r"\bquantity\s*(\d+)\b",
        r"\b(\d+)\s*(?:pcs|pieces|items|numbers|nos)\b",
        r"\b(?:add|buy|order|need|want)\s+(\d+)\b",
        r"\b(\d+)\s+(?:add|buy|order|please)\b"
    ]

    for pattern in patterns:
        match = re.search(pattern, question)

        if match:
            return max(1, int(match.group(1)))

    return 1


def is_add_to_cart_intent(question):
    return is_any(
        question,
        [
            "add to cart",
            "add cart",
            "add pannunga",
            "add pannu",
            "cart la add",
            "buy",
            "purchase",
            "order this",
            "add product",
            "venum",
            "வேண்டும்",
            "சேர்க்க"
        ]
    )


def build_product_context():
    context = []

    for _, product in df.iterrows():
        context.append({
            "Product_ID": str(product["Product_ID"]),
            "Product_Name": str(product["Product_Name"]),
            "Category": str(product["Category"]),
            "Price": float(product["Price"]),
            "Stock": int(product["Stock"]),
            "Offer": str(product["Offer"]),
            "Description": str(product["Description"])
        })

    return context


def ask_ai(question):
    if not AI_AVAILABLE:
        return None

    try:
        history = st.session_state.messages[-8:]

        response = generate_ai_response(
            question,
            products_context=build_product_context(),
            conversation_history=history
        )

        if response and str(response).strip():
            return str(response).strip()

        return None

    except Exception as error:
        print("AI response failed:", type(error).__name__)
        return None


# =========================================================
# CHATBOT TEXT RESPONSES
# =========================================================

def product_details_response(product):
    return (
        f"🛒 **{product['Product_Name']}**\n\n"
        f"Product ID: {product['Product_ID']}\n\n"
        f"Category: {product['Category']}\n\n"
        f"Regular Price: {money(product['Price'])}\n\n"
        f"Current Price: {money(get_discounted_price(product))}\n\n"
        f"Available Stock: {product['Stock']}\n\n"
        f"Offer: {product['Offer']}\n\n"
        f"Description: {product['Description']}"
    )


def show_all_products_text():
    if df.empty:
        return "No products are available in this supermarket yet."

    lines = ["🛒 **Available Products**\n"]

    for _, product in df.iterrows():
        lines.append(
            f"- **{product['Product_Name']}** — "
            f"{money(get_discounted_price(product))} "
            f"| Stock: {product['Stock']}"
        )

    return "\n".join(lines)


def show_offers_text():
    offers = []

    for _, product in df.iterrows():
        if get_offer_percentage(product["Offer"]) > 0:
            offers.append(
                f"- **{product['Product_Name']}**: "
                f"{product['Offer']} — "
                f"{money(get_discounted_price(product))}"
            )

    if not offers:
        return "Currently there are no active offers."

    return "🎉 **Available Offers**\n\n" + "\n".join(offers)


def show_categories_text():
    categories = (
        df["Category"].dropna().unique().tolist()
    )

    if not categories:
        return "No categories available."

    return (
        "📂 **Available Categories**\n\n"
        + "\n".join(f"- {category}" for category in categories)
    )


# =========================================================
# CHAT CHECKOUT
# =========================================================

def start_chat_checkout():
    if not st.session_state.cart:
        return "Your cart is empty. Add products before checkout."

    st.session_state.pending_chat_order = {
        "step": "name",
        "customer_name": "",
        "mobile": "",
        "address": "",
        "payment_method": ""
    }

    return "Let's place your order!\n\nPlease enter your **name**."


def handle_pending_chat_checkout(question):
    pending = st.session_state.pending_chat_order
    text = str(question).strip()
    normalized = normalize_text(text)

    if normalized in ["cancel", "stop", "cancel order"]:
        st.session_state.pending_chat_order = {}
        return "Checkout cancelled."

    step = pending.get("step")

    if step == "name":
        if len(text) < 2:
            return "Please enter a valid customer name."

        pending["customer_name"] = text
        pending["step"] = "mobile"

        return "Please enter your 10-digit mobile number."

    if step == "mobile":
        mobile = re.sub(r"\D", "", text)

        if len(mobile) != 10:
            return "Please enter a valid 10-digit mobile number."

        pending["mobile"] = mobile
        pending["step"] = "address"

        return "Please enter your delivery address."

    if step == "address":
        if len(text) < 5:
            return "Please enter a valid address."

        pending["address"] = text
        pending["step"] = "payment"

        return (
            "Choose your payment method:\n\n"
            "1. Cash on Delivery\n"
            "2. UPI (Demo)\n\n"
            "Type COD or UPI."
        )

    if step == "payment":
        if normalized in ["cod", "cash", "cash on delivery", "1"]:
            pending["payment_method"] = "Cash on Delivery"

        elif normalized in ["upi", "2"]:
            pending["payment_method"] = "UPI - Demo"

        else:
            return "Please type COD or UPI."

        pending["step"] = "confirm"

        return (
            "Please confirm your order:\n\n"
            f"Customer: {pending['customer_name']}\n\n"
            f"Mobile: {pending['mobile']}\n\n"
            f"Address: {pending['address']}\n\n"
            f"Payment: {pending['payment_method']}\n\n"
            f"Total: {money(get_cart_total())}\n\n"
            "Type **YES** to confirm or **CANCEL** to stop."
        )

    if step == "confirm":
        if normalized in ["yes", "confirm", "ok", "ஆம்"]:
            order = create_order(
                pending["customer_name"],
                pending["mobile"],
                pending["address"],
                pending["payment_method"]
            )

            st.session_state.pending_chat_order = {}

            if order is None:
                return (
                    "Unable to create order. "
                    "Please check your cart and stock."
                )

            return (
                "🎉 **Order Confirmed Successfully!**\n\n"
                f"Order ID: {order['Order_ID']}\n\n"
                f"Total: {money(order['Total_Amount'])}\n\n"
                "Payment Status: Not Paid - Demo\n\n"
                "Thank you for shopping with REPLYZO!"
            )

        return "Type YES to confirm or CANCEL to stop."

    return None


# =========================================================
# CHATBOT RESPONSE ENGINE
# =========================================================

def chatbot_response(question):
    question = str(question).strip()

    if not question:
        return "Please enter your question."

    normalized = normalize_text(question)

    if st.session_state.pending_chat_order:
        return handle_pending_chat_checkout(question)

    if is_any(normalized, ["hello", "hi", "hey", "vanakkam", "வணக்கம்"]):
        return (
            "Hello! 👋 Welcome to REPLYZO Supermarket AI Assistant.\n\n"
            "I can help you with product details, prices, offers, "
            "stock availability and shopping orders.\n\n"
            "What would you like to know?"
        )

    if is_any(normalized, ["help", "what can you do", "features", "உதவி"]):
        return (
            "🤖 **REPLYZO AI ASSISTANT HELP**\n\n"
            "1. Show all products\n"
            "2. Product price\n"
            "3. Product stock\n"
            "4. Available offers\n"
            "5. Product details with image\n"
            "6. Add products to cart\n"
            "7. View shopping cart\n"
            "8. Checkout\n"
            "9. Available categories\n\n"
            "Example: Rice details"
        )

    if is_any(normalized, ["clear cart", "empty cart", "remove all"]):
        st.session_state.cart = {}
        return "Your shopping cart has been cleared."

    if is_any(normalized, ["show cart", "view cart", "my cart", "cart details"]):
        return show_cart_text()

    if is_any(normalized, ["checkout", "place order", "buy now", "order products"]):
        return start_chat_checkout()

    if is_any(
        normalized,
        ["all products", "show products", "list products",
         "available products", "product list"]
    ):
        return show_all_products_text()

    if is_any(
        normalized,
        ["offers", "discount", "offer products", "special offer", "sale"]
    ):
        return show_offers_text()

    if is_any(
        normalized,
        ["categories", "category list", "product categories"]
    ):
        return show_categories_text()

    product = find_product(question)

    if product is not None:
        if is_add_to_cart_intent(normalized):
            quantity = extract_quantity(question)

            success, message = add_to_cart(product, quantity)

            if success:
                return (
                    f"✅ {message}\n\n"
                    f"Current Cart Total: {money(get_cart_total())}"
                )

            return message

        return product_details_response(product)

    if is_any(normalized, ["low stock", "running out", "less stock"]):
        low_stock = df[df["Stock"] <= 5]

        if low_stock.empty:
            return "There are no low-stock products currently."

        lines = ["⚠️ **Low Stock Products**\n"]

        for _, item in low_stock.iterrows():
            lines.append(
                f"- {item['Product_Name']}: {item['Stock']} items"
            )

        return "\n".join(lines)

    if is_any(normalized, ["total products", "number of products", "product count"]):
        return f"Total available products: **{len(df)}**"

    if is_any(normalized, ["total stock", "stock count"]):
        return (
            f"Total available stock quantity: "
            f"**{int(df['Stock'].sum())}**"
        )

    budget_match = re.search(
        r"(?:under|below|within|budget|less than)\s*₹?\s*(\d+)",
        normalized
    )

    if budget_match:
        budget = float(budget_match.group(1))
        affordable = df[df["Price"] <= budget].copy()

        if affordable.empty:
            return f"No products found under {money(budget)}."

        lines = [f"🛍️ **Products under {money(budget)}**\n"]

        for _, item in affordable.iterrows():
            lines.append(
                f"- {item['Product_Name']}: "
                f"{money(get_discounted_price(item))}"
            )

        return "\n".join(lines)

    ai_response = ask_ai(question)

    if ai_response:
        return ai_response

    if TRAINING_AVAILABLE:
        try:
            training_response = answer_training_question(question)

            if training_response:
                return str(training_response)
        except Exception:
            pass

    return (
        "I'm not sure about that question yet. 🤖\n\n"
        "You can ask me about product prices, stock, offers, "
        "product details, cart or checkout.\n\n"
        "Example: What is the price of Rice?"
    )


# =========================================================
# OWNER QR GENERATION
# =========================================================

def generate_owner_qr(supermarket_id):
    try:
        import qrcode

        folder = os.path.join(
            DATA_DIR,
            "supermarkets",
            supermarket_id
        )

        os.makedirs(folder, exist_ok=True)

        qr_url = (
            WEBSITE_URL
            + "?supermarket="
            + supermarket_id
        )

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_H,
            box_size=12,
            border=4
        )

        qr.add_data(qr_url)
        qr.make(fit=True)

        image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        qr_path = os.path.join(folder, "qr_code.png")
        image.save(qr_path)

        return qr_path, qr_url

    except Exception as error:
        st.error(f"QR generation error: {error}")
        return None, None


# =========================================================
# OWNER LOGIN / REGISTRATION PAGE
# =========================================================

def show_owner_portal():
    st.title("🏪 REPLYZO Supermarket Owner Portal")

    if st.session_state.owner:
        owner = st.session_state.owner

        st.success(
            f"Welcome, {owner['owner_name']}!"
        )

        st.write(f"**Supermarket:** {owner['supermarket_name']}")
        st.write(f"**Supermarket ID:** {owner['supermarket_id']}")
        st.write(f"**Email:** {owner['email']}")
        st.write(f"**Mobile:** {owner['mobile']}")
        st.write(f"**Address:** {owner['address']}")

        st.info(
            "Your owner dashboard and product management are available "
            "from the Owner Dashboard navigation."
        )

        if st.button("Logout", use_container_width=True):
            st.session_state.owner = None
            st.session_state.cart = {}
            st.session_state.messages = []
            st.session_state.pending_chat_order = {}
            st.session_state.active_store_id = None
            st.rerun()

        return

    register_tab, login_tab = st.tabs([
        "Register Supermarket",
        "Owner Login"
    ])

    with register_tab:
        st.subheader("Register Your Supermarket")

        with st.form("supermarket_registration_form"):
            supermarket_name = st.text_input("Supermarket Name")
            owner_name = st.text_input("Owner Name")
            mobile = st.text_input("Mobile Number", max_chars=10)
            email = st.text_input("Email Address")
            address = st.text_area("Supermarket Address")
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Register Supermarket",
                use_container_width=True
            )

            if submitted:
                if not all([
                    supermarket_name.strip(),
                    owner_name.strip(),
                    mobile.strip(),
                    email.strip(),
                    address.strip(),
                    password
                ]):
                    st.error("Please fill all fields.")

                elif password != confirm_password:
                    st.error("Passwords do not match.")

                else:
                    try:
                        result = register_supermarket(
                            supermarket_name,
                            owner_name,
                            mobile,
                            email,
                            address,
                            password
                        )

                        store_id = result["supermarket_id"]

                        initialize_supermarket(store_id)

                        qr_path, qr_url = generate_owner_qr(store_id)

                        st.success("Supermarket registered successfully!")
                        st.write(f"**Supermarket ID:** {store_id}")

                        if qr_path and os.path.exists(qr_path):
                            st.image(
                                qr_path,
                                caption="Your Supermarket QR Code",
                                width=250
                            )

                            with open(qr_path, "rb") as file:
                                st.download_button(
                                    "Download Supermarket QR",
                                    data=file,
                                    file_name=f"{store_id}_QR.png",
                                    mime="image/png"
                                )

                        if qr_url:
                            st.code(qr_url)

                        st.info(
                            "Now open the Owner Login tab and log in "
                            "using your registered email and password."
                        )

                    except ValueError as error:
                        st.error(str(error))

                    except Exception as error:
                        st.error(f"Registration failed: {error}")

    with login_tab:
        st.subheader("Owner Login")

        with st.form("owner_login_form"):
            email = st.text_input("Registered Email")
            password = st.text_input(
                "Password",
                type="password",
                key="owner_login_password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

            if submitted:
                owner = login_supermarket(email, password)

                if owner:
                    st.session_state.owner = owner
                    st.session_state.active_store_id = None
                    st.session_state.cart = {}
                    st.session_state.messages = []
                    st.session_state.pending_chat_order = {}

                    initialize_supermarket(
                        owner["supermarket_id"]
                    )

                    st.success("Login successful!")
                    st.rerun()

                else:
                    st.error(
                        "Invalid email or password, or account inactive."
                    )


# =========================================================
# OWNER ACCESS CHECK
# =========================================================

def owner_has_access():
    owner = st.session_state.owner

    if not owner:
        return False

    return (
        str(owner.get("supermarket_id"))
        == str(ACTIVE_STORE_ID)
    )


# =========================================================
# OWNER DASHBOARD
# =========================================================

def show_owner_dashboard():
    st.title("🏪 Supermarket Owner Dashboard")

    if not owner_has_access():
        st.warning("Please log in using your supermarket owner account.")
        show_owner_portal()
        return

    owner = st.session_state.owner

    st.caption(
        f"{owner['supermarket_name']} | ID: {owner['supermarket_id']}"
    )

    orders = load_saved_orders()

    total_stock = int(df["Stock"].sum()) if not df.empty else 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Products", len(df))
    col2.metric("Total Stock", total_stock)
    col3.metric("Orders", len(orders))

    revenue = (
        pd.to_numeric(
            orders["Total_Amount"],
            errors="coerce"
        ).fillna(0).sum()
        if not orders.empty else 0
    )

    col4.metric("Order Value", money(revenue))

    st.divider()

    st.subheader("Your Supermarket QR Code")

    qr_path = os.path.join(
        DATA_DIR,
        "supermarkets",
        ACTIVE_STORE_ID,
        "qr_code.png"
    )

    if not os.path.exists(qr_path):
        qr_path, qr_url = generate_owner_qr(ACTIVE_STORE_ID)
    else:
        qr_url = WEBSITE_URL + "?supermarket=" + ACTIVE_STORE_ID

    if qr_path and os.path.exists(qr_path):
        st.image(qr_path, width=230)

        with open(qr_path, "rb") as file:
            st.download_button(
                "Download QR Code",
                data=file,
                file_name=f"{ACTIVE_STORE_ID}_QR.png",
                mime="image/png"
            )

        st.write("Customer QR URL:")
        st.code(qr_url)

    st.divider()

    st.subheader("Recent Orders")

    if orders.empty:
        st.info("No orders received yet.")
    else:
        st.dataframe(
            orders.tail(10).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# OWNER PRODUCT MANAGEMENT
# =========================================================

def show_owner_products():
    global df

    st.title("📦 Manage Your Products")

    if not owner_has_access():
        st.warning("Owner login required.")
        return

    st.caption(
        f"Products for {st.session_state.owner['supermarket_name']}"
    )

    st.subheader("Add New Product")

    with st.form("add_product_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            product_name = st.text_input("Product Name")
            category = st.text_input("Category")
            price = st.number_input(
                "Price (₹)",
                min_value=0.0,
                step=1.0
            )

        with col2:
            stock = st.number_input(
                "Stock Quantity",
                min_value=0,
                step=1
            )
            offer = st.text_input(
                "Offer",
                placeholder="Example: 10% or 0%"
            )
            description = st.text_area("Description")

        uploaded_image = st.file_uploader(
            "Upload Product Image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        submitted = st.form_submit_button(
            "Add Product",
            use_container_width=True
        )

        if submitted:
            if not product_name.strip():
                st.error("Product name is required.")

            elif price <= 0:
                st.error("Please enter a valid product price.")

            else:
                existing_names = (
                    df["Product_Name"]
                    .astype(str)
                    .str.lower()
                    .tolist()
                )

                if product_name.strip().lower() in existing_names:
                    st.error("This product name already exists.")
                else:
                    product_id = "P" + uuid.uuid4().hex[:8].upper()

                    new_product = {
                        "Product_ID": product_id,
                        "Product_Name": product_name.strip(),
                        "Category": category.strip(),
                        "Price": float(price),
                        "Stock": int(stock),
                        "Offer": offer.strip() or "0%",
                        "Description": description.strip()
                    }

                    updated = pd.concat(
                        [df, pd.DataFrame([new_product])],
                        ignore_index=True
                    )

                    try:
                        save_active_products(updated)

                        if uploaded_image:
                            image_folder = os.path.join(
                                DATA_DIR,
                                "supermarkets",
                                ACTIVE_STORE_ID,
                                "images"
                            )

                            os.makedirs(image_folder, exist_ok=True)

                            extension = os.path.splitext(
                                uploaded_image.name
                            )[1].lower()

                            image_path = os.path.join(
                                image_folder,
                                product_id + extension
                            )

                            with open(image_path, "wb") as file:
                                file.write(uploaded_image.getbuffer())

                        st.success(
                            f"{product_name} added successfully!"
                        )
                        st.rerun()

                    except Exception as error:
                        st.error(f"Product save failed: {error}")

    st.divider()

    st.subheader("Existing Products")

    if df.empty:
        st.info("No products added yet.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Edit Product")

    product_ids = df["Product_ID"].astype(str).tolist()

    selected_id = st.selectbox(
        "Select Product",
        product_ids,
        key="owner_edit_product_id"
    )

    selected = get_product_by_id(selected_id)

    if selected is not None:
        with st.form("edit_product_form"):
            edit_name = st.text_input(
                "Product Name",
                value=str(selected["Product_Name"])
            )

            edit_category = st.text_input(
                "Category",
                value=str(selected["Category"])
            )

            edit_price = st.number_input(
                "Price",
                min_value=0.0,
                value=float(selected["Price"]),
                step=1.0
            )

            edit_stock = st.number_input(
                "Stock",
                min_value=0,
                value=int(selected["Stock"]),
                step=1
            )

            edit_offer = st.text_input(
                "Offer",
                value=str(selected["Offer"])
            )

            edit_description = st.text_area(
                "Description",
                value=str(selected["Description"])
            )

            edit_image = st.file_uploader(
                "Replace Product Image (optional)",
                type=["jpg", "jpeg", "png", "webp"],
                key="edit_product_image"
            )

            update_submitted = st.form_submit_button(
                "Save Product Changes",
                use_container_width=True
            )

            if update_submitted:
                updated = df.copy()

                mask = (
                    updated["Product_ID"].astype(str)
                    == str(selected_id)
                )

                updated.loc[mask, "Product_Name"] = edit_name.strip()
                updated.loc[mask, "Category"] = edit_category.strip()
                updated.loc[mask, "Price"] = float(edit_price)
                updated.loc[mask, "Stock"] = int(edit_stock)
                updated.loc[mask, "Offer"] = edit_offer.strip()
                updated.loc[mask, "Description"] = edit_description.strip()

                try:
                    save_active_products(updated)

                    if edit_image:
                        image_folder = os.path.join(
                            DATA_DIR,
                            "supermarkets",
                            ACTIVE_STORE_ID,
                            "images"
                        )

                        os.makedirs(image_folder, exist_ok=True)

                        extension = os.path.splitext(
                            edit_image.name
                        )[1].lower()

                        image_path = os.path.join(
                            image_folder,
                            str(selected_id) + extension
                        )

                        with open(image_path, "wb") as file:
                            file.write(edit_image.getbuffer())

                    st.success("Product updated successfully!")
                    st.rerun()

                except Exception as error:
                    st.error(f"Product update failed: {error}")

    st.divider()

    st.subheader("Delete Product")

    delete_id = st.selectbox(
        "Select Product to Delete",
        df["Product_ID"].astype(str).tolist(),
        key="owner_delete_product_id"
    )

    confirm_delete = st.checkbox(
        "I confirm that I want to delete this product."
    )

    if st.button(
        "Delete Selected Product",
        type="secondary",
        use_container_width=True
    ):
        if not confirm_delete:
            st.warning("Please confirm before deleting.")
        else:
            updated = df[
                df["Product_ID"].astype(str) != str(delete_id)
            ].copy()

            try:
                save_active_products(updated)
                st.success("Product deleted successfully.")
                st.rerun()
            except Exception as error:
                st.error(f"Product deletion failed: {error}")


# =========================================================
# OWNER ORDER MANAGEMENT
# =========================================================

def show_owner_orders():
    st.title("📋 Manage Customer Orders")

    if not owner_has_access():
        st.warning("Owner login required.")
        return

    orders = load_saved_orders()

    if orders.empty:
        st.info("No orders received yet.")
        return

    col1, col2 = st.columns(2)

    col1.metric("Total Orders", len(orders))

    total_revenue = pd.to_numeric(
        orders["Total_Amount"],
        errors="coerce"
    ).fillna(0).sum()

    col2.metric("Order Value", money(total_revenue))

    st.divider()

    statuses = [
        "All",
        "Confirmed",
        "Pending",
        "Shipped",
        "Delivered",
        "Cancelled"
    ]

    selected_status = st.selectbox(
        "Filter by Order Status",
        statuses
    )

    filtered = orders.copy()

    if selected_status != "All":
        filtered = filtered[
            filtered["Order_Status"] == selected_status
        ]

    st.dataframe(
        filtered[
            [
                "Order_ID",
                "Customer_Name",
                "Mobile",
                "Total_Amount",
                "Order_Status",
                "Order_Date"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Update Order Status")

    order_ids = orders["Order_ID"].astype(str).tolist()

    selected_order_id = st.selectbox(
        "Select Order ID",
        order_ids
    )

    new_status = st.selectbox(
        "New Status",
        [
            "Confirmed",
            "Pending",
            "Shipped",
            "Delivered",
            "Cancelled"
        ]
    )

    if st.button(
        "Update Order Status",
        use_container_width=True
    ):
        if update_order_status(selected_order_id, new_status):
            st.success("Order status updated.")
            st.rerun()
        else:
            st.error("Unable to update order.")

    st.divider()

    st.subheader("Order Details")

    selected_order = orders[
        orders["Order_ID"].astype(str) == selected_order_id
    ]

    if not selected_order.empty:
        order = selected_order.iloc[0]

        st.write(f"**Customer:** {order['Customer_Name']}")
        st.write(f"**Mobile:** {order['Mobile']}")
        st.write(f"**Address:** {order['Address']}")
        st.write(f"**Payment:** {order['Payment_Method']}")
        st.write(f"**Payment Status:** {order['Payment_Status']}")
        st.write(f"**Total:** {money(order['Total_Amount'])}")

        try:
            order_items = json.loads(order["Items"])

            st.dataframe(
                pd.DataFrame(order_items),
                use_container_width=True,
                hide_index=True
            )
        except Exception:
            st.caption("Order item details could not be displayed.")


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    """
    <div style="text-align:center;padding:10px;">
        <h2 style="color:#243b80;">REPLYZO</h2>
        <p style="color:gray;">AI ASSISTANT</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

if st.session_state.owner:
    st.sidebar.success(
        st.session_state.owner["supermarket_name"]
    )

    page = st.sidebar.radio(
        "Owner Navigation",
        [
            "Owner Dashboard",
            "Manage Products",
            "Manage Orders",
            "Owner Portal"
        ]
    )

else:
    if ACTIVE_STORE_ID == "LEGACY_DEMO":
        page = st.sidebar.radio(
            "Navigation",
            [
                "Dashboard",
                "Products",
                "Offers",
                "AI Chatbot",
                "Shopping Cart",
                "Owner Portal"
            ]
        )

    else:
        page = st.sidebar.radio(
            "Navigation",
            [
                "Products",
                "Offers",
                "AI Chatbot",
                "Shopping Cart",
                "Owner Portal"
            ]
        )

st.sidebar.divider()

if not st.session_state.owner:
    st.sidebar.metric("Cart Items", get_cart_count())

if ACTIVE_STORE_ID == "LEGACY_DEMO":
    st.sidebar.caption("Legacy REPLYZO Demo")
elif ACTIVE_STORE:
    st.sidebar.caption(ACTIVE_STORE["supermarket_name"])

st.sidebar.caption(
    "Smart Technology. Smarter Decisions."
)


# =========================================================
# OWNER PAGES
# =========================================================

if page == "Owner Portal":
    show_owner_portal()

elif page == "Owner Dashboard":
    show_owner_dashboard()

elif page == "Manage Products":
    show_owner_products()

elif page == "Manage Orders":
    show_owner_orders()


# =========================================================
# CUSTOMER DASHBOARD
# =========================================================

elif page == "Dashboard":
    st.markdown(
        '<div class="main-title">🛒 REPLYZO AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Supermarket Management and AI Assistant'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    orders = load_saved_orders()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Products", len(df))
    col2.metric("Total Stock", int(df["Stock"].sum()) if not df.empty else 0)
    col3.metric(
        "Categories",
        int(df["Category"].nunique()) if not df.empty else 0
    )
    col4.metric("Total Orders", len(orders))

    st.divider()

    if df.empty:
        st.info("No products are available in this supermarket yet.")
    else:
        left, right = st.columns(2)

        with left:
            st.subheader("📊 Products by Category")

            category_data = (
                df.groupby("Category")["Product_ID"]
                .count()
                .reset_index()
            )

            category_data.columns = ["Category", "Products"]

            st.bar_chart(
                category_data.set_index("Category")
            )

        with right:
            st.subheader("📦 Stock by Product")

            stock_data = df[
                ["Product_Name", "Stock"]
            ].set_index("Product_Name")

            st.bar_chart(stock_data)

        st.divider()

        st.subheader("⚠️ Low Stock Products")

        low_stock = df[df["Stock"] <= 5]

        if low_stock.empty:
            st.success("All products have sufficient stock.")
        else:
            st.dataframe(
                low_stock[
                    ["Product_ID", "Product_Name", "Stock"]
                ],
                use_container_width=True,
                hide_index=True
            )


# =========================================================
# PRODUCTS PAGE
# =========================================================

elif page == "Products":
    store_name = (
        ACTIVE_STORE["supermarket_name"]
        if ACTIVE_STORE else "REPLYZO Demo Supermarket"
    )

    st.title(f"🛍️ Products - {store_name}")

    if df.empty:
        st.info(
            "இந்த supermarket-ல் இன்னும் products சேர்க்கப்படவில்லை. "
            "Owner-ஐ தொடர்பு கொள்ளவும்."
        )
    else:
        search = st.text_input(
            "Search Products",
            placeholder="Enter product name..."
        )

        categories = ["All Categories"] + sorted(
            df["Category"].dropna().unique().tolist()
        )

        selected_category = st.selectbox(
            "Select Category",
            categories
        )

        filtered = df.copy()

        if search:
            filtered = filtered[
                filtered["Product_Name"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        if selected_category != "All Categories":
            filtered = filtered[
                filtered["Category"] == selected_category
            ]

        st.write(f"Found {len(filtered)} products.")

        display_product_grid(
            filtered,
            key_prefix="products_page",
            columns=3
        )


# =========================================================
# OFFERS PAGE
# =========================================================

elif page == "Offers":
    st.title("🎉 Special Offers")

    offers = df[
        df["Offer"].apply(
            lambda value: get_offer_percentage(value) > 0
        )
    ]

    if offers.empty:
        st.info("No active offers available.")
    else:
        display_product_grid(
            offers,
            key_prefix="offers_page",
            columns=3
        )


# =========================================================
# AI CHATBOT PAGE
# =========================================================

elif page == "AI Chatbot":
    st.title("🤖 REPLYZO AI Assistant")

    st.caption(
        "Ask about products, price, stock, offers and shopping."
    )

    st.info(
        "Example: Rice details | Sugar price | Oil stock | "
        "Add 2 Rice to cart | Show my cart"
    )

    if df.empty:
        st.warning(
            "இந்த supermarket-ல் products சேர்க்கப்பட்ட பிறகு "
            "chatbot product details வழங்கும்."
        )

    if st.button("Clear Chat", key="clear_chat"):
        st.session_state.messages = []
        st.session_state.pending_chat_order = {}
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if (
                message["role"] == "assistant"
                and message.get("product_id")
            ):
                previous_product = get_product_by_id(
                    message["product_id"]
                )

                if previous_product is not None:
                    display_chat_product_details(previous_product)

    prompt = st.chat_input("Ask REPLYZO anything...")

    if prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("REPLYZO is thinking..."):
                response = chatbot_response(prompt)

            st.markdown(response)

            matched_product = find_product(prompt)

            show_product = (
                matched_product is not None
                and not is_add_to_cart_intent(prompt)
                and not st.session_state.pending_chat_order
            )

            if show_product:
                display_chat_product_details(matched_product)

        assistant_message = {
            "role": "assistant",
            "content": response
        }

        if show_product:
            assistant_message["product_id"] = str(
                matched_product["Product_ID"]
            )

        st.session_state.messages.append(assistant_message)


# =========================================================
# SHOPPING CART PAGE
# =========================================================

elif page == "Shopping Cart":
    st.title("🛒 Shopping Cart")

    items = get_cart_items()

    if not items:
        st.info("Your shopping cart is empty.")
        st.write("Go to Products and add items to your cart.")

    else:
        for item in items:
            product_id = item["Product_ID"]

            col1, col2, col3, col4 = st.columns([3, 1, 2, 1])

            with col1:
                st.write(f"**{item['Product_Name']}**")

            with col2:
                st.write(f"Qty: {item['Quantity']}")

            with col3:
                st.write(money(item["Total"]))

            with col4:
                if st.button(
                    "Remove",
                    key=f"remove_{product_id}"
                ):
                    remove_from_cart(product_id)
                    st.rerun()

        st.divider()

        st.subheader(f"Total: {money(get_cart_total())}")

        if st.button("Clear Cart", key="clear_cart_page"):
            st.session_state.cart = {}
            st.rerun()

        st.divider()

        st.subheader("📦 Checkout")

        with st.form("checkout_form"):
            customer_name = st.text_input("Customer Name")
            mobile = st.text_input("Mobile Number")
            address = st.text_area("Delivery Address")

            payment_method = st.selectbox(
                "Payment Method",
                ["Cash on Delivery", "UPI - Demo"]
            )

            submitted = st.form_submit_button(
                "Confirm Order",
                use_container_width=True
            )

            if submitted:
                mobile_digits = re.sub(r"\D", "", mobile)

                if len(customer_name.strip()) < 2:
                    st.error("Please enter a valid customer name.")

                elif len(mobile_digits) != 10:
                    st.error(
                        "Please enter a valid 10-digit mobile number."
                    )

                elif len(address.strip()) < 5:
                    st.error("Please enter a valid delivery address.")

                else:
                    order = create_order(
                        customer_name.strip(),
                        mobile_digits,
                        address.strip(),
                        payment_method
                    )

                    if order:
                        st.success("Order placed successfully!")

                        st.write(
                            f"Order ID: **{order['Order_ID']}**"
                        )

                        st.write(
                            f"Total Amount: "
                            f"**{money(order['Total_Amount'])}**"
                        )

                        st.info(
                            "Demo only: no real payment has been collected."
                        )

                        st.write("Updated product stock:")

                        st.dataframe(
                            df[
                                ["Product_ID", "Product_Name", "Stock"]
                            ],
                            use_container_width=True,
                            hide_index=True
                        )

                    else:
                        st.error(
                            "Unable to place order. Please check product stock."
                        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <strong>REPLYZO AI ASSISTANT</strong><br>
        Smart Technology. Smarter Decisions.<br>
        Multi-Supermarket AI Platform
    </div>
    """,
    unsafe_allow_html=True
)
