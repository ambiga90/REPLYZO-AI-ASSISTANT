import os
import re
import json
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from supermarket_auth import (
    register_supermarket,
    login_supermarket,
    get_supermarket,
    get_all_supermarkets,
)
from platform_database import (
    initialize_supermarket,
    load_supermarket_products,
    save_supermarket_products,
    load_supermarket_orders,
    save_supermarket_orders,
)

try:
    from database import load_products as load_legacy_products
except Exception:
    load_legacy_products = None

try:
    from ai_model import generate_ai_response
    AI_AVAILABLE = True
except Exception:
    generate_ai_response = None
    AI_AVAILABLE = False

try:
    from training_engine import answer_training_question
    TRAINING_AVAILABLE = True
except Exception:
    answer_training_question = None
    TRAINING_AVAILABLE = False


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="REPLYZO AI ASSISTANT",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LEGACY_STORE_ID = "LEGACY_DEMO"
WEBSITE_URL = "https://replyzo-ai-assistant.streamlit.app/"
PRODUCT_COLUMNS = [
    "Product_ID", "Product_Name", "Category",
    "Price", "Stock", "Offer", "Description",
]
ORDER_COLUMNS = [
    "Order_ID", "Customer_Name", "Mobile", "Address",
    "Payment_Method", "Payment_Status", "Items",
    "Total_Amount", "Order_Status", "Order_Date",
]
os.makedirs(DATA_DIR, exist_ok=True)

st.markdown(
    """
    <style>
    .main { background: #f7f8fc; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .rz-title { color: #243b80; font-size: 32px; font-weight: 800; }
    .rz-subtitle { color: #68738b; font-size: 15px; }
    .rz-footer { text-align:center; color:#7b8190; padding:20px; font-size:13px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "owner": None,
    "cart": {},
    "messages": [],
    "pending_chat_order": {},
    "active_store_id": None,
    "last_order": None,
}
for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# GENERAL HELPERS
# ==================================================

def money(value):
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "₹0.00"


def normalize_text(value):
    value = str(value or "").lower().strip()
    value = re.sub(r"[^a-z0-9\u0B80-\u0BFF\s]", " ", value)
    return re.sub(r"\s+", " ", value)


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def get_query_store_id():
    try:
        value = st.query_params.get("supermarket", "")
        if isinstance(value, list):
            value = value[0] if value else ""
        value = str(value).strip()
        return value if value and value.isalnum() else ""
    except Exception:
        return ""


def find_registered_supermarket(store_id):
    if not store_id:
        return None
    try:
        store = get_supermarket(store_id)
        if store and str(store.get("status", "active")).lower() == "active":
            return store
    except Exception:
        pass
    return None


def get_current_store():
    owner = st.session_state.owner
    if owner:
        store_id = str(owner.get("supermarket_id", ""))
        return store_id, get_supermarket(store_id), False

    query_id = get_query_store_id()
    if query_id:
        store = find_registered_supermarket(query_id)
        if store:
            return query_id, store, False
        return None, None, False

    return LEGACY_STORE_ID, {
        "supermarket_id": LEGACY_STORE_ID,
        "supermarket_name": "REPLYZO Demo Supermarket",
        "owner_name": "Demo Owner",
        "status": "active",
    }, True


def load_legacy_data():
    if load_legacy_products is None:
        return pd.DataFrame(columns=PRODUCT_COLUMNS)
    try:
        frame = load_legacy_products()
        if frame is None:
            return pd.DataFrame(columns=PRODUCT_COLUMNS)
        frame = pd.DataFrame(frame).copy()
        for col in PRODUCT_COLUMNS:
            if col not in frame.columns:
                frame[col] = ""
        return clean_products(frame[PRODUCT_COLUMNS])
    except Exception:
        return pd.DataFrame(columns=PRODUCT_COLUMNS)


def clean_products(frame):
    frame = pd.DataFrame(frame).copy()
    for col in PRODUCT_COLUMNS:
        if col not in frame.columns:
            frame[col] = ""
    for col in ["Product_ID", "Product_Name", "Category", "Offer", "Description"]:
        frame[col] = frame[col].fillna("").astype(str).str.strip()
    frame["Price"] = pd.to_numeric(frame["Price"], errors="coerce").fillna(0.0)
    frame["Stock"] = pd.to_numeric(frame["Stock"], errors="coerce").fillna(0).astype(int)
    return frame[PRODUCT_COLUMNS].copy()


def load_store_products(store_id, legacy=False):
    if legacy:
        return load_legacy_data()
    try:
        initialize_supermarket(store_id)
        return clean_products(load_supermarket_products(store_id))
    except Exception as error:
        st.error(f"Unable to load supermarket products: {error}")
        return pd.DataFrame(columns=PRODUCT_COLUMNS)


def save_store_products(store_id, frame, legacy=False):
    frame = clean_products(frame)
    if legacy:
        try:
            from database import save_products
            return bool(save_products(frame))
        except Exception:
            return False
    try:
        return bool(save_supermarket_products(store_id, frame))
    except Exception:
        return False


def load_store_orders(store_id, legacy=False):
    if legacy:
        path = os.path.join(DATA_DIR, "orders.csv")
        if not os.path.exists(path):
            return pd.DataFrame(columns=ORDER_COLUMNS)
        try:
            frame = pd.read_csv(path)
        except Exception:
            return pd.DataFrame(columns=ORDER_COLUMNS)
    else:
        try:
            frame = load_supermarket_orders(store_id)
        except Exception:
            frame = pd.DataFrame(columns=ORDER_COLUMNS)
    frame = pd.DataFrame(frame).copy()
    for col in ORDER_COLUMNS:
        if col not in frame.columns:
            frame[col] = ""
    return frame[ORDER_COLUMNS]


def save_store_orders(store_id, frame, legacy=False):
    frame = pd.DataFrame(frame).copy()
    for col in ORDER_COLUMNS:
        if col not in frame.columns:
            frame[col] = ""
    frame = frame[ORDER_COLUMNS]
    if legacy:
        path = os.path.join(DATA_DIR, "orders.csv")
        temp = path + ".tmp"
        frame.to_csv(temp, index=False)
        os.replace(temp, path)
        return True
    return bool(save_supermarket_orders(store_id, frame))


def get_offer_percentage(value):
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", str(value))
    if not match:
        return 0.0
    percentage = safe_float(match.group(1))
    return percentage if 0 < percentage <= 100 else 0.0


def discounted_price(product):
    price = safe_float(product.get("Price", 0))
    offer = get_offer_percentage(product.get("Offer", ""))
    return price * (1 - offer / 100)


def product_image_path(product, store_id, legacy=False):
    product_id = str(product.get("Product_ID", "")).strip()
    name = str(product.get("Product_Name", "")).strip()
    directories = []
    if not legacy and store_id:
        directories.append(os.path.join(DATA_DIR, "supermarkets", store_id, "images"))
    directories.extend([os.path.join(BASE_DIR, "images"), BASE_DIR])
    stems = [product_id, name, name.replace(" ", "_"), name.replace(" ", ""), name.replace(" ", "-")]
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        try:
            filenames = os.listdir(directory)
        except OSError:
            continue
        for stem in stems:
            for filename in filenames:
                root, ext = os.path.splitext(filename)
                if ext.lower() in [".jpg", ".jpeg", ".png", ".webp"] and root.lower() == stem.lower():
                    path = os.path.join(directory, filename)
                    if os.path.isfile(path):
                        return path
    return None


# Resolve store before loading product data. A QR with an invalid ID must not
# silently display another supermarket's or the legacy demo's products.
QUERY_STORE_ID = get_query_store_id()
ACTIVE_STORE_ID, ACTIVE_STORE, IS_LEGACY = get_current_store()

if QUERY_STORE_ID and ACTIVE_STORE is None and not st.session_state.owner:
    st.title("REPLYZO")
    st.error("This supermarket QR link is invalid or the supermarket is inactive.")
    st.info("Please scan the QR code provided by your supermarket.")
    st.stop()

if ACTIVE_STORE_ID and ACTIVE_STORE_ID != LEGACY_STORE_ID:
    try:
        initialize_supermarket(ACTIVE_STORE_ID)
    except Exception as error:
        st.error(f"Supermarket data initialization failed: {error}")
        st.stop()

# Reset cart and chat when the customer switches to another supermarket.
if st.session_state.active_store_id != ACTIVE_STORE_ID:
    st.session_state.cart = {}
    st.session_state.messages = []
    st.session_state.pending_chat_order = {}
    st.session_state.active_store_id = ACTIVE_STORE_ID

df = load_store_products(ACTIVE_STORE_ID, IS_LEGACY)
if df.empty and IS_LEGACY:
    st.warning("Legacy demo product data is empty. Add products from data/supermarket.csv.")
elif df.empty and not st.session_state.owner:
    st.info("This supermarket has not added products yet.")


# ==================================================
# PRODUCT / CART LOGIC
# ==================================================

def product_by_id(product_id):
    if df.empty:
        return None
    match = df[df["Product_ID"].astype(str) == str(product_id)]
    return None if match.empty else match.iloc[0]


def find_product(question):
    query = normalize_text(question)
    if not query:
        return None
    for _, product in df.iterrows():
        name = normalize_text(product["Product_Name"])
        if name and name in query:
            return product
    aliases = {
        "rice": ["arisi", "அரிசி", "ponni rice", "pacharisi"],
        "sugar": ["sakkarai", "சர்க்கரை"],
        "oil": ["ennai", "எண்ணெய்", "cooking oil"],
        "milk": ["paal", "பால்"],
        "biscuits": ["biscuit", "பிஸ்கட்"],
        "soap": ["சோப்பு"],
        "shampoo": ["ஷாம்பு"],
        "tea": ["தேயிலை", "tea powder"],
        "coffee": ["காபி"],
        "toothpaste": ["பற்பசை"],
        "wheat flour": ["atta", "கோதுமை மாவு"],
        "detergent": ["washing powder", "சலவை தூள்"],
        "eggs": ["egg", "முட்டை"],
        "apple": ["ஆப்பிள்"],
        "banana": ["வாழைப்பழம்"],
    }
    for product_key, words in aliases.items():
        if any(normalize_text(word) in query for word in words + [product_key]):
            for _, product in df.iterrows():
                if product_key in normalize_text(product["Product_Name"]):
                    return product
    for _, product in df.iterrows():
        name = normalize_text(product["Product_Name"])
        if any(len(word) >= 3 and word in name for word in query.split()):
            return product
    return None


def cart_items():
    items = []
    for product_id, quantity in st.session_state.cart.items():
        product = product_by_id(product_id)
        if product is None:
            continue
        price = discounted_price(product)
        items.append({
            "Product_ID": str(product_id),
            "Product_Name": str(product["Product_Name"]),
            "Quantity": safe_int(quantity, 1),
            "Price": price,
            "Total": price * safe_int(quantity, 1),
        })
    return items


def cart_total():
    return sum(item["Total"] for item in cart_items())


def cart_count():
    return sum(safe_int(value) for value in st.session_state.cart.values())


def add_to_cart(product, quantity=1):
    product_id = str(product["Product_ID"])
    quantity = max(1, safe_int(quantity, 1))
    current = safe_int(st.session_state.cart.get(product_id, 0))
    stock = safe_int(product["Stock"])
    if stock <= 0:
        return False, "This product is out of stock."
    if current + quantity > stock:
        return False, f"Only {stock} items are available."
    st.session_state.cart[product_id] = current + quantity
    return True, f"{quantity} x {product['Product_Name']} added to cart."


def create_order(customer_name, mobile, address, payment_method):
    items = cart_items()
    if not items:
        return None
    # Re-check stock immediately before recording the order.
    for item in items:
        product = product_by_id(item["Product_ID"])
        if product is None or safe_int(product["Stock"]) < item["Quantity"]:
            return None

    order_id = "RZ" + uuid.uuid4().hex[:8].upper()
    total = sum(item["Total"] for item in items)
    order = {
        "Order_ID": order_id,
        "Customer_Name": customer_name.strip(),
        "Mobile": mobile.strip(),
        "Address": address.strip(),
        "Payment_Method": payment_method,
        "Payment_Status": "Not Paid - Demo",
        "Items": json.dumps(items, ensure_ascii=False),
        "Total_Amount": total,
        "Order_Status": "Confirmed",
        "Order_Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    orders = load_store_orders(ACTIVE_STORE_ID, IS_LEGACY)
    orders = pd.concat([orders, pd.DataFrame([order])], ignore_index=True)
    if not save_store_orders(ACTIVE_STORE_ID, orders, IS_LEGACY):
        return None

    # Reduce inventory after successful order save.
    updated = df.copy()
    for item in items:
        mask = updated["Product_ID"].astype(str) == item["Product_ID"]
        updated.loc[mask, "Stock"] = (
            pd.to_numeric(updated.loc[mask, "Stock"], errors="coerce").fillna(0)
            - item["Quantity"]
        ).clip(lower=0)
    if not save_store_products(ACTIVE_STORE_ID, updated, IS_LEGACY):
        # Order remains recorded; report clearly rather than duplicate it.
        st.warning("Order saved, but stock could not be updated. Please review inventory.")
    st.session_state.last_order = order
    st.session_state.cart = {}
    return order


# ==================================================
# CHATBOT
# ==================================================

def build_product_context():
    return [
        {
            "Product_ID": str(row["Product_ID"]),
            "Product_Name": str(row["Product_Name"]),
            "Category": str(row["Category"]),
            "Price": safe_float(row["Price"]),
            "Stock": safe_int(row["Stock"]),
            "Offer": str(row["Offer"]),
            "Description": str(row["Description"]),
        }
        for _, row in df.iterrows()
    ]


def ai_answer(question):
    if AI_AVAILABLE:
        try:
            response = generate_ai_response(
                question,
                products_context=build_product_context(),
                conversation_history=st.session_state.messages[-8:],
            )
            if response and str(response).strip():
                return str(response).strip()
        except Exception:
            pass
    if TRAINING_AVAILABLE:
        try:
            response = answer_training_question(question)
            if response:
                return str(response)
        except Exception:
            pass
    return None


def checkout_chat_start():
    if not st.session_state.cart:
        return "Your cart is empty. Add products before checkout."
    st.session_state.pending_chat_order = {"step": "name"}
    return "Let's place your order. Please enter your name."


def replyzo_identity_response(question):
    """Return fixed REPLYZO company identity answers before other chatbot flows."""
    original = str(question or "").strip().lower()
    normalized = normalize_text(original)
    tamil_script = any("\u0B80" <= char <= "\u0BFF" for char in original)

    # Check date questions first so "when was REPLYZO created?" is not
    # mistaken for a general creator question.
    date_terms = [
        "when founded", "when was it founded", "when was replyzo founded",
        "when created", "when was it created", "when was replyzo created",
        "when did replyzo start", "when did you create", "when was replyzo started",
        "what year", "which year", "founded when", "year founded",
        "eppo", "eppothu", "eppodhu", "entha year", "entha varusham",
        "entha aandu", "endha varusham", "endha aandu",
        "எப்போது", "எப்பொழுது", "எப்போ", "எந்த வருடம்", "எந்த வருஷம்",
        "எந்த ஆண்டு", "எந்த ஆண்டில்", "உருவாக்கிய ஆண்டு", "தொடங்கிய ஆண்டு",
    ]
    asks_date = any(term in original or term in normalized for term in date_terms)
    if asks_date:
        if tamil_script:
            return "REPLYZO நிறுவனம் டிசம்பர் 2026-ல் உருவாக்கப்பட்டது."
        if any(term in normalized for term in ["eppo", "eppothu", "eppodhu", "varusham", "aandu"]):
            return "REPLYZO December 2026-la உருவாக்கப்பட்டது."
        return "REPLYZO was founded in December 2026."

    # CEO / leadership identity.
    ceo_terms = [
        "ceo", "chief executive", "chief executive officer", "தலைமை நிர்வாகி",
        "தலைமை செயல் அதிகாரி", "நிறுவனத்தின் தலைவர்", "யார் ceo", "யாரு ceo",
        "thalaimai nirvagi", "thalaimai seyal adhikari",
    ]
    asks_ceo = any(term in original or term in normalized for term in ceo_terms)
    if asks_ceo:
        if tamil_script:
            return "REPLYZO நிறுவனத்தின் CEO அம்பிகா L. (Ambiga L.) ஆவார்."
        if any(term in normalized for term in ["yaaru", "yaru", "yaar", "thalaimai"]):
            return "REPLYZO-வின் CEO Ambiga L. ஆவார்."
        return "The CEO of REPLYZO is Ambiga L."

    # Creator / developer identity. Keep this separate from the CEO answer.
    creator_terms = [
        "who created", "who made", "who built", "who developed",
        "who is the creator", "who is your creator", "who is your developer",
        "created by whom", "made by whom", "creator of", "developer of",
        "யார் உருவாக்கின", "யார் உருவாக்கியது", "யார் உருவாக்கினார்",
        "யார் உருவாக்கினார்கள்", "உன்னை யார்", "உங்களை யார்",
        "யார் செய்த", "யார் தயாரித்த", "உருவாக்கியது யார்",
        "yaaru create", "yaru create", "yaar create", "yaaru made",
        "yaru made", "yaar made", "yaaru uruvakk", "yaru uruvakk",
        "yaar uruvakk", "yaaru senja", "yaru senja", "yaar senja",
        "who created you", "who made you", "who developed you",
    ]
    asks_creator = any(term in original or term in normalized for term in creator_terms)
    if asks_creator:
        if tamil_script:
            return "இந்த AI Chatbot-ஐ உருவாக்கியது REPLYZO நிறுவனம்."
        if any(term in normalized for term in ["yaaru", "yaru", "yaar", "uruvakk", "senja"]):
            return "இந்த AI Chatbot-ஐ உருவாக்கியது REPLYZO நிறுவனம்."
        return "This AI chatbot was created by REPLYZO."

    return None


def chatbot_response(question):
    text = str(question).strip()
    normalized = normalize_text(text)
    if not text:
        return "Please enter your question."

    # Fixed company identity answers must take priority over checkout, product
    # matching, and the external AI fallback so they remain consistent.
    identity_answer = replyzo_identity_response(text)
    if identity_answer:
        return identity_answer

    pending = st.session_state.pending_chat_order
    if pending:
        step = pending.get("step")
        if normalized in ["cancel", "stop", "cancel order"]:
            st.session_state.pending_chat_order = {}
            return "Checkout cancelled."
        if step == "name":
            if len(text) < 2:
                return "Please enter a valid name."
            pending["name"] = text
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
                return "Please enter a valid delivery address."
            pending["address"] = text
            pending["step"] = "payment"
            return "Choose payment: type COD or UPI (Demo)."
        if step == "payment":
            if normalized in ["cod", "cash", "cash on delivery", "1"]:
                pending["payment"] = "Cash on Delivery"
            elif normalized in ["upi", "2"]:
                pending["payment"] = "UPI - Demo"
            else:
                return "Please type COD or UPI."
            pending["step"] = "confirm"
            return (
                f"Please confirm your order:\n\n"
                f"Name: {pending['name']}\n\nMobile: {pending['mobile']}\n\n"
                f"Address: {pending['address']}\n\nPayment: {pending['payment']}\n\n"
                f"Total: {money(cart_total())}\n\nType YES to confirm or CANCEL."
            )
        if step == "confirm":
            if normalized in ["yes", "confirm", "ok", "ஆம்"]:
                order = create_order(
                    pending["name"], pending["mobile"],
                    pending["address"], pending["payment"],
                )
                st.session_state.pending_chat_order = {}
                if order is None:
                    return "Unable to place the order. Please check your cart and stock."
                return (
                    f"🎉 Order confirmed!\n\nOrder ID: {order['Order_ID']}\n\n"
                    f"Total: {money(order['Total_Amount'])}\n\n"
                    "Payment is demo-only; no money was collected."
                )
            return "Type YES to confirm or CANCEL to stop."

    if any(word in normalized for word in ["hello", "hi", "hey", "vanakkam", "வணக்கம்"]):
        return f"Vanakkam! Welcome to {ACTIVE_STORE.get('supermarket_name', 'REPLYZO')}. Ask me about products, prices, stock, offers or checkout."
    if any(word in normalized for word in ["show cart", "view cart", "my cart", "cart details"]):
        items = cart_items()
        if not items:
            return "Your shopping cart is empty."
        lines = ["🛒 Your Shopping Cart"]
        lines.extend([f"- {i['Product_Name']} x {i['Quantity']} = {money(i['Total'])}" for i in items])
        lines.append(f"Total: {money(cart_total())}")
        return "\n".join(lines)
    if any(word in normalized for word in ["clear cart", "empty cart", "remove all"]):
        st.session_state.cart = {}
        return "Your cart has been cleared."
    if any(word in normalized for word in ["checkout", "place order", "buy now", "order products"]):
        return checkout_chat_start()
    if any(word in normalized for word in ["all products", "show products", "list products", "available products", "product list"]):
        if df.empty:
            return "This supermarket has not added products yet."
        return "\n".join(
            ["Available products:"] +
            [f"- {r['Product_Name']}: {money(discounted_price(r))} | Stock: {r['Stock']}" for _, r in df.iterrows()]
        )
    if any(word in normalized for word in ["offers", "discount", "special offer", "sale"]):
        offers = df[df["Offer"].apply(lambda x: get_offer_percentage(x) > 0)]
        if offers.empty:
            return "There are no active offers currently."
        return "\n".join(
            ["Available offers:"] +
            [f"- {r['Product_Name']}: {r['Offer']} | {money(discounted_price(r))}" for _, r in offers.iterrows()]
        )
    product = find_product(text)
    if product is not None:
        add_intent = any(term in normalized for term in ["add to cart", "add cart", "cart la add", "buy", "purchase", "add pannu", "சேர்க்க", "வேண்டும்"])
        if add_intent:
            qty_match = re.search(r"\b(\d+)\b", normalized)
            quantity = safe_int(qty_match.group(1), 1) if qty_match else 1
            success, message = add_to_cart(product, quantity)
            return f"✅ {message}\nCart total: {money(cart_total())}" if success else message
        return (
            f"🛒 {product['Product_Name']}\n\n"
            f"Price: {money(discounted_price(product))}\n\n"
            f"Stock: {product['Stock']}\n\n"
            f"Offer: {product['Offer'] or 'No offer'}\n\n"
            f"{product['Description']}"
        )
    response = ai_answer(text)
    return response or (
        "I can help with product prices, stock, offers, shopping cart and checkout. "
        "Example: 'Rice price' or 'Add 2 Rice to cart'."
    )


# ==================================================
# OWNER FUNCTIONS
# ==================================================

def make_qr_image(store_id):
    import qrcode

    url = f"{WEBSITE_URL}?supermarket={store_id}"

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=4,
    )

    qr.add_data(url)
    qr.make(fit=True)

    qr_image = qr.make_image(
        fill_color="black",
        back_color="white"
    )

    pil_image = qr_image.get_image()

    return pil_image, url

def owner_registration_page():
    st.title("🏪 Register Your Supermarket")
    with st.form("register_supermarket_form", clear_on_submit=False):
        name = st.text_input("Supermarket Name")
        owner_name = st.text_input("Owner Name")
        mobile = st.text_input("Mobile Number", max_chars=10)
        email = st.text_input("Email")
        address = st.text_area("Address")
        password = st.text_input("Password (minimum 8 characters)", type="password")
        confirm = st.text_input("Confirm Password", type="password")
        submitted = st.form_submit_button("Register Supermarket", use_container_width=True)
    if submitted:
        if password != confirm:
            st.error("Passwords do not match.")
        else:
            try:
                result = register_supermarket(name, owner_name, mobile, email, address, password)
                st.success(f"Registration successful! Your Supermarket ID: {result['supermarket_id']}")
                st.info("Please login using your registered email and password.")
            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Registration failed: {error}")

def generate_owner_qr(supermarket_id):
    try:
        import qrcode
        from io import BytesIO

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

        qr_image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        pil_image = qr_image.get_image()

        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")
        qr_bytes = buffer.getvalue()

        qr_path = os.path.join(folder, "qr_code.png")

        with open(qr_path, "wb") as file:
            file.write(qr_bytes)

        return qr_path, qr_url

    except Exception as error:
        st.error(f"QR generation error: {error}")
        return None, None


# OWNER LOGIN / REGISTRATION PAGE
# ==================================================


def owner_login_page():
    st.title("🔐 Owner Login")
    with st.form("owner_login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)
    if submitted:
        owner = login_supermarket(email, password)
        if owner:
            st.session_state.owner = owner
            st.session_state.active_store_id = owner["supermarket_id"]
            st.session_state.cart = {}
            st.session_state.messages = []
            st.success("Login successful.")
            st.rerun()
        else:
            st.error("Invalid email/password or inactive account.")


def owner_dashboard(store_id, store):
    products = load_store_products(store_id, False)
    orders = load_store_orders(store_id, False)
    st.title(f"📊 {store['supermarket_name']} Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Products", len(products))
    c2.metric("Total Stock", int(products["Stock"].sum()) if not products.empty else 0)
    c3.metric("Orders", len(orders))
    c4.metric("Order Value", money(pd.to_numeric(orders["Total_Amount"], errors="coerce").fillna(0).sum()) if not orders.empty else money(0))
    left, right = st.columns(2)
    with left:
        st.subheader("Products by Category")
        if not products.empty:
            st.bar_chart(products.groupby("Category").size())
        else:
            st.info("Add products to see the chart.")
    with right:
        st.subheader("Stock by Product")
        if not products.empty:
            st.bar_chart(products.set_index("Product_Name")["Stock"])
        else:
            st.info("No product stock data yet.")
    st.subheader("Recent Orders")
    if orders.empty:
        st.info("No orders received yet.")
    else:
        st.dataframe(orders.tail(10).iloc[::-1], use_container_width=True, hide_index=True)


def owner_products_page(store_id):
    st.title("📦 Manage Products")
    products = load_store_products(store_id, False)
    with st.expander("➕ Add New Product", expanded=products.empty):
        with st.form("add_product_form", clear_on_submit=True):
            name = st.text_input("Product Name")
            category = st.text_input("Category")
            price = st.number_input("Price (₹)", min_value=0.0, step=1.0)
            stock = st.number_input("Stock", min_value=0, step=1)
            offer = st.text_input("Offer (example: 10%)", value="0%")
            description = st.text_area("Description")
            image = st.file_uploader("Product Image (optional)", type=["jpg", "jpeg", "png", "webp"])
            submitted = st.form_submit_button("Add Product", use_container_width=True)
        if submitted:
            if not name.strip() or not category.strip():
                st.error("Product name and category are required.")
            else:
                product_id = "P" + uuid.uuid4().hex[:7].upper()
                new_row = {
                    "Product_ID": product_id,
                    "Product_Name": name.strip(),
                    "Category": category.strip(),
                    "Price": price,
                    "Stock": stock,
                    "Offer": offer.strip() or "0%",
                    "Description": description.strip(),
                }
                products = pd.concat([products, pd.DataFrame([new_row])], ignore_index=True)
                if save_store_products(store_id, products, False):
                    if image is not None:
                        image_dir = os.path.join(DATA_DIR, "supermarkets", store_id, "images")
                        os.makedirs(image_dir, exist_ok=True)
                        ext = os.path.splitext(image.name)[1].lower() or ".jpg"
                        with open(os.path.join(image_dir, product_id + ext), "wb") as handle:
                            handle.write(image.getbuffer())
                    st.success(f"Product added. Product ID: {product_id}")
                    st.rerun()
                else:
                    st.error("Unable to save product.")

    products = load_store_products(store_id, False)
    st.subheader("Current Products")
    if products.empty:
        st.info("No products added yet.")
        return
    st.dataframe(products, use_container_width=True, hide_index=True)
    ids = products["Product_ID"].astype(str).tolist()
    selected_id = st.selectbox("Select product to edit/delete", ids, key="owner_product_select")
    selected = products[products["Product_ID"].astype(str) == selected_id].iloc[0]
    with st.form("edit_product_form"):
        st.caption(f"Editing {selected_id}")
        edit_name = st.text_input("Product Name", value=str(selected["Product_Name"]))
        edit_category = st.text_input("Category", value=str(selected["Category"]))
        edit_price = st.number_input("Price (₹)", min_value=0.0, value=safe_float(selected["Price"]), step=1.0)
        edit_stock = st.number_input("Stock", min_value=0, value=safe_int(selected["Stock"]), step=1)
        edit_offer = st.text_input("Offer", value=str(selected["Offer"]))
        edit_description = st.text_area("Description", value=str(selected["Description"]))
        save_edit = st.form_submit_button("Save Product Changes")
    if save_edit:
        mask = products["Product_ID"].astype(str) == selected_id
        products.loc[mask, ["Product_Name", "Category", "Price", "Stock", "Offer", "Description"]] = [
            edit_name.strip(), edit_category.strip(), edit_price, edit_stock, edit_offer.strip(), edit_description.strip()
        ]
        if save_store_products(store_id, products, False):
            st.success("Product updated.")
            st.rerun()
        else:
            st.error("Unable to update product.")
    if st.button("🗑️ Delete Selected Product", key="delete_owner_product"):
        products = products[products["Product_ID"].astype(str) != selected_id]
        if save_store_products(store_id, products, False):
            st.success("Product deleted.")
            st.rerun()
        else:
            st.error("Unable to delete product.")


def owner_orders_page(store_id):
    st.title("📋 Manage Orders")
    orders = load_store_orders(store_id, False)
    if orders.empty:
        st.info("No orders received yet.")
        return
    st.metric("Total Orders", len(orders))
    st.dataframe(orders, use_container_width=True, hide_index=True)
    ids = orders["Order_ID"].astype(str).tolist()
    selected_id = st.selectbox("Select Order ID", ids)
    selected = orders[orders["Order_ID"].astype(str) == selected_id].iloc[0]
    st.subheader("Order Details")
    for label, col in [
        ("Customer", "Customer_Name"), ("Mobile", "Mobile"),
        ("Address", "Address"), ("Payment", "Payment_Method"),
        ("Payment Status", "Payment_Status"), ("Total", "Total_Amount"),
    ]:
        value = money(selected[col]) if col == "Total_Amount" else selected[col]
        st.write(f"**{label}:** {value}")
    try:
        st.dataframe(pd.DataFrame(json.loads(selected["Items"])), use_container_width=True, hide_index=True)
    except Exception:
        st.caption("Order item details could not be displayed.")
    statuses = ["Confirmed", "Pending", "Processing", "Shipped", "Delivered", "Cancelled"]
    current = str(selected["Order_Status"])
    default_index = statuses.index(current) if current in statuses else 0
    new_status = st.selectbox("New Order Status", statuses, index=default_index)
    if st.button("Update Order Status", use_container_width=True):
        orders.loc[orders["Order_ID"].astype(str) == selected_id, "Order_Status"] = new_status
        if save_store_orders(store_id, orders, False):
            st.success("Order status updated.")
            st.rerun()
        else:
            st.error("Unable to update order.")


def owner_qr_page(store_id, store):
    st.title("📱 Your Supermarket QR Code")
    try:
        qr_image, url = make_qr_image(store_id)
        st.image(qr_image, width=300)
        st.code(url)
        import io
        buffer = io.BytesIO()
        qr_image.save(buffer, format="PNG")
        st.download_button(
            "Download Supermarket QR",
            data=buffer.getvalue(),
            file_name=f"{store_id}_QR.png",
            mime="image/png",
            use_container_width=True,
        )
        st.success("Scan this QR code to open this supermarket's customer page.")
    except Exception as error:
        st.error(f"QR generation failed: {error}")


# ==================================================
# CUSTOMER UI
# ==================================================

def display_product_card(product, store_id, key_prefix):
    image_path = product_image_path(product, store_id, IS_LEGACY)
    if image_path:
        st.image(image_path, use_container_width=True)
    st.subheader(str(product["Product_Name"]))
    st.caption(str(product["Category"]))
    price = discounted_price(product)
    if get_offer_percentage(product["Offer"]) > 0:
        st.markdown(f"**{money(price)}**  ~~{money(product['Price'])}~~  🔥 {product['Offer']}")
    else:
        st.markdown(f"**{money(price)}**")
    st.caption(f"Stock: {product['Stock']}")
    if str(product["Description"]).strip():
        st.caption(str(product["Description"]))
    stock = safe_int(product["Stock"])
    if stock <= 0:
        st.warning("Out of stock")
        return
    quantity = st.number_input(
        "Quantity", min_value=1, max_value=max(1, stock), value=1,
        key=f"{key_prefix}_qty_{product['Product_ID']}",
    )
    if st.button("🛒 Add to Cart", key=f"{key_prefix}_add_{product['Product_ID']}", use_container_width=True):
        ok, message = add_to_cart(product, quantity)
        if ok:
            st.success(message)
        else:
            st.error(message)
        st.rerun()


def customer_products_page():
    st.title("🛍️ Products")
    if df.empty:
        st.info("This supermarket has not added products yet.")
        return
    search = st.text_input("Search products", placeholder="Enter product name")
    categories = ["All Categories"] + sorted(df["Category"].dropna().astype(str).unique().tolist())
    category = st.selectbox("Category", categories)
    filtered = df.copy()
    if search:
        filtered = filtered[filtered["Product_Name"].str.contains(search, case=False, na=False)]
    if category != "All Categories":
        filtered = filtered[filtered["Category"] == category]
    st.caption(f"{len(filtered)} product(s) found")
    cols = st.columns(3)
    for index, (_, product) in enumerate(filtered.iterrows()):
        with cols[index % 3]:
            display_product_card(product, ACTIVE_STORE_ID, "customer_products")


def customer_offers_page():
    st.title("🎉 Offers")
    offers = df[df["Offer"].apply(lambda value: get_offer_percentage(value) > 0)]
    if offers.empty:
        st.info("No active offers at the moment.")
        return
    cols = st.columns(3)
    for index, (_, product) in enumerate(offers.iterrows()):
        with cols[index % 3]:
            display_product_card(product, ACTIVE_STORE_ID, "customer_offers")


def customer_cart_page():
    st.title("🛒 Shopping Cart")
    items = cart_items()
    if not items:
        st.info("Your shopping cart is empty.")
        return
    for item in items:
        cols = st.columns([3, 1, 2, 1])
        cols[0].write(f"**{item['Product_Name']}**")
        cols[1].write(f"Qty: {item['Quantity']}")
        cols[2].write(money(item["Total"]))
        if cols[3].button("Remove", key=f"remove_{item['Product_ID']}"):
            st.session_state.cart.pop(item["Product_ID"], None)
            st.rerun()
    st.subheader(f"Total: {money(cart_total())}")
    with st.form("customer_checkout_form"):
        st.subheader("📦 Checkout")
        name = st.text_input("Customer Name")
        mobile = st.text_input("Mobile Number", max_chars=10)
        address = st.text_area("Delivery Address")
        payment = st.selectbox("Payment Method", ["Cash on Delivery", "UPI - Demo", "Card - Demo"])
        submitted = st.form_submit_button("Confirm Order", use_container_width=True)
    if submitted:
        digits = re.sub(r"\D", "", mobile)
        if len(name.strip()) < 2:
            st.error("Please enter a valid customer name.")
        elif len(digits) != 10:
            st.error("Please enter a valid 10-digit mobile number.")
        elif len(address.strip()) < 5:
            st.error("Please enter a valid delivery address.")
        else:
            order = create_order(name, digits, address.strip(), payment)
            if order:
                st.success("Order placed successfully!")
                st.write(f"Order ID: **{order['Order_ID']}**")
                st.write(f"Total: **{money(order['Total_Amount'])}**")
                st.info("Demo payment only. No real payment has been collected.")
            else:
                st.error("Unable to place order. Please check product stock and try again.")


def customer_chat_page():
    store_name = ACTIVE_STORE.get("supermarket_name", "REPLYZO Supermarket")
    st.title(f"🤖 {store_name} AI Assistant")
    st.caption("Tamil • English • Tanglish | Products • Prices • Offers • Cart • Checkout")
    st.info("Examples: Rice details | Sugar price | Add 2 Rice to cart | Show cart | Checkout")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.pending_chat_order = {}
        st.rerun()
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            product_id = message.get("product_id")
            if message["role"] == "assistant" and product_id:
                product = product_by_id(product_id)
                if product is not None:
                    image_path = product_image_path(product, ACTIVE_STORE_ID, IS_LEGACY)
                    if image_path:
                        st.image(image_path, width=260)
                    st.write(f"**{product['Product_Name']}** — {money(discounted_price(product))}")
                    st.write(f"Stock: {product['Stock']} | Offer: {product['Offer']}")
    prompt = st.chat_input("Ask REPLYZO anything...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("REPLYZO is thinking..."):
                answer = chatbot_response(prompt)
            st.markdown(answer)
            matched = find_product(prompt)
            show_product = matched is not None and not any(
                term in normalize_text(prompt)
                for term in ["add to cart", "add cart", "buy", "purchase", "சேர்க்க"]
            )
            if show_product:
                image_path = product_image_path(matched, ACTIVE_STORE_ID, IS_LEGACY)
                if image_path:
                    st.image(image_path, width=260)
                st.write(f"**{matched['Product_Name']}** — {money(discounted_price(matched))}")
                st.write(f"Stock: {matched['Stock']} | Offer: {matched['Offer']}")
        assistant_message = {"role": "assistant", "content": answer}
        if show_product:
            assistant_message["product_id"] = str(matched["Product_ID"])
        st.session_state.messages.append(assistant_message)


# ==================================================
# ROUTING
# ==================================================

def show_public_landing():
    st.markdown('<div class="rz-title">REPLYZO AI ASSISTANT</div>', unsafe_allow_html=True)
    st.markdown('<div class="rz-subtitle">Smart Technology. Smarter Decisions.</div>', unsafe_allow_html=True)
    st.divider()
    st.info("Scan your supermarket's QR code to open its customer shopping assistant.")
    left, right = st.columns(2)
    with left:
        owner_login_page()
    with right:
        owner_registration_page()


if st.session_state.owner:
    owner = st.session_state.owner
    ACTIVE_STORE_ID = str(owner["supermarket_id"])
    ACTIVE_STORE = get_supermarket(ACTIVE_STORE_ID) or owner
    IS_LEGACY = False
    # Reload products after resolving authenticated owner store.
    df = load_store_products(ACTIVE_STORE_ID, False)

    st.sidebar.markdown("## REPLYZO")
    st.sidebar.success(ACTIVE_STORE.get("supermarket_name", "Owner"))
    owner_page = st.sidebar.radio(
        "Owner Navigation",
        ["Owner Dashboard", "Manage Products", "Manage Orders", "My QR Code", "Customer Preview", "Logout"],
    )
    st.sidebar.metric("Products", len(df))
    st.sidebar.caption("Smart Technology. Smarter Decisions.")

    if owner_page == "Logout":
        st.session_state.owner = None
        st.session_state.cart = {}
        st.session_state.messages = []
        st.session_state.pending_chat_order = {}
        st.rerun()
    elif owner_page == "Owner Dashboard":
        owner_dashboard(ACTIVE_STORE_ID, ACTIVE_STORE)
    elif owner_page == "Manage Products":
        owner_products_page(ACTIVE_STORE_ID)
    elif owner_page == "Manage Orders":
        owner_orders_page(ACTIVE_STORE_ID)
    elif owner_page == "My QR Code":
        owner_qr_page(ACTIVE_STORE_ID, ACTIVE_STORE)
    elif owner_page == "Customer Preview":
        st.info("This preview uses your supermarket's products. Scan the QR code in a separate browser or private window to test customer access.")
        customer_chat_page()

elif QUERY_STORE_ID:
    # Customer arriving through a registered supermarket QR.
    st.sidebar.markdown("## REPLYZO")
    st.sidebar.success(ACTIVE_STORE.get("supermarket_name", "Supermarket"))
    customer_page = st.sidebar.radio(
        "Customer Navigation",
        ["AI Chatbot", "Products", "Offers", "Shopping Cart"],
    )
    st.sidebar.metric("Cart Items", cart_count())
    st.sidebar.caption("Smart Technology. Smarter Decisions.")
    if customer_page == "AI Chatbot":
        customer_chat_page()
    elif customer_page == "Products":
        customer_products_page()
    elif customer_page == "Offers":
        customer_offers_page()
    elif customer_page == "Shopping Cart":
        customer_cart_page()

else:
    st.sidebar.markdown("## REPLYZO")
    public_choice = st.sidebar.radio(
        "Navigation",
        ["Owner Login", "Register Supermarket", "Legacy Demo"],
    )
    if public_choice == "Owner Login":
        owner_login_page()
    elif public_choice == "Register Supermarket":
        owner_registration_page()
    else:
        if df.empty:
            st.warning("Legacy demo products are not available.")
        else:
            demo_page = st.sidebar.radio(
                "Demo Pages",
                ["Dashboard", "Products", "Offers", "AI Chatbot", "Shopping Cart"],
            )
            st.sidebar.metric("Cart Items", cart_count())
            if demo_page == "Dashboard":
                st.title("🛒 REPLYZO Demo Dashboard")
                c1, c2, c3 = st.columns(3)
                c1.metric("Products", len(df))
                c2.metric("Total Stock", int(df["Stock"].sum()))
                c3.metric("Categories", df["Category"].nunique())
                if not df.empty:
                    st.bar_chart(df.groupby("Category").size())
            elif demo_page == "Products":
                customer_products_page()
            elif demo_page == "Offers":
                customer_offers_page()
            elif demo_page == "AI Chatbot":
                customer_chat_page()
            elif demo_page == "Shopping Cart":
                customer_cart_page()

st.divider()
st.markdown(
    """
    <div class="rz-footer">
        <strong>REPLYZO AI ASSISTANT</strong><br>
        Smart Technology. Smarter Decisions.<br>
        Multi-Supermarket Customer Assistant
    </div>
    """,
    unsafe_allow_html=True,
)
