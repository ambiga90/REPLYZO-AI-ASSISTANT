
import os
import re
import json
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from database import load_products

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

# Images may be stored either in the project root or images folder.
IMAGE_DIRS = [
    BASE_DIR,
    os.path.join(BASE_DIR, "images")
]

ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")

os.makedirs(DATA_DIR, exist_ok=True)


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
# LOAD PRODUCT DATA
# =========================================================

@st.cache_data(ttl=30)
def get_product_data():

    products = load_products()

    if products is None:
        return pd.DataFrame()

    if not isinstance(products, pd.DataFrame):
        products = pd.DataFrame(products)

    products.columns = [
        str(column).strip()
        for column in products.columns
    ]

    required_columns = [
        "Product_ID",
        "Product_Name",
        "Category",
        "Price",
        "Stock",
        "Offer",
        "Description"
    ]

    for column in required_columns:
        if column not in products.columns:
            products[column] = ""

    for column in [
        "Product_ID",
        "Product_Name",
        "Category",
        "Description",
        "Offer"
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

    return products


try:
    df = get_product_data()
except Exception as error:
    st.error(f"Product database loading error: {error}")
    st.stop()

if df.empty:
    st.error(
        "Product data not found. Please check data/supermarket.csv."
    )
    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_order" not in st.session_state:
    st.session_state.last_order = None

if "pending_chat_order" not in st.session_state:
    st.session_state.pending_chat_order = {}


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def money(amount):
    return f"₹{float(amount):,.2f}"


def normalize_text(text):

    text = str(text).lower().strip()

    text = re.sub(
        r"[^a-z0-9\u0B80-\u0BFF\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text


def get_product_by_id(product_id):

    result = df[
        df["Product_ID"].astype(str).str.lower()
        == str(product_id).lower()
    ]

    if result.empty:
        return None

    return result.iloc[0]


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

    percentage = get_offer_percentage(
        product["Offer"]
    )

    if percentage > 0:
        return price - (price * percentage / 100)

    return price


# =========================================================
# PRODUCT IMAGE FINDER
# =========================================================

def get_product_image(product):

    product_id = str(
        product["Product_ID"]
    ).strip()

    product_name = str(
        product["Product_Name"]
    ).strip()

    possible_names = [
        product_id,
        product_name,
        product_name.replace(" ", "_"),
        product_name.replace(" ", ""),
        product_name.replace(" ", "-")
    ]

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]

    # Search both project root and images folder.
    for image_directory in IMAGE_DIRS:

        if not os.path.isdir(image_directory):
            continue

        try:
            available_files = os.listdir(image_directory)
        except OSError:
            continue

        # Exact filename matching
        for possible_name in possible_names:

            for extension in extensions:

                expected_filename = (
                    possible_name + extension
                ).lower()

                for available_file in available_files:

                    if available_file.lower() == expected_filename:

                        full_path = os.path.join(
                            image_directory,
                            available_file
                        )

                        if os.path.isfile(full_path):
                            return full_path

        # Case-insensitive matching without extension
        for available_file in available_files:

            filename, extension = os.path.splitext(
                available_file
            )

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


def get_image_debug_info():

    details = []

    for directory in IMAGE_DIRS:

        if os.path.isdir(directory):

            try:
                files = os.listdir(directory)

                image_files = [
                    filename
                    for filename in files
                    if os.path.splitext(filename)[1].lower()
                    in [".jpg", ".jpeg", ".png", ".webp"]
                ]

                details.append(
                    f"{directory}: {image_files}"
                )

            except OSError:
                details.append(
                    f"{directory}: Unable to read folder"
                )

        else:

            details.append(
                f"{directory}: Folder not found"
            )

    return "\n".join(details)


# =========================================================
# PRODUCT ALIASES
# =========================================================

PRODUCT_ALIASES = {

    "rice": [
        "arisi",
        "அரிசி",
        "rice",
        "pacharisi",
        "ponni rice",
        "raw rice"
    ],

    "sugar": [
        "sakkarai",
        "சர்க்கரை",
        "sugar"
    ],

    "oil": [
        "ennai",
        "எண்ணெய்",
        "oil",
        "cooking oil"
    ],

    "milk": [
        "paal",
        "பால்",
        "milk"
    ],

    "biscuits": [
        "biscuit",
        "biscuits",
        "பிஸ்கட்"
    ],

    "soap": [
        "soap",
        "சோப்பு"
    ],

    "shampoo": [
        "shampoo",
        "ஷாம்பு"
    ],

    "tea": [
        "tea",
        "தேயிலை",
        "tea powder"
    ],

    "coffee": [
        "coffee",
        "காபி"
    ],

    "toothpaste": [
        "toothpaste",
        "பற்பசை"
    ],

    "wheat flour": [
        "wheat flour",
        "atta",
        "கோதுமை மாவு"
    ],

    "detergent": [
        "detergent",
        "washing powder",
        "சலவை தூள்"
    ],

    "eggs": [
        "egg",
        "eggs",
        "முட்டை"
    ],

    "apple": [
        "apple",
        "ஆப்பிள்"
    ],

    "banana": [
        "banana",
        "வாழைப்பழம்"
    ]
}


# =========================================================
# FIND PRODUCT
# =========================================================

def find_product(question):

    question = normalize_text(question)

    # Exact product name matching
    for _, product in df.iterrows():

        product_name = normalize_text(
            product["Product_Name"]
        )

        if product_name and product_name in question:
            return product

    # Alias matching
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

    # Partial product matching
    words = question.split()

    for _, product in df.iterrows():

        product_name = normalize_text(
            product["Product_Name"]
        )

        for word in words:

            if len(word) >= 3 and word in product_name:
                return product

    return None


# =========================================================
# PRODUCT DETAILS DISPLAY WITH IMAGE
# =========================================================

def display_chat_product_details(product):

    image_path = get_product_image(product)

    st.markdown("---")

    st.subheader(
        f"🛒 {product['Product_Name']}"
    )

    if image_path:

        st.image(
            image_path,
            caption=str(product["Product_Name"]),
            width=350
        )

    else:

        st.warning(
            f"Product image not found for "
            f"{product['Product_Name']} "
            f"({product['Product_ID']})."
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
            f"<h3 style='color:#16834a;'>{money(get_discounted_price(product))}</h3>",
            unsafe_allow_html=True
        )

        st.markdown("**Available Stock**")
        st.write(product["Stock"])

        st.markdown("**Offer**")
        st.write(
            product["Offer"]
            if str(product["Offer"]).strip()
            else "No current offer"
        )

    st.markdown("**Product Description**")

    st.write(
        product["Description"]
        if str(product["Description"]).strip()
        else "No description available."
    )

    st.markdown("---")


# =========================================================
# CART FUNCTIONS
# =========================================================

def add_to_cart(product, quantity=1):

    product_id = str(product["Product_ID"])

    quantity = max(1, int(quantity))

    current_quantity = st.session_state.cart.get(
        product_id,
        0
    )

    new_quantity = current_quantity + quantity

    available_stock = int(product["Stock"])

    if available_stock <= 0:
        return False, "This product is out of stock."

    if new_quantity > available_stock:

        return (
            False,
            f"Only {available_stock} items are available."
        )

    st.session_state.cart[product_id] = new_quantity

    return (
        True,
        f"{quantity} x {product['Product_Name']} added to cart."
    )


def remove_from_cart(product_id):

    if product_id in st.session_state.cart:
        del st.session_state.cart[product_id]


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

    return sum(
        item["Total"]
        for item in get_cart_items()
    )


def get_cart_count():

    return sum(
        st.session_state.cart.values()
    )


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

    lines.append(
        "\nType **checkout** to place your order."
    )

    return "\n".join(lines)


# =========================================================
# ORDER MANAGEMENT
# =========================================================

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


def load_saved_orders():

    if not os.path.exists(ORDERS_FILE):

        return pd.DataFrame(
            columns=ORDER_COLUMNS
        )

    try:

        orders = pd.read_csv(ORDERS_FILE)

        for column in ORDER_COLUMNS:

            if column not in orders.columns:
                orders[column] = ""

        return orders[ORDER_COLUMNS]

    except Exception:

        return pd.DataFrame(
            columns=ORDER_COLUMNS
        )


def save_order(order):

    orders = load_saved_orders()

    new_order = pd.DataFrame([order])

    orders = pd.concat(
        [orders, new_order],
        ignore_index=True
    )

    temp_file = ORDERS_FILE + ".tmp"

    orders.to_csv(
        temp_file,
        index=False
    )

    os.replace(
        temp_file,
        ORDERS_FILE
    )


def update_order_status(order_id, new_status):

    orders = load_saved_orders()

    if orders.empty:
        return False

    orders.loc[
        orders["Order_ID"].astype(str) == str(order_id),
        "Order_Status"
    ] = new_status

    orders.to_csv(
        ORDERS_FILE,
        index=False
    )

    return True


def create_order(
    customer_name,
    mobile,
    address,
    payment_method
):

    items = get_cart_items()

    if not items:
        return None

    order_id = (
        "RZ" + uuid.uuid4().hex[:8].upper()
    )

    total_amount = sum(
        item["Total"]
        for item in items
    )

    order = {

        "Order_ID": order_id,

        "Customer_Name": customer_name,

        "Mobile": mobile,

        "Address": address,

        "Payment_Method": payment_method,

        "Payment_Status": "Not Paid - Demo",

        "Items": json.dumps(
            items,
            ensure_ascii=False
        ),

        "Total_Amount": total_amount,

        "Order_Status": "Confirmed",

        "Order_Date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }

    save_order(order)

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

        st.image(
            image_path,
            use_container_width=True
        )

    else:

        st.caption(
            f"Image unavailable: {product_id}"
        )

    st.subheader(
        str(product["Product_Name"])
    )

    st.caption(
        f"Category: {product['Category']}"
    )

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

    st.write(
        f"Stock: {product['Stock']}"
    )

    if str(product["Description"]).strip():
        st.caption(str(product["Description"]))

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

        success, message = add_to_cart(
            product,
            quantity
        )

        if success:
            st.success(message)
        else:
            st.error(message)

        st.rerun()

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


def display_product_grid(
    products,
    key_prefix="grid",
    columns=3
):

    if products.empty:

        st.info("No products found.")

        return

    product_columns = st.columns(columns)

    for index, (_, product) in enumerate(
        products.iterrows()
    ):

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

        match = re.search(
            pattern,
            question
        )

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
        print("AI model is not available.")
        return None

    try:

        history = st.session_state.messages[-8:]

        response = generate_ai_response(
            question,
            products_context=build_product_context(),
            conversation_history=history
        )

        # Gemini returned a valid response
        if response and str(response).strip():
            return str(response).strip()

        # Gemini unavailable: allow Training Engine fallback
        print("Gemini did not return a response. Using fallback.")
        return None

    except Exception as error:

        print(
            "AI response failed:",
            type(error).__name__
        )

        return None

    


# =========================================================
# PRODUCT RESPONSE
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

    lines = [
        "🛒 **Available Products**\n"
    ]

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

        percentage = get_offer_percentage(
            product["Offer"]
        )

        if percentage > 0:

            offers.append(
                f"- **{product['Product_Name']}**: "
                f"{product['Offer']} — "
                f"{money(get_discounted_price(product))}"
            )

    if not offers:

        return "Currently there are no active offers."

    return (
        "🎉 **Available Offers**\n\n"
        + "\n".join(offers)
    )


def show_categories_text():

    categories = (
        df["Category"]
        .dropna()
        .unique()
        .tolist()
    )

    if not categories:
        return "No categories available."

    return (
        "📂 **Available Categories**\n\n"
        + "\n".join(
            f"- {category}"
            for category in categories
        )
    )


# =========================================================
# CHAT CHECKOUT
# =========================================================

def start_chat_checkout():

    if not st.session_state.cart:

        return (
            "Your cart is empty. "
            "Add products before checkout."
        )

    st.session_state.pending_chat_order = {

        "step": "name",

        "customer_name": "",

        "mobile": "",

        "address": "",

        "payment_method": ""
    }

    return (
        "Let's place your order!\n\n"
        "Please enter your **name**."
    )


def handle_pending_chat_checkout(question):

    pending = st.session_state.pending_chat_order

    if not pending:
        return None

    text = str(question).strip()

    normalized = normalize_text(text)

    if normalized in [
        "cancel",
        "stop",
        "cancel order"
    ]:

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

        mobile = re.sub(
            r"\D",
            "",
            text
        )

        if len(mobile) != 10:

            return (
                "Please enter a valid 10-digit mobile number."
            )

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

        if normalized in [
            "cod",
            "cash",
            "cash on delivery",
            "1"
        ]:

            pending["payment_method"] = (
                "Cash on Delivery"
            )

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

        if normalized in [
            "yes",
            "confirm",
            "ok",
            "ஆம்"
        ]:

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
                    "Your cart may be empty."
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

    # Continue checkout
    if st.session_state.pending_chat_order:

        return handle_pending_chat_checkout(question)

    # Greetings
    if is_any(
        normalized,
        [
            "hello",
            "hi",
            "hey",
            "vanakkam",
            "வணக்கம்"
        ]
    ):

        return (
            "Hello! 👋 Welcome to REPLYZO Supermarket AI Assistant.\n\n"
            "I can help you with product details, prices, offers, "
            "stock availability and shopping orders.\n\n"
            "What would you like to know?"
        )

    # Help
    if is_any(
        normalized,
        [
            "help",
            "what can you do",
            "features",
            "உதவி"
        ]
    ):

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

    # Clear cart
    if is_any(
        normalized,
        [
            "clear cart",
            "empty cart",
            "remove all"
        ]
    ):

        st.session_state.cart = {}

        return "Your shopping cart has been cleared."

    # View cart
    if is_any(
        normalized,
        [
            "show cart",
            "view cart",
            "my cart",
            "cart details"
        ]
    ):

        return show_cart_text()

    # Checkout
    if is_any(
        normalized,
        [
            "checkout",
            "place order",
            "buy now",
            "order products"
        ]
    ):

        return start_chat_checkout()

    # All products
    if is_any(
        normalized,
        [
            "all products",
            "show products",
            "list products",
            "available products",
            "product list"
        ]
    ):

        return show_all_products_text()

    # Offers
    if is_any(
        normalized,
        [
            "offers",
            "discount",
            "offer products",
            "special offer",
            "sale"
        ]
    ):

        return show_offers_text()

    # Categories
    if is_any(
        normalized,
        [
            "categories",
            "category list",
            "product categories"
        ]
    ):

        return show_categories_text()

    # Find product
    product = find_product(question)

    if product is not None:

        # Add to cart intent
        if is_add_to_cart_intent(normalized):

            quantity = extract_quantity(question)

            success, message = add_to_cart(
                product,
                quantity
            )

            if success:

                return (
                    f"✅ {message}\n\n"
                    f"Current Cart Total: "
                    f"{money(get_cart_total())}"
                )

            return message

        return product_details_response(product)

    # Low stock
    if is_any(
        normalized,
        [
            "low stock",
            "running out",
            "less stock"
        ]
    ):

        low_stock = df[
            df["Stock"] <= 5
        ]

        if low_stock.empty:

            return (
                "There are no low-stock products currently."
            )

        lines = [
            "⚠️ **Low Stock Products**\n"
        ]

        for _, item in low_stock.iterrows():

            lines.append(
                f"- {item['Product_Name']}: "
                f"{item['Stock']} items"
            )

        return "\n".join(lines)

    # Total products
    if is_any(
        normalized,
        [
            "total products",
            "number of products",
            "product count"
        ]
    ):

        return (
            f"Total available products: **{len(df)}**"
        )

    # Total stock
    if is_any(
        normalized,
        [
            "total stock",
            "stock count"
        ]
    ):

        total_stock = int(
            df["Stock"].sum()
        )

        return (
            f"Total available stock quantity: "
            f"**{total_stock}**"
        )

    # Budget recommendation
    budget_match = re.search(
        r"(?:under|below|within|budget|less than)\s*₹?\s*(\d+)",
        normalized
    )

    if budget_match:

        budget = float(
            budget_match.group(1)
        )

        affordable = df[
            df["Price"] <= budget
        ].copy()

        if affordable.empty:

            return (
                f"No products found under {money(budget)}."
            )

        lines = [
            f"🛍️ **Products under {money(budget)}**\n"
        ]

        for _, item in affordable.iterrows():

            lines.append(
                f"- {item['Product_Name']}: "
                f"{money(get_discounted_price(item))}"
            )

        return "\n".join(lines)

    # AI fallback
    ai_response = ask_ai(question)

    if ai_response:
        return ai_response

    # Training engine fallback
    if TRAINING_AVAILABLE:

        try:

            training_response = answer_training_question(
                question
            )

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

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Products",
        "Offers",
        "AI Chatbot",
        "Shopping Cart",
        "Admin Orders"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Cart Items",
    get_cart_count()
)

st.sidebar.caption(
    "Smart Technology. Smarter Decisions."
)


# =========================================================
# DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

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

    total_products = len(df)

    total_stock = int(
        df["Stock"].sum()
    )

    total_categories = df["Category"].nunique()

    total_orders = len(
        load_saved_orders()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Products",
        total_products
    )

    col2.metric(
        "Total Stock",
        total_stock
    )

    col3.metric(
        "Categories",
        total_categories
    )

    col4.metric(
        "Total Orders",
        total_orders
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader(
            "📊 Products by Category"
        )

        category_data = (
            df.groupby("Category")["Product_ID"]
            .count()
            .reset_index()
        )

        category_data.columns = [
            "Category",
            "Products"
        ]

        st.bar_chart(
            category_data.set_index("Category")
        )

    with right:

        st.subheader(
            "📦 Stock by Product"
        )

        stock_data = df[
            ["Product_Name", "Stock"]
        ].set_index("Product_Name")

        st.bar_chart(stock_data)

    st.divider()

    st.subheader(
        "⚠️ Low Stock Products"
    )

    low_stock = df[
        df["Stock"] <= 5
    ]

    if low_stock.empty:

        st.success(
            "All products have sufficient stock."
        )

    else:

        st.dataframe(
            low_stock[
                [
                    "Product_ID",
                    "Product_Name",
                    "Stock"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# PRODUCTS PAGE
# =========================================================

elif page == "Products":

    st.title("🛍️ Products")

    search = st.text_input(
        "Search Products",
        placeholder="Enter product name..."
    )

    categories = [
        "All Categories"
    ] + sorted(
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

    st.write(
        f"Found {len(filtered)} products."
    )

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

        st.info(
            "No active offers available."
        )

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

    st.title(
        "🤖 REPLYZO AI Assistant"
    )

    st.caption(
        "Ask about products, price, stock, offers and shopping."
    )

    st.info(
        "Example: Rice details | Sugar price | Oil stock | "
        "Add 2 Rice to cart | Show my cart"
    )

    if st.button(
        "Clear Chat",
        key="clear_chat"
    ):

        st.session_state.messages = []

        st.session_state.pending_chat_order = {}

        st.rerun()

    # Display previous chat messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(
                message["content"]
            )

            if (
                message["role"] == "assistant"
                and message.get("product_id")
            ):

                previous_product = get_product_by_id(
                    message["product_id"]
                )

                if previous_product is not None:

                    display_chat_product_details(
                        previous_product
                    )

    prompt = st.chat_input(
        "Ask REPLYZO anything..."
    )

    if prompt:

        st.session_state.messages.append({

            "role": "user",

            "content": prompt
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner(
                "REPLYZO is thinking..."
            ):

                response = chatbot_response(prompt)

            st.markdown(response)

            matched_product = find_product(prompt)

            show_product = (
                matched_product is not None
                and not is_add_to_cart_intent(prompt)
                and not st.session_state.pending_chat_order
            )

            if show_product:

                display_chat_product_details(
                    matched_product
                )

        assistant_message = {

            "role": "assistant",

            "content": response
        }

        if show_product:

            assistant_message["product_id"] = str(
                matched_product["Product_ID"]
            )

        st.session_state.messages.append(
            assistant_message
        )


# =========================================================
# SHOPPING CART PAGE
# =========================================================

elif page == "Shopping Cart":

    st.title("🛒 Shopping Cart")

    items = get_cart_items()

    if not items:

        st.info(
            "Your shopping cart is empty."
        )

        st.write(
            "Go to Products and add items to your cart."
        )

    else:

        for item in items:

            product_id = item["Product_ID"]

            col1, col2, col3, col4 = st.columns(
                [3, 1, 2, 1]
            )

            with col1:

                st.write(
                    f"**{item['Product_Name']}**"
                )

            with col2:

                st.write(
                    f"Qty: {item['Quantity']}"
                )

            with col3:

                st.write(
                    money(item["Total"])
                )

            with col4:

                if st.button(
                    "Remove",
                    key=f"remove_{product_id}"
                ):

                    remove_from_cart(product_id)

                    st.rerun()

        st.divider()

        st.subheader(
            f"Total: {money(get_cart_total())}"
        )

        if st.button(
            "Clear Cart",
            key="clear_cart_page"
        ):

            st.session_state.cart = {}

            st.rerun()

        st.divider()

        st.subheader(
            "📦 Checkout"
        )

        with st.form("checkout_form"):

            customer_name = st.text_input(
                "Customer Name"
            )

            mobile = st.text_input(
                "Mobile Number"
            )

            address = st.text_area(
                "Delivery Address"
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Cash on Delivery",
                    "UPI - Demo"
                ]
            )

            submitted = st.form_submit_button(
                "Confirm Order",
                use_container_width=True
            )

            if submitted:

                mobile_digits = re.sub(
                    r"\D",
                    "",
                    mobile
                )

                if len(customer_name.strip()) < 2:

                    st.error(
                        "Please enter a valid customer name."
                    )

                elif len(mobile_digits) != 10:

                    st.error(
                        "Please enter a valid 10-digit mobile number."
                    )

                elif len(address.strip()) < 5:

                    st.error(
                        "Please enter a valid delivery address."
                    )

                else:

                    order = create_order(
                        customer_name.strip(),
                        mobile_digits,
                        address.strip(),
                        payment_method
                    )

                    if order:

                        st.success(
                            "Order placed successfully!"
                        )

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

                    else:

                        st.error(
                            "Unable to place order."
                        )


# =========================================================
# ADMIN ORDERS PAGE
# =========================================================

elif page == "Admin Orders":

    st.title(
        "📋 Admin Order Management"
    )

    orders = load_saved_orders()

    if orders.empty:

        st.info(
            "No orders have been placed yet."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Orders",
                len(orders)
            )

        with col2:

            total_revenue = pd.to_numeric(
                orders["Total_Amount"],
                errors="coerce"
            ).fillna(0).sum()

            st.metric(
                "Order Value",
                money(total_revenue)
            )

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

        filtered_orders = orders.copy()

        if selected_status != "All":

            filtered_orders = filtered_orders[
                filtered_orders["Order_Status"]
                == selected_status
            ]

        st.subheader(
            "Order List"
        )

        display_columns = [
            "Order_ID",
            "Customer_Name",
            "Mobile",
            "Total_Amount",
            "Order_Status",
            "Order_Date"
        ]

        st.dataframe(
            filtered_orders[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader(
            "Update Order Status"
        )

        order_ids = (
            orders["Order_ID"]
            .astype(str)
            .tolist()
        )

        selected_order_id = st.selectbox(
            "Select Order ID",
            order_ids
        )

        new_status = st.selectbox(
            "New Status",
            [
                "Confirmed",
                "Shipped",
                "Delivered",
                "Cancelled"
            ]
        )

        if st.button(
            "Update Status",
            use_container_width=True
        ):

            success = update_order_status(
                selected_order_id,
                new_status
            )

            if success:

                st.success(
                    f"Order {selected_order_id} "
                    f"updated to {new_status}."
                )

                st.rerun()

            else:

                st.error(
                    "Unable to update order."
                )

        st.divider()

        st.subheader(
            "Order Details"
        )

        selected_order = orders[
            orders["Order_ID"].astype(str)
            == str(selected_order_id)
        ]

        if not selected_order.empty:

            order = selected_order.iloc[0]

            st.write(
                f"**Customer:** {order['Customer_Name']}"
            )

            st.write(
                f"**Mobile:** {order['Mobile']}"
            )

            st.write(
                f"**Address:** {order['Address']}"
            )

            st.write(
                f"**Payment:** {order['Payment_Method']}"
            )

            st.write(
                f"**Payment Status:** {order['Payment_Status']}"
            )

            st.write(
                f"**Total:** {money(order['Total_Amount'])}"
            )

            try:

                order_items = json.loads(
                    order["Items"]
                )

                st.write(
                    "**Products:**"
                )

                st.dataframe(
                    pd.DataFrame(order_items),
                    use_container_width=True,
                    hide_index=True
                )

            except Exception:

                st.caption(
                    "Order item details could not be displayed."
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
        Supermarket AI Demo Project
    </div>
    """,
    unsafe_allow_html=True
)
