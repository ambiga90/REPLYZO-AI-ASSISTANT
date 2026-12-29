
import os
import pandas as pd

from supermarket_auth import get_all_supermarkets


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SUPERMARKETS_DIR = os.path.join(
    BASE_DIR,
    "data",
    "supermarkets"
)

PRODUCT_COLUMNS = [
    "Product_ID",
    "Product_Name",
    "Category",
    "Price",
    "Stock",
    "Offer",
    "Description"
]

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


# =====================================================
# GET SUPERMARKET FOLDER
# =====================================================

def get_supermarket_folder(supermarket_id):

    if not supermarket_id:
        raise ValueError("Supermarket ID is required.")

    safe_id = str(supermarket_id).strip()

    if not safe_id.isalnum():
        raise ValueError("Invalid Supermarket ID.")

    return os.path.join(
        SUPERMARKETS_DIR,
        safe_id
    )


# =====================================================
# GET FILE PATHS
# =====================================================

def get_product_file(supermarket_id):

    return os.path.join(
        get_supermarket_folder(supermarket_id),
        "products.csv"
    )


def get_order_file(supermarket_id):

    return os.path.join(
        get_supermarket_folder(supermarket_id),
        "orders.csv"
    )


def get_image_folder(supermarket_id):

    return os.path.join(
        get_supermarket_folder(supermarket_id),
        "images"
    )


# =====================================================
# INITIALIZE ONE SUPERMARKET
# =====================================================

def initialize_supermarket(supermarket_id):

    folder = get_supermarket_folder(supermarket_id)

    os.makedirs(folder, exist_ok=True)
    os.makedirs(get_image_folder(supermarket_id), exist_ok=True)

    product_file = get_product_file(supermarket_id)
    order_file = get_order_file(supermarket_id)

    if not os.path.exists(product_file):
        pd.DataFrame(
            columns=PRODUCT_COLUMNS
        ).to_csv(product_file, index=False)

    if not os.path.exists(order_file):
        pd.DataFrame(
            columns=ORDER_COLUMNS
        ).to_csv(order_file, index=False)

    return {
        "supermarket_id": supermarket_id,
        "folder": folder,
        "products": product_file,
        "orders": order_file,
        "images": get_image_folder(supermarket_id)
    }


# =====================================================
# INITIALIZE ALL REGISTERED SUPERMARKETS
# =====================================================

def initialize_all_supermarkets():

    supermarkets = get_all_supermarkets()

    results = []

    for supermarket in supermarkets:

        result = initialize_supermarket(
            supermarket["supermarket_id"]
        )

        results.append(result)

    return results


# =====================================================
# LOAD PRODUCTS
# =====================================================

def load_supermarket_products(supermarket_id):

    initialize_supermarket(supermarket_id)

    file_path = get_product_file(supermarket_id)

    try:
        df = pd.read_csv(file_path)

        for column in PRODUCT_COLUMNS:
            if column not in df.columns:
                df[column] = ""

        df["Price"] = pd.to_numeric(
            df["Price"], errors="coerce"
        ).fillna(0)

        df["Stock"] = pd.to_numeric(
            df["Stock"], errors="coerce"
        ).fillna(0)

        return df[PRODUCT_COLUMNS]

    except Exception as error:
        print("Product loading error:", error)
        return pd.DataFrame(columns=PRODUCT_COLUMNS)


# =====================================================
# SAVE PRODUCTS
# =====================================================

def save_supermarket_products(supermarket_id, products):

    initialize_supermarket(supermarket_id)

    if not isinstance(products, pd.DataFrame):
        raise TypeError("Products must be a pandas DataFrame.")

    for column in PRODUCT_COLUMNS:
        if column not in products.columns:
            products[column] = ""

    products = products[PRODUCT_COLUMNS].copy()

    products.to_csv(
        get_product_file(supermarket_id),
        index=False
    )

    return True


# =====================================================
# LOAD ORDERS
# =====================================================

def load_supermarket_orders(supermarket_id):

    initialize_supermarket(supermarket_id)

    try:
        df = pd.read_csv(
            get_order_file(supermarket_id)
        )

        for column in ORDER_COLUMNS:
            if column not in df.columns:
                df[column] = ""

        return df[ORDER_COLUMNS]

    except Exception as error:
        print("Order loading error:", error)
        return pd.DataFrame(columns=ORDER_COLUMNS)


# =====================================================
# SAVE ORDERS
# =====================================================

def save_supermarket_orders(supermarket_id, orders):

    initialize_supermarket(supermarket_id)

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("Orders must be a pandas DataFrame.")

    for column in ORDER_COLUMNS:
        if column not in orders.columns:
            orders[column] = ""

    orders = orders[ORDER_COLUMNS].copy()

    orders.to_csv(
        get_order_file(supermarket_id),
        index=False
    )

    return True
