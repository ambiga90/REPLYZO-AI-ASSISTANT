
import pandas as pd
import os

DATA_FILE = os.path.join("data", "supermarket.csv")


def load_products():
    if not os.path.exists(DATA_FILE):
        return pd.DataFrame()

    try:
        df = pd.read_csv(DATA_FILE)

        df["Product_Name"] = df["Product_Name"].astype(str)
        df["Price"] = pd.to_numeric(
            df["Price"], errors="coerce"
        ).fillna(0)

        df["Stock"] = pd.to_numeric(
            df["Stock"], errors="coerce"
        ).fillna(0)

        return df

    except Exception as e:
        print("Database Error:", e)
        return pd.DataFrame()


def save_products(df):
    try:
        os.makedirs(
            os.path.dirname(DATA_FILE),
            exist_ok=True
        )

        temp_file = DATA_FILE + ".tmp"

        df.to_csv(temp_file, index=False)
        os.replace(temp_file, DATA_FILE)

        return True

    except Exception as e:
        print("Save Products Error:", e)
        return False


def search_product(keyword):
    df = load_products()

    if df.empty:
        return df

    keyword = str(keyword).strip().lower()

    return df[
        df["Product_Name"].str.lower().str.contains(
            keyword,
            na=False
        )
    ]


def get_all_products():
    return load_products()


def get_total_products():
    return len(load_products())


def get_total_stock():
    df = load_products()

    return int(df["Stock"].sum()) if not df.empty else 0


def get_stock_status(product_name):
    result = search_product(product_name)

    if result.empty:
        return "Product not found"

    stock = int(result.iloc[0]["Stock"])

    if stock == 0:
        return "Out of Stock"

    elif stock <= 10:
        return "Low Stock"

    return "Available"


def get_product_price(product_name):
    result = search_product(product_name)

    if result.empty:
        return None

    return float(result.iloc[0]["Price"])


def get_offers():
    df = load_products()

    if df.empty:
        return df

    return df[
        (df["Offer"].astype(str) != "0%") &
        (df["Offer"].notna())
    ]
