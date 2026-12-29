
import os
import re
import uuid
import sqlite3
import hashlib
import hmac

from datetime import datetime


# =====================================================
# DATABASE CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "replyzo_auth.db")


# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# =====================================================
# PASSWORD SECURITY
# =====================================================

def hash_password(password):

    salt = os.urandom(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        600000
    )

    return salt.hex() + ":" + password_hash.hex()


def verify_password(password, stored_hash):

    try:

        salt_hex, original_hash = stored_hash.split(":")

        salt = bytes.fromhex(salt_hex)

        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            600000
        ).hex()

        return hmac.compare_digest(
            new_hash,
            original_hash
        )

    except (ValueError, TypeError):

        return False


# =====================================================
# CREATE SUPERMARKET TABLE
# =====================================================

def initialize_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS supermarkets (

                supermarket_id TEXT PRIMARY KEY,

                supermarket_name TEXT NOT NULL,

                owner_name TEXT NOT NULL,

                mobile TEXT NOT NULL,

                email TEXT NOT NULL UNIQUE,

                address TEXT NOT NULL,

                password_hash TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'active',

                created_at TEXT NOT NULL

            )
        """)

        connection.commit()

    finally:

        connection.close()


# =====================================================
# REGISTER SUPERMARKET
# =====================================================

def register_supermarket(
    supermarket_name,
    owner_name,
    mobile,
    email,
    address,
    password
):

    supermarket_name = str(supermarket_name).strip()
    owner_name = str(owner_name).strip()
    mobile = str(mobile).strip()
    email = str(email).strip().lower()
    address = str(address).strip()

    if not all([
        supermarket_name,
        owner_name,
        mobile,
        email,
        address,
        password
    ]):

        raise ValueError("All fields are required.")

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):

        raise ValueError("Enter a valid email address.")

    if not re.fullmatch(r"[0-9]{10}", mobile):

        raise ValueError("Mobile number must contain 10 digits.")

    if len(password) < 8:

        raise ValueError("Password must contain at least 8 characters.")

    supermarket_id = "RZ" + uuid.uuid4().hex[:10].upper()

    password_hash = hash_password(password)

    created_at = datetime.now().isoformat(timespec="seconds")

    connection = get_connection()

    try:

        connection.execute("""
            INSERT INTO supermarkets (
                supermarket_id,
                supermarket_name,
                owner_name,
                mobile,
                email,
                address,
                password_hash,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            supermarket_id,
            supermarket_name,
            owner_name,
            mobile,
            email,
            address,
            password_hash,
            "active",
            created_at
        ))

        connection.commit()

        return {
            "success": True,
            "supermarket_id": supermarket_id,
            "supermarket_name": supermarket_name,
            "owner_name": owner_name,
            "email": email
        }

    except sqlite3.IntegrityError:

        raise ValueError(
            "This email is already registered."
        )

    finally:

        connection.close()


# =====================================================
# SUPERMARKET LOGIN
# =====================================================

def login_supermarket(email, password):

    email = str(email).strip().lower()

    connection = get_connection()

    try:

        supermarket = connection.execute("""
            SELECT *
            FROM supermarkets
            WHERE email = ?
        """, (email,)).fetchone()

        if supermarket is None:

            return None

        if supermarket["status"] != "active":

            return None

        if not verify_password(
            password,
            supermarket["password_hash"]
        ):

            return None

        return {
            "supermarket_id": supermarket["supermarket_id"],
            "supermarket_name": supermarket["supermarket_name"],
            "owner_name": supermarket["owner_name"],
            "mobile": supermarket["mobile"],
            "email": supermarket["email"],
            "address": supermarket["address"],
            "status": supermarket["status"],
            "created_at": supermarket["created_at"]
        }

    finally:

        connection.close()


# =====================================================
# GET SUPERMARKET DETAILS
# =====================================================

def get_supermarket(supermarket_id):

    connection = get_connection()

    try:

        supermarket = connection.execute("""
            SELECT
                supermarket_id,
                supermarket_name,
                owner_name,
                mobile,
                email,
                address,
                status,
                created_at
            FROM supermarkets
            WHERE supermarket_id = ?
        """, (supermarket_id,)).fetchone()

        return dict(supermarket) if supermarket else None

    finally:

        connection.close()


# =====================================================
# GET ALL SUPERMARKETS
# =====================================================

def get_all_supermarkets():

    connection = get_connection()

    try:

        supermarkets = connection.execute("""
            SELECT
                supermarket_id,
                supermarket_name,
                owner_name,
                mobile,
                email,
                address,
                status,
                created_at
            FROM supermarkets
            ORDER BY created_at DESC
        """).fetchall()

        return [dict(row) for row in supermarkets]

    finally:

        connection.close()


# =====================================================
# INITIALIZE DATABASE AUTOMATICALLY
# =====================================================

initialize_database()
