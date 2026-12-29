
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
