
import os
import qrcode

from supermarket_auth import get_all_supermarkets


# =====================================================
# REPLYZO WEBSITE
# =====================================================

WEBSITE_URL = "https://replyzo-ai-assistant.streamlit.app/"


# =====================================================
# GENERATE INDIVIDUAL SUPERMARKET QR
# =====================================================

def generate_supermarket_qr(supermarket):

    supermarket_id = supermarket["supermarket_id"]

    # Each QR opens the common website with its own ID
    qr_url = (
        WEBSITE_URL
        + "?supermarket="
        + supermarket_id
    )

    # Individual supermarket folder
    folder = os.path.join(
        "data",
        "supermarkets",
        supermarket_id
    )

    os.makedirs(folder, exist_ok=True)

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

    qr_path = os.path.join(
        folder,
        "qr_code.png"
    )

    qr_image.save(qr_path)

    print("Supermarket:", supermarket["supermarket_name"])
    print("Supermarket ID:", supermarket_id)
    print("QR URL:", qr_url)
    print("QR saved:", qr_path)
    print("----------------------------------")


# =====================================================
# GENERATE ALL REGISTERED SUPERMARKET QR CODES
# =====================================================

def main():

    supermarkets = get_all_supermarkets()

    if not supermarkets:
        print("No registered supermarkets found.")
        return

    for supermarket in supermarkets:
        generate_supermarket_qr(supermarket)

    print("ALL SUPERMARKET QR CODES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
