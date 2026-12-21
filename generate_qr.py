
import qrcode

# REPLYZO Website URL
website_url = "https://replyzo-ai-assistant.streamlit.app/"

# Generate QR Code
qr = qrcode.QRCode(
    version=1,
    error_correction=qrcode.constants.ERROR_CORRECT_H,
    box_size=10,
    border=4
)

qr.add_data(website_url)
qr.make(fit=True)

# Create QR Image
qr_image = qr.make_image(
    fill_color="black",
    back_color="white"
)

# Save QR Code
qr_image.save("REPLYZO_QR.png")

print("REPLYZO QR Code Generated Successfully!")
