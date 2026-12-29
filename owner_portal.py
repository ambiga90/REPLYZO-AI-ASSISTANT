
import streamlit as st

from supermarket_auth import (
    register_supermarket,
    login_supermarket
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="REPLYZO Owner Portal",
    page_icon="🏪",
    layout="centered"
)


# =====================================================
# SESSION STATE
# =====================================================

if "owner" not in st.session_state:
    st.session_state.owner = None


# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.main {
    background-color: #f7f8fc;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
}

.main-heading {
    text-align: center;
    color: #243b80;
    font-size: 35px;
    font-weight: 800;
}

.sub-heading {
    text-align: center;
    color: #68738b;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-heading">🏪 REPLYZO</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-heading">'
    'Smart Technology. Smarter Decisions.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# OWNER DASHBOARD
# =====================================================

if st.session_state.owner:

    owner = st.session_state.owner

    st.success("Login successful!")

    st.header("Welcome to REPLYZO")

    st.subheader(owner["supermarket_name"])

    st.write("**Supermarket ID:**")
    st.code(owner["supermarket_id"])

    st.write("**Owner Name:**", owner["owner_name"])

    st.write("**Email:**", owner["email"])

    st.write("**Mobile:**", owner["mobile"])

    st.write("**Address:**", owner["address"])

    st.divider()

    st.info(
        "Your supermarket account is active. "
        "Product management, orders and QR integration "
        "will be connected in the next development phase."
    )

    if st.button("Logout", use_container_width=True):

        st.session_state.owner = None

        st.rerun()


# =====================================================
# REGISTRATION AND LOGIN
# =====================================================

else:

    register_tab, login_tab = st.tabs([
        "📝 Register Supermarket",
        "🔐 Owner Login"
    ])


    # =================================================
    # REGISTRATION
    # =================================================

    with register_tab:

        st.header("Register Your Supermarket")

        st.write(
            "Create your supermarket account on REPLYZO."
        )

        with st.form("registration_form"):

            supermarket_name = st.text_input(
                "Supermarket Name",
                placeholder="Enter supermarket name"
            )

            owner_name = st.text_input(
                "Owner Name",
                placeholder="Enter owner name"
            )

            mobile = st.text_input(
                "Mobile Number",
                placeholder="10-digit mobile number",
                max_chars=10
            )

            email = st.text_input(
                "Email Address",
                placeholder="example@gmail.com"
            )

            address = st.text_area(
                "Supermarket Address",
                placeholder="Enter complete shop address"
            )

            password = st.text_input(
                "Create Password",
                type="password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            register_button = st.form_submit_button(
                "Register Supermarket",
                use_container_width=True
            )


        if register_button:

            if not all([
                supermarket_name.strip(),
                owner_name.strip(),
                mobile.strip(),
                email.strip(),
                address.strip(),
                password,
                confirm_password
            ]):

                st.warning("Please fill in all fields.")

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

                    st.success(
                        "Supermarket registered successfully!"
                    )

                    st.subheader("Your Supermarket Details")

                    st.write(
                        "Supermarket Name:",
                        result["supermarket_name"]
                    )

                    st.write(
                        "Owner Name:",
                        result["owner_name"]
                    )

                    st.write(
                        "Supermarket ID:"
                    )

                    st.code(
                        result["supermarket_id"]
                    )

                    st.info(
                        "Please remember your Supermarket ID."
                    )

                except ValueError as error:

                    st.error(str(error))

                except Exception:

                    st.error(
                        "Registration failed. Please try again."
                    )


    # =================================================
    # LOGIN
    # =================================================

    with login_tab:

        st.header("Owner Login")

        st.write(
            "Login using your registered email and password."
        )

        with st.form("login_form"):

            login_email = st.text_input(
                "Email Address",
                key="owner_login_email"
            )

            login_password = st.text_input(
                "Password",
                type="password",
                key="owner_login_password"
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True
            )


        if login_button:

            if not login_email.strip() or not login_password:

                st.warning(
                    "Please enter email and password."
                )

            else:

                try:

                    owner = login_supermarket(
                        login_email,
                        login_password
                    )

                    if owner:

                        st.session_state.owner = owner

                        st.rerun()

                    else:

                        st.error(
                            "Invalid email or password. "
                            "Please check your details."
                        )

                except Exception:

                    st.error(
                        "Login failed. Please try again."
                    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "© 2026 REPLYZO | Smart Technology. Smarter Decisions."
)
