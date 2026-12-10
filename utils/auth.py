import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from pathlib import Path
import streamlit as st


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "users.db"


def get_db_connection() -> sqlite3.Connection:
    """Returns a connection to the local SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str) -> str:
    """Securely hashes a password using PBKDF2-HMAC-SHA256 with a unique salt."""
    salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return f"{salt}${key.hex()}"


def verify_password(password: str, hashed: str) -> bool:
    """Verifies a password against a PBKDF2-HMAC-SHA256 hash using constant-time comparison."""
    try:
        if not hashed or "$" not in hashed:
            return False
        salt, key_hex = hashed.split("$", 1)
        key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
        return hmac.compare_digest(key.hex(), key_hex)
    except Exception:
        return False


def init_db() -> None:
    """Initializes the local user database without creating a default account."""
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
    finally:
        conn.close()


def create_user(username: str, email: str, password: str) -> tuple[bool, str | None]:
    """
    Registers a new user in the local SQLite database.
    Returns: (success, error_message)
    """
    username = username.strip()
    email = email.strip()

    if not username:
        return False, "Username is required."
    if len(username) < 3:
        return False, "Username must be at least 3 characters long."
    if not email or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Please enter a valid email address."
    if not password or not password.strip():
        return False, "Password is required."
    if len(password) < 4:
        return False, "Password must be at least 4 characters long."

    init_db()

    conn = get_db_connection()
    try:
        with conn:
            cur = conn.execute("SELECT id FROM users WHERE username = ?", (username,))
            if cur.fetchone():
                return False, "Username is already registered. Please choose another or Sign In."

            cur = conn.execute("SELECT id FROM users WHERE email = ?", (email,))
            if cur.fetchone():
                return False, "Email is already registered. Please Sign In."

            pwd_hash = hash_password(password)
            conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                (username, email, pwd_hash)
            )
        return True, None
    except sqlite3.IntegrityError:
        return False, "A user with this username or email already exists."
    except Exception as e:
        return False, f"Registration failed: {str(e)}"
    finally:
        conn.close()


def get_configured_credentials() -> tuple[str, str] | None:
    """
    Safely retrieves optional credentials from st.secrets.
    Supports [auth] table or top-level AUTH_USERNAME / AUTH_PASSWORD.
    """
    try:
        if "auth" in st.secrets:
            auth_conf = st.secrets["auth"]
            user = auth_conf.get("username") or auth_conf.get("user")
            pwd = auth_conf.get("password") or auth_conf.get("pass")
            if user and pwd:
                return str(user).strip(), str(pwd)

        user = st.secrets.get("AUTH_USERNAME") or st.secrets.get("auth_username")
        pwd = st.secrets.get("AUTH_PASSWORD") or st.secrets.get("auth_password")
        if user and pwd:
            return str(user).strip(), str(pwd)
    except Exception:
        pass

    return None


def authenticate_user(username_or_email: str, password: str) -> tuple[bool, str | None, str | None]:
    """
    Validates user credentials against SQLite database or st.secrets.
    Returns: (success, username, error_message)
    """
    user_input = username_or_email.strip()
    if not user_input or not password:
        return False, None, "Please enter both username and password."

    init_db()

    # 1. Check local SQLite database (matches either username or email)
    conn = get_db_connection()
    try:
        cur = conn.execute(
            "SELECT username, password_hash FROM users WHERE username = ? OR email = ?",
            (user_input, user_input)
        )
        row = cur.fetchone()
        if row and verify_password(password, row["password_hash"]):
            return True, row["username"], None
    except Exception:
        pass
    finally:
        conn.close()

    # Check optional credentials configured in Streamlit secrets.
    configured = get_configured_credentials()
    if configured:
        exp_user, exp_pass = configured
        if hmac.compare_digest(user_input, exp_user) and hmac.compare_digest(password, exp_pass):
            return True, exp_user, None

    return False, None, "Invalid username or password. Please try again."


def init_auth_state() -> None:
    """Initializes session state keys for user authentication."""
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = None
    if "login_error" not in st.session_state:
        st.session_state["login_error"] = None
    if "signup_error" not in st.session_state:
        st.session_state["signup_error"] = None
    if "signup_success" not in st.session_state:
        st.session_state["signup_success"] = None
    if "signin_username" not in st.session_state:
        st.session_state["signin_username"] = ""
    if "signin_password" not in st.session_state:
        st.session_state["signin_password"] = ""


def is_authenticated() -> bool:
    """Returns True if the current session is authenticated."""
    return bool(st.session_state.get("authenticated", False))


def login_user(username: str) -> None:
    """Sets session state to authenticated and clears any errors."""
    st.session_state["authenticated"] = True
    st.session_state["auth_user"] = username
    st.session_state["login_error"] = None
    st.session_state["signup_error"] = None
    st.session_state["signup_success"] = None


def logout() -> None:
    """Clears authentication and all user screening session state, resets navigation, and reruns."""
    recorded_path = st.session_state.get("recorded_video_path")
    if recorded_path and os.path.exists(recorded_path):
        try:
            os.remove(recorded_path)
        except OSError:
            pass

    session_keys_to_clear = [
        "agent_inputs",
        "demo_inputs",
        "agent_result",
        "user_prompt",
        "evaluation_mode",
        "latest_voc_result",
        "last_voc_prediction",
        "_last_voc_csv_name",
        "cardio_audio_findings",
        "cardio_audio_samples",
        "cardio_audio_sr",
        "xray_analysis_findings",
        "xray_pil_image",
        "vital_signs_findings",
        "pdf_voc_bytes",
        "pdf_audio_bytes",
        "pdf_xray_bytes",
        "pdf_vital_signs_bytes",
        "jiva_chat_messages",
        "last_processed_audio_hash",
        "recorded_video_path",
        "camera_recording_active",
        "auto_analyze_triggered",
        "scroll_to_ask_jiva",
    ]
    for key in session_keys_to_clear:
        st.session_state.pop(key, None)

    st.session_state["authenticated"] = False
    st.session_state["auth_user"] = None
    st.session_state["login_error"] = None
    st.session_state["signup_error"] = None
    st.session_state["signup_success"] = None
    st.session_state["signin_username"] = ""
    st.session_state["signin_password"] = ""
    st.session_state["current_page"] = "Home"
    st.query_params.clear()
    st.rerun()


def handle_logout_query() -> bool:
    """Checks for ?logout=1 query parameter and triggers logout if present."""
    if st.query_params.get("logout") == "1":
        logout()
        return True
    return False


def render_login_page() -> None:
    """
    Renders JIVA's modern glassmorphic authentication portal.
    """
    init_db()

    st.html(
        """
        <style>
        .stApp {
            background:
                radial-gradient(
                    circle at 50% 8%,
                    rgba(52, 170, 210, 0.38) 0%,
                    rgba(95, 198, 226, 0.30) 35%,
                    transparent 68%
                ),
                linear-gradient(
                    180deg,
                    #BFE5F3 0%,
                    #CFEAF6 38%,
                    #DDF2F9 68%,
                    #F4FBFD 100%
                ) !important;
            min-height: 100vh;
        }

        .jiva-auth-wrapper {
            display: flex;
            justify-content: center;
            align-items: center;
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }

        .jiva-auth-card {
            background:
                radial-gradient(
                    circle at 90% 10%,
                    rgba(15, 166, 207, 0.22),
                    transparent 45%
                ),
                linear-gradient(
                    145deg,
                    rgba(255, 255, 255, 0.98) 0%,
                    rgba(240, 249, 253, 0.94) 55%,
                    rgba(215, 241, 250, 0.90) 100%
                );
            border: 1px solid rgba(255, 255, 255, 0.85);
            border-radius: 28px;
            box-shadow:
                0 18px 42px rgba(28, 110, 145, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.95);
            padding: 2.4rem 2.3rem 2.1rem 2.3rem;
            position: relative;
            overflow: hidden;
            backdrop-filter: blur(14px);
            margin-bottom: 1.25rem;
        }

        .jiva-auth-corner {
            position: absolute;
            top: 0;
            right: 0;
            width: 85px;
            height: 85px;
            border-radius: 0 28px 0 85px;
            background: linear-gradient(135deg, rgba(0, 112, 160, 0.28), rgba(56, 190, 220, 0.08));
            pointer-events: none;
        }

        .jiva-auth-brand {
            font-size: 2.7rem !important;
            font-weight: 900 !important;
            color: #0477A8 !important;
            letter-spacing: 0.045em !important;
            line-height: 1 !important;
            margin-bottom: 0.35rem !important;
            display: block;
            text-align: center;
        }

        .jiva-auth-title {
            font-size: 1.22rem;
            font-weight: 800;
            color: #17384A;
            letter-spacing: -0.025em;
            text-align: center;
            margin-bottom: 0.3rem;
        }

        .jiva-auth-subtitle {
            font-size: 0.88rem;
            color: #3A5968;
            line-height: 1.45;
            text-align: center;
            margin-bottom: 1.4rem;
        }

        /* =========================================================
           1. FULLY ROUNDED OVAL / PILL TABS
           ========================================================= */
        div[data-testid="stTabs"] [role="tablist"],
        div[data-testid="stTabs"] [data-baseweb="tab-list"],
        div[data-testid="stTabs"] > div:first-child {
            gap: 0.35rem !important;
            background: rgba(225, 241, 249, 0.75) !important;
            padding: 0.3rem !important;
            border-radius: 9999px !important;
            border: 1.5px solid rgba(4, 119, 168, 0.22) !important;
            margin-bottom: 1.5rem !important;
            display: flex !important;
            justify-content: center !important;
            align-items: center !important;
            box-shadow: inset 0 1px 3px rgba(4, 119, 168, 0.08) !important;
            overflow: hidden !important;
        }

        div[data-testid="stTabs"] [role="tab"],
        div[data-testid="stTabs"] [data-baseweb="tab"],
        div[data-testid="stTabs"] button[role="tab"],
        div[data-testid="stTabs"] button {
            height: 40px !important;
            border-radius: 9999px !important;
            border: none !important;
            background-color: transparent !important;
            color: #3A5968 !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            padding: 0 1.8rem !important;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            outline: none !important;
            box-shadow: none !important;
        }

        div[data-testid="stTabs"] [role="tab"]:hover,
        div[data-testid="stTabs"] [data-baseweb="tab"]:hover,
        div[data-testid="stTabs"] button:hover {
            color: #0477A8 !important;
            background-color: rgba(255, 255, 255, 0.5) !important;
            border-radius: 9999px !important;
        }

        div[data-testid="stTabs"] [aria-selected="true"],
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
        div[data-testid="stTabs"] button[aria-selected="true"] {
            background: linear-gradient(135deg, #0477A8 0%, #03638c 100%) !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            border-radius: 9999px !important;
            box-shadow: 0 3px 12px rgba(4, 119, 168, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
        }

        div[data-testid="stTabs"] [aria-selected="true"] * {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"],
        div[data-testid="stTabs"] hr,
        div[data-testid="stTabsBorder"] {
            display: none !important;
            height: 0 !important;
            border: none !important;
        }

        /* =========================================================
           2. MODERN PILL INPUT FIELDS (NO BLACK CORNERS)
           ========================================================= */
        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }

        div[data-testid="stTextInput"] label,
        div[data-testid="stTextInput"] label p {
            color: #17384A !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            margin-bottom: 0.25rem !important;
            letter-spacing: -0.01em !important;
        }

        /* Remove dark/black wrapper backgrounds behind rounded inputs */
        div[data-testid="stTextInput"] > div,
        div[data-testid="stTextInput"] div[data-baseweb="input"],
        div[data-testid="stTextInput"] div[data-baseweb="base-input"],
        div[data-testid="stTextInputRootElement"] {
            background-color: transparent !important;
            background: transparent !important;
            border: none !important;
            border-radius: 9999px !important;
            overflow: hidden !important;
            box-shadow: none !important;
        }

        div[data-testid="stTextInput"] input {
            border-radius: 9999px !important;
            border: 1.5px solid rgba(4, 119, 168, 0.24) !important;
            background-color: rgba(255, 255, 255, 0.95) !important;
            color: #111111 !important;
            font-size: 0.95rem !important;
            padding: 0.65rem 1.25rem !important;
            box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.03), 0 1px 3px rgba(4, 119, 168, 0.05) !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        div[data-testid="stTextInput"] input:focus {
            border-color: #0477A8 !important;
            background-color: #ffffff !important;
            box-shadow: 0 0 0 3.5px rgba(4, 119, 168, 0.20), inset 0 1px 2px rgba(0, 0, 0, 0.02) !important;
            outline: none !important;
        }

        div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
        div[data-testid="stTextInput"] div[data-baseweb="base-input"]:focus-within {
            background-color: transparent !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
        }

        div[data-testid="stTextInput"] input::placeholder {
            color: #8da4b0 !important;
        }

        /* =========================================================
           3. PILL-SHAPED ACTION BUTTONS
           ========================================================= */
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #0477A8 0%, #035a80 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(3, 90, 128, 0.6) !important;
            border-radius: 9999px !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            padding: 0.72rem 1.75rem !important;
            box-shadow: 0 4px 16px rgba(4, 119, 168, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            margin-top: 0.85rem !important;
            width: 100% !important;
            letter-spacing: 0.02em !important;
        }

        div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #03638c 0%, #024866 100%) !important;
            border-color: #024866 !important;
            color: #ffffff !important;
            box-shadow: 0 6px 22px rgba(4, 119, 168, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
            transform: translateY(-1px) !important;
        }

        div[data-testid="stFormSubmitButton"] > button:active {
            transform: translateY(0px) !important;
            box-shadow: 0 2px 8px rgba(4, 119, 168, 0.25) !important;
        }

        /* Autofill Demo Button - Pill Shaped */
        div[data-testid="stButton"] > button {
            background: rgba(255, 255, 255, 0.92) !important;
            color: #0477A8 !important;
            border: 1.5px solid rgba(4, 119, 168, 0.32) !important;
            border-radius: 9999px !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            padding: 0.58rem 1.4rem !important;
            box-shadow: 0 2px 8px rgba(4, 119, 168, 0.08) !important;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
            width: 100% !important;
        }

        div[data-testid="stButton"] > button:hover {
            background: #0477A8 !important;
            color: #ffffff !important;
            border-color: #0477A8 !important;
            box-shadow: 0 4px 16px rgba(4, 119, 168, 0.28) !important;
            transform: translateY(-1px) !important;
        }

        .jiva-auth-error-banner {
            background-color: #fef2f2;
            color: #b91c1c;
            border: 1px solid #fca5a5;
            border-radius: 9999px;
            padding: 0.70rem 1.25rem;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .jiva-auth-success-banner {
            background-color: #f0fdf4;
            color: #15803d;
            border: 1px solid #86efac;
            border-radius: 9999px;
            padding: 0.70rem 1.25rem;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .jiva-auth-footer {
            text-align: center;
            color: #496674;
            font-size: 0.8rem;
            line-height: 1.55;
            margin-top: 0.5rem;
        }
        </style>
        """,
    )

    _, col_form, _ = st.columns([1, 1.35, 1])

    with col_form:
        st.html(
            """
            <div class="jiva-auth-card">
                <div class="jiva-auth-corner"></div>
                <div style="text-align: center; position: relative; z-index: 2;">
                    <span class="jiva-auth-brand">JIVA</span>
                    <div class="jiva-auth-title">Clinical Diagnostic Portal</div>
                    <div class="jiva-auth-subtitle">
                        Multimodal Intelligence for Lung Health Analysis
                    </div>
                </div>
            """
        )

        tab_signin, tab_signup = st.tabs(["Sign In", "Sign Up"])

        # ---------------------------------------------------------
        # SIGN IN TAB
        # ---------------------------------------------------------
        with tab_signin:
            with st.form("jiva_signin_form", clear_on_submit=False):
                login_err = st.session_state.get("login_error")
                if login_err:
                    st.html(
                        f"""
                        <div class="jiva-auth-error-banner">
                            <span>⚠</span>
                            <span>{login_err}</span>
                        </div>
                        """
                    )

                username = st.text_input(
                    "Username or Email",
                    placeholder="Enter username or email",
                    key="signin_username"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter password",
                    key="signin_password"
                )

                submit_signin = st.form_submit_button("Sign In")

                if submit_signin:
                    if not username or not password:
                        st.session_state["login_error"] = "Please enter both username and password."
                        st.rerun()
                    else:
                        success, user, err = authenticate_user(username, password)
                        if success and user:
                            login_user(user)
                            st.rerun()
                        else:
                            st.session_state["login_error"] = err or "Invalid username or password."
                            st.rerun()

        # ---------------------------------------------------------
        # SIGN UP TAB
        # ---------------------------------------------------------
        with tab_signup:
            with st.form("jiva_signup_form", clear_on_submit=False):
                signup_err = st.session_state.get("signup_error")
                signup_ok = st.session_state.get("signup_success")

                if signup_err:
                    st.html(
                        f"""
                        <div class="jiva-auth-error-banner">
                            <span>⚠</span>
                            <span>{signup_err}</span>
                        </div>
                        """
                    )
                elif signup_ok:
                    st.html(
                        f"""
                        <div class="jiva-auth-success-banner">
                            <span>✓</span>
                            <span>{signup_ok}</span>
                        </div>
                        """
                    )

                new_username = st.text_input(
                    "Username",
                    placeholder="Choose a username",
                    key="signup_username"
                )

                new_email = st.text_input(
                    "Email Address",
                    placeholder="name@example.com",
                    key="signup_email"
                )

                new_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Choose a secure password",
                    key="signup_password"
                )

                submit_signup = st.form_submit_button("Sign Up")

                if submit_signup:
                    success, err = create_user(new_username, new_email, new_password)
                    if success:
                        st.session_state["signup_error"] = None
                        login_user(new_username.strip())
                        st.rerun()
                    else:
                        st.session_state["signup_error"] = err
                        st.rerun()

        st.html(
            """
            </div>
            <div class="jiva-auth-footer">
                <strong>JIVA Multimodal Diagnostics</strong><br>
                Secure clinical intelligence portal · Local authentication
            </div>
            """
        )
