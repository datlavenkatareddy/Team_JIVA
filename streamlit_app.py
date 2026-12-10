import streamlit as st

from utils.helpers import get_custom_css, check_connectivity

from utils.auth import (
    init_auth_state,
    is_authenticated,
    handle_logout_query,
    render_login_page
)

st.set_page_config(
    page_title="JIVA - Multimodal Intelligence for Lung Health Analysis",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Connectivity status banner (online/offline)
if check_connectivity():
    st.markdown('<div class="jiva-connectivity online">● Online mode</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="jiva-connectivity offline">● Offline mode · Internet-dependent AI features may be unavailable.</div>', unsafe_allow_html=True)

st.markdown(get_custom_css(), unsafe_allow_html=True)


# =========================================================
# FRONTEND AUTHENTICATION GATE
# =========================================================

init_auth_state()

# Handle logout request via ?logout=1 query parameter
if handle_logout_query():
    st.stop()

# Protect application - display login page if unauthenticated
if not is_authenticated():
    render_login_page()
    st.stop()


# =========================================================
# PAGE STATE
# =========================================================

if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Home"


# =========================================================
# QUERY PARAMETER NAVIGATION
# =========================================================

page_param = st.query_params.get("page")
ask_param = st.query_params.get("ask")

page_map = {
    "home": "Home",
    "voc": "VOC Analysis",
    "audio": "Audio Analysis",
    "xray": "X-ray Analysis",
    "video": "Video Analysis",
    "agent": "JIVA Agent",
    "ask": "Ask JIVA"
}

if page_param == "ask" or ask_param == "1":
    st.session_state["current_page"] = "Ask JIVA"
elif page_param in page_map:
    st.session_state["current_page"] = page_map[page_param]

current = st.session_state["current_page"]

# Synchronize query parameters with active page so browser refresh preserves selected page
reverse_page_map = {
    "Home": "home",
    "VOC Analysis": "voc",
    "Audio Analysis": "audio",
    "X-ray Analysis": "xray",
    "Video Analysis": "video",
    "JIVA Agent": "agent",
    "Ask JIVA": "ask"
}

if current in reverse_page_map:
    expected_param = reverse_page_map[current]
    if st.query_params.get("page") != expected_param:
        st.query_params["page"] = expected_param
    if current != "Ask JIVA" and "ask" in st.query_params:
        st.query_params.pop("ask", None)


# Streamlit buttons keep navigation on the active websocket session. Plain
# HTML hrefs reload the document and can create a new session_state namespace.
nav_items = [
    ("VOC Analysis", "voc"), ("Audio Analysis", "audio"),
    ("X-ray Analysis", "xray"), ("Video Analysis", "video"),
    ("JIVA Agent", "agent"), ("Ask JIVA", "ask"),
]
nav_weights = [1.55, 1.25, 1.35, 1.1, 1.25, 1.2, 1.0, 0.85]
with st.container(key="jiva-nav"):
    nav_columns = st.columns(nav_weights, vertical_alignment="center")
    with nav_columns[0]:
        if st.button("JIVA", key="nav_home", use_container_width=True):
            st.session_state["current_page"] = "Home"
            st.query_params["page"] = "home"
            st.query_params.pop("ask", None)
            st.rerun()
    for col, (label, page_key) in zip(nav_columns[1:-1], nav_items):
        with col:
            if st.button(label, key=f"nav_{page_key}", use_container_width=True):
                st.session_state["current_page"] = page_map[page_key]
                st.query_params["page"] = page_key
                st.query_params.pop("ask", None)
                st.rerun()
    with nav_columns[-1]:
        if st.button("Logout", key="nav_logout", use_container_width=True):
            from utils.auth import logout
            logout()
st.markdown('<hr class="jiva-navbar-divider">', unsafe_allow_html=True)


# =========================================================
# PAGE ROUTER
# =========================================================

if current == "Home":
    from pages.home import render_home
    render_home()

elif current == "VOC Analysis":
    from pages.voc_analysis import render_voc_analysis
    render_voc_analysis()

elif current == "Audio Analysis":
    from pages.audio_analysis import render_cardiopulmonary_audio
    render_cardiopulmonary_audio()

elif current == "X-ray Analysis":
    from pages.xray_analysis import render_xray_analysis
    render_xray_analysis()

elif current == "Video Analysis":
    from pages.video_analysis import render_video_analysis
    render_video_analysis()

elif current == "JIVA Agent":
    from pages.agent_page import render_agent_page
    render_agent_page()

elif current == "Ask JIVA":
    from components.chatbot import render_ask_jiva_page
    render_ask_jiva_page()

# elif current == "Performance":
#     from pages.model_performance import render_model_performance
#     render_model_performance()
