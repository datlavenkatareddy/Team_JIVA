import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_custom_css():
    """
    Primary Sarvam.ai-inspired light design system for JIVA.
    Exact colors, typography scale, 18-24px rounded cards, thin 1px borders,
    dark charcoal CTAs, soft blue & soft warm highlights, and generous whitespace.
    """
    return """
    <style>
    /* Sarvam.ai Design Tokens & Variables */
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    
    :root {
        --background: #fafafa;
        --surface: #ffffff;
        --text: #252525;
        --muted: #707070;
        --border: #e8e8e8;
        --blue: #4b63e6;
        --soft-blue: #edf1ff;
        --warm: #f3a45b;
        --soft-warm: #fff0e4;
        --dark-button: #2d2e34;
    }
    
    .stApp {
        background:
            radial-gradient(circle at 50% 8%, rgba(52, 170, 210, 0.38) 0%, rgba(95, 198, 226, 0.30) 35%, transparent 68%),
            linear-gradient(180deg, #BFE5F3 0%, #CFEAF6 38%, #DDF2F9 68%, #F4FBFD 100%) !important;
        color: var(--text);
        font-family: 'Manrope', 'Inter', system-ui, -apple-system, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    .jiva-connectivity {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.45rem 0.85rem;
        margin: 0 0 0.75rem 0;
        border: 1px solid;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .jiva-connectivity.online { background: #e8f5ed; color: #14532d; border-color: #86c99c; }
    .jiva-connectivity.offline { background: #fff4e5; color: #7c2d12; border-color: #f0bd75; }
    .jiva-navbar-divider { border: 0; border-top: 1px solid rgba(30,120,160,0.18); margin: 0.3rem 0 1.5rem; }
    
    /* Hide Streamlit Header Chrome & Footer */
    header[data-testid="stHeader"] {
        display: none !important;
    }
    
    footer {
        display: none !important;
    }
    
    section[data-testid="stSidebar"] {
        display: none !important;
    }
    
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 5rem !important;
        max-width: 1180px !important;
    }
    
    /* Top Navigation Header Bar */
    .sarvam-navbar {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.85rem 2rem;
        margin-bottom: 2.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .sarvam-brand {
        font-size: 56px !important;
        font-weight: 800 !important;
        color: var(--blue) !important;
        letter-spacing: -1.5px !important;
        line-height: 1 !important;
        margin: 0 !important;
        text-decoration: none !important;
        white-space: nowrap !important;
        display: inline-block !important;
    }
    
    .sarvam-brand span {
        color: var(--blue);
    }
    
    /* Hero Section - Direct on background */
    .sarvam-hero {
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 1.5rem 0 1rem 0 !important;
        margin-bottom: 1rem !important;
        box-shadow: none !important;
    }
    
    html {
        scroll-behavior: smooth !important;
    }
    
    #ask-jiva {
        scroll-margin-top: 100px !important;
    }
    
    .sarvam-hero-heading {
        font-size: 3.2rem;
        font-weight: 800;
        color: var(--text);
        letter-spacing: -0.04em;
        line-height: 1.12;
        margin-bottom: 1.25rem;
        max-width: 850px;
    }
    
    .sarvam-hero-sub {
        font-size: 1.2rem;
        color: var(--muted);
        font-weight: 400;
        line-height: 1.65;
        margin-bottom: 2.25rem;
        max-width: 800px;
    }
    
    /* Sarvam Primary Large Cards */
    .sarvam-card {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 2.25rem;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        position: relative;
        overflow: hidden;
    }
    
    .sarvam-card:hover {
        border-color: var(--blue);
        transform: translateY(-2px);
    }
    
    .sarvam-card-corner-accent {
        position: absolute;
        top: 0;
        right: 0;
        width: 90px;
        height: 90px;
        background: radial-gradient(circle at top right, var(--soft-blue) 0%, transparent 70%);
        pointer-events: none;
    }
    
    .sarvam-card-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.03em;
        margin-bottom: 0.75rem;
    }
    
    .sarvam-card-desc {
        font-size: 1rem;
        color: var(--muted);
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }
    
    .sarvam-support-line {
        font-size: 0.85rem;
        color: var(--blue);
        font-weight: 600;
        background-color: var(--soft-blue);
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 1.75rem;
        display: inline-block;
    }
    
    /* Compact Secondary Grid Cards */
    .sarvam-grid-card {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.75rem;
        height: 100%;
        transition: border-color 0.2s ease;
    }
    
    .sarvam-grid-card:hover {
        border-color: var(--blue);
    }
    
    .sarvam-grid-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.02em;
        margin-bottom: 0.5rem;
    }
    
    .sarvam-grid-desc {
        font-size: 0.92rem;
        color: var(--muted);
        line-height: 1.55;
        margin: 0;
    }
    
    /* Large Editorial Section */
    .sarvam-editorial-card {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 3rem;
        margin-bottom: 3.5rem;
    }
    
    /* Keep all navbar items on one row; narrow screens can scroll the row. */
    .st-key-jiva-nav { padding: 0.25rem 0 0.55rem; width: 100%; max-width: 100%; overflow-x: auto; overflow-y: hidden; }
    .st-key-jiva-nav div[data-testid="stHorizontalBlock"] {
        display: flex !important; flex-wrap: nowrap !important; align-items: center !important;
        justify-content: space-between !important; column-gap: 0.25rem !important;
        width: 100% !important; min-width: max-content !important;
    }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_home) { flex: 0 0 8.2rem !important; width: 8.2rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_voc) { flex: 0 0 7.5rem !important; width: 7.5rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_audio) { flex: 0 0 9.4rem !important; width: 9.4rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_xray) { flex: 0 0 7.8rem !important; width: 7.8rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_video) { flex: 0 0 7.9rem !important; width: 7.9rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_agent) { flex: 0 0 7.4rem !important; width: 7.4rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_ask) { flex: 0 0 6.8rem !important; width: 6.8rem !important; }
    .st-key-jiva-nav [data-testid="column"]:has(.st-key-nav_logout) { flex: 0 0 6rem !important; width: 6rem !important; }
    
    /* Metric Cards */
    .metric-card {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.35rem;
        text-align: center;
        transition: border-color 0.2s ease;
    }
    
    .metric-card:hover {
        border-color: var(--blue);
    }
    
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--blue);
        letter-spacing: -0.03em;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: var(--muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Result Badges */
    .risk-badge-benign {
        background-color: #ecfdf5;
        color: #047857;
        padding: 0.65rem 1.25rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        border: 1px solid #a7f3d0;
    }
    
    .risk-badge-cancer {
        background-color: #fef2f2;
        color: #b91c1c;
        padding: 0.65rem 1.25rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        border: 1px solid #fca5a5;
    }
    
    .risk-badge-control {
        background-color: var(--soft-blue);
        color: var(--blue);
        padding: 0.65rem 1.25rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        border: 1px solid #c7d2fe;
    }
    
    .disclaimer-box {
        background-color: var(--soft-warm);
        border-left: 4px solid var(--warm);
        padding: 1.1rem 1.35rem;
        border-radius: 8px;
        color: #7c2d12;
        font-size: 0.88rem;
        line-height: 1.6;
        margin-top: 2rem;
    }
    
    /* Ask JIVA Chatbot Permanent Text Visibility & Styling */
    .stChatMessage,
    div[data-testid="stChatMessage"],
    div[data-testid="stChatMessageContent"],
    div[data-testid="stChatMessageContent"] p,
    div[data-testid="stChatMessageContent"] span,
    div[data-testid="stChatMessageContent"] li,
    div[data-testid="stChatMessageContent"] ul,
    div[data-testid="stChatMessageContent"] ol,
    div[data-testid="stChatMessageContent"] strong,
    div[data-testid="stChatMessageContent"] em,
    div[data-testid="stChatMessageContent"] code,
    div[data-testid="stChatMessageContent"] div,
    div[data-testid="stChatMessageContent"] a,
    div[data-testid="stChatMessageContent"] h1,
    div[data-testid="stChatMessageContent"] h2,
    div[data-testid="stChatMessageContent"] h3,
    div[data-testid="stChatMessageContent"] h4,
    div[data-testid="stChatMessageContent"] table,
    div[data-testid="stChatMessageContent"] th,
    div[data-testid="stChatMessageContent"] td {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        opacity: 1 !important;
    }

    div[data-testid="stChatMessageContent"] th {
        background-color: #E0ECFF !important;
        color: #1E3A8A !important;
        -webkit-text-fill-color: #1E3A8A !important;
    }
    
    div[data-testid="stChatMessage"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D1D5DB !important;
        border-radius: 14px !important;
        padding: 1.1rem 1.35rem !important;
        margin-bottom: 0.85rem !important;
    }
    
    /* Assistant Chat Bubble Accent */
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background-color: var(--soft-blue) !important;
        border-color: #C7D2FE !important;
    }

    /* Chat Input Field Styling & Text Visibility */
    div[data-testid="stChatInput"],
    .stChatInputContainer {
        background-color: #FFFFFF !important;
        border: 1.5px solid #94A3B8 !important;
        border-radius: 12px !important;
    }

    div[data-testid="stChatInput"] > div,
    div[data-testid="stChatInput"] [data-baseweb="textarea"] {
        background-color: #FFFFFF !important;
    }

    div[data-testid="stChatInput"] textarea,
    .stChatInputContainer textarea {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        caret-color: #0477A8 !important;
        background-color: #FFFFFF !important;
        font-size: 0.95rem !important;
        opacity: 1 !important;
    }

    div[data-testid="stChatInput"] textarea:disabled,
    .stChatInputContainer textarea:disabled {
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
    }

    div[data-testid="stChatInput"] textarea::placeholder,
    .stChatInputContainer textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }

    div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {
        background-color: #0477A8 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
    }
    div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] svg {
        fill: #FFFFFF !important;
        stroke: #FFFFFF !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:disabled {
        background-color: #CBD5E1 !important;
        color: #475569 !important;
    }

    /* Global High-Contrast Gray Typography for Inputs & Uploaders */
    div[data-testid="stRadio"] > label,
    div[data-testid="stRadio"] > label p,
    div[data-testid="stRadio"] > label div p {
        color: #374151 !important; /* Dark Slate Gray */
        -webkit-text-fill-color: #374151 !important;
        font-weight: 600 !important;
    }

    div[data-testid="stRadio"] div[role="radiogroup"] label,
    div[data-testid="stRadio"] div[role="radiogroup"] label div p,
    div[data-testid="stRadio"] div[role="radiogroup"] label p,
    div[data-testid="stRadio"] div[role="radiogroup"] span {
        color: #4B5563 !important; /* Medium Slate Gray */
        -webkit-text-fill-color: #4B5563 !important;
        font-weight: 500 !important;
    }

    .stApp div[data-testid="stFileUploader"] > label,
    .stApp div[data-testid="stFileUploader"] > label p,
    .stApp div[data-testid="stFileUploader"] > label div p {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        font-weight: 600 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"],
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border: 1.5px dashed #94A3B8 !important;
        border-radius: 12px !important;
        color: #1E293B !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] span,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] div,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] p,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] span,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] div,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] p {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        opacity: 1 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] small,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] small {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        opacity: 1 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] svg,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] svg {
        color: #334155 !important;
        fill: #334155 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button {
        background: #e8f5fb !important;
        color: #075985 !important;
        -webkit-text-fill-color: #075985 !important;
        border: 1px solid #7aaec4 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        opacity: 1 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:hover,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:active,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:hover,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:active {
        background: #d6edf7 !important;
        color: #063f5b !important;
        -webkit-text-fill-color: #063f5b !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:focus-visible,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:focus-visible {
        outline: 3px solid #60a5fa !important;
        outline-offset: 2px !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:disabled,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:disabled {
        background: #e5e7eb !important;
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        border-color: #cbd5e1 !important;
        opacity: 1 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button svg,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button svg {
        color: #075985 !important;
        -webkit-text-fill-color: #075985 !important;
        fill: #075985 !important;
        stroke: #075985 !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:hover *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:active *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:hover *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:active * {
        color: #063f5b !important;
        -webkit-text-fill-color: #063f5b !important;
        fill: #063f5b !important;
        stroke: #063f5b !important;
    }
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button:disabled *,
    .stApp div[data-testid="stFileUploader"] section[data-testid="stFileUploadDropzone"] button:disabled * {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        fill: #475569 !important;
        stroke: #475569 !important;
    }
    .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
    }
    .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span,
    .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small,
    .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] div,
    .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        opacity: 1 !important;
    }

    /* Agent modality alerts use Streamlit's stAlertContainer component. */
    .st-key-agent-intake-status div[data-testid="stHorizontalBlock"],
    .st-key-agent-coverage-status div[data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: stretch !important;
    }
    .st-key-agent-intake-status div[data-testid="column"],
    .st-key-agent-coverage-status div[data-testid="column"] {
        display: flex !important;
        flex: 1 1 10rem !important;
        min-width: 10rem !important;
        align-items: stretch !important;
    }
    .st-key-agent-intake-status div[data-testid="column"] [data-testid="stElementContainer"],
    .st-key-agent-coverage-status div[data-testid="column"] [data-testid="stElementContainer"] {
        display: flex !important;
        flex: 1 !important;
    }
    .st-key-agent-intake-status [data-testid="stAlertContainer"],
    .st-key-agent-coverage-status [data-testid="stAlertContainer"][role="alert"] {
        background: #fff4e5 !important;
        color: #713f12 !important;
        border: 1px solid #edc27f !important;
    }
    .st-key-agent-coverage-status [data-testid="stAlertContainer"][role="status"] {
        background: #e8f5ed !important;
        color: #14532d !important;
        border: 1px solid #9bcfa9 !important;
    }
    .st-key-agent-intake-status [data-testid="stAlertContainer"],
    .st-key-agent-coverage-status [data-testid="stAlertContainer"] {
        display: flex !important;
        align-items: center !important;
        flex: 1 !important;
        width: 100% !important;
        min-height: 4.75rem !important;
        height: 100% !important;
        box-sizing: border-box !important;
    }
    .st-key-agent-intake-status [data-testid="stAlertContainer"] *,
    .st-key-agent-coverage-status [data-testid="stAlertContainer"] * {
        color: inherit !important;
        -webkit-text-fill-color: currentColor !important;
    }
    .st-key-agent-intake-status [data-testid="stAlertContainer"] svg,
    .st-key-agent-coverage-status [data-testid="stAlertContainer"] svg {
        fill: currentColor !important;
        stroke: currentColor !important;
    }

    div[data-testid="stCheckbox"] label,
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stCheckbox"] span {
        color: #4B5563 !important;
        -webkit-text-fill-color: #4B5563 !important;
        font-weight: 500 !important;
    }

    /* Explicit download-widget selectors: Streamlit renders its own button
       wrapper, so download readability must not depend on normal button styles. */
    .stApp div[data-testid="stDownloadButton"] button,
    .stApp button[data-testid="stDownloadButton"] {
        min-height: 2.65rem !important; padding: 0.6rem 1rem !important; border-radius: 10px !important;
        background: #e8f5fb !important; color: #075985 !important; -webkit-text-fill-color: #075985 !important;
        border: 1px solid #7aaec4 !important; font-weight: 700 !important; line-height: 1.25 !important;
        opacity: 1 !important; white-space: normal !important;
    }
    .stApp div[data-testid="stDownloadButton"] button *,
    .stApp button[data-testid="stDownloadButton"] * { color: #075985 !important; -webkit-text-fill-color: #075985 !important; fill: #075985 !important; }
    .stApp div[data-testid="stDownloadButton"] button:hover,
    .stApp button[data-testid="stDownloadButton"]:hover { background: #d6edf7 !important; color: #063f5b !important; border-color: #0477A8 !important; }
    .stApp div[data-testid="stDownloadButton"] button:focus-visible,
    .stApp button[data-testid="stDownloadButton"]:focus-visible { outline: 3px solid #60a5fa !important; outline-offset: 2px !important; }
    .stApp div[data-testid="stDownloadButton"] button:disabled,
    .stApp button[data-testid="stDownloadButton"]:disabled { background: #e5e7eb !important; color: #6b7280 !important; -webkit-text-fill-color: #6b7280 !important; border-color: #cbd5e1 !important; opacity: 1 !important; }

    /* Shared action button states, with primary actions retaining a blue fill. */
    .stApp div.stButton > button {
        min-height: 2.65rem !important; padding: 0.6rem 1rem !important; border-radius: 10px !important;
        background: #fff !important; color: #075985 !important; -webkit-text-fill-color: #075985 !important;
        border: 1px solid #7aaec4 !important; font-weight: 700 !important; white-space: normal !important;
    }
    .stApp div.stButton > button[kind="primary"] { background: #0477A8 !important; color: #fff !important; -webkit-text-fill-color: #fff !important; border-color: #0477A8 !important; }
    .stApp div.stButton > button:hover { background: #e6f3f8 !important; color: #06445f !important; -webkit-text-fill-color: #06445f !important; border-color: #0477A8 !important; }
    .stApp div.stButton > button[kind="primary"]:hover { background: #03658f !important; color: #fff !important; -webkit-text-fill-color: #fff !important; }
    .stApp div.stButton > button:focus-visible { outline: 3px solid #60a5fa !important; outline-offset: 2px !important; }
    .stApp div.stButton > button:disabled { background: #e5e7eb !important; color: #6b7280 !important; -webkit-text-fill-color: #6b7280 !important; border-color: #cbd5e1 !important; opacity: 1 !important; }

    /* Reapply navigation styles after shared action-button rules. */
    .stApp .st-key-jiva-nav div.stButton > button {
        width: 100% !important; min-height: 2.65rem !important; height: auto !important;
        padding: 0.5rem 0.2rem !important; white-space: nowrap !important; overflow: visible !important;
        text-overflow: clip !important; line-height: 1.2 !important; font-size: 1.05rem !important; font-weight: 800 !important;
        background: transparent !important; border: 0 !important; box-shadow: none !important;
        color: #075985 !important; -webkit-text-fill-color: #075985 !important; border-radius: 8px !important;
    }
    .stApp .st-key-jiva-nav div.stButton > button:hover { background: rgba(255,255,255,0.62) !important; color: #063f5b !important; -webkit-text-fill-color: #063f5b !important; }
    .stApp .st-key-jiva-nav div.stButton > button:focus-visible { outline: 3px solid #60a5fa !important; outline-offset: 1px !important; }
    .stApp .st-key-nav_home div.stButton > button { font-size: 2.55rem !important; font-weight: 900 !important; letter-spacing: 0.04em !important; color: #0477A8 !important; -webkit-text-fill-color: #0477A8 !important; margin-right: 0.45rem !important; }
    .stApp .st-key-nav_logout div.stButton > button { border: 1px solid #7aaec4 !important; }

    /* Agent provenance audit: high-contrast dark text on crisp light surface. */
    .st-key-agent-provenance-audit [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
    }
    .st-key-agent-provenance-audit [data-testid="stExpander"] summary,
    .st-key-agent-provenance-audit [data-testid="stExpander"] summary *,
    .st-key-agent-provenance-audit [data-testid="stExpanderDetails"],
    .st-key-agent-provenance-audit [data-testid="stExpanderDetails"] * {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
    }
    .st-key-agent-provenance-audit [data-testid="stExpander"] summary svg,
    .st-key-agent-provenance-audit [data-testid="stExpanderDetails"] svg {
        fill: #1E293B !important;
        stroke: #1E293B !important;
    }

    /* Global Typography, Labels & Captions Contrast */
    .stApp [data-testid="stMarkdownContainer"] h1,
    .stApp [data-testid="stMarkdownContainer"] h2,
    .stApp [data-testid="stMarkdownContainer"] h3,
    .stApp [data-testid="stMarkdownContainer"] h4,
    .stApp [data-testid="stMarkdownContainer"] h5,
    .stApp [data-testid="stMarkdownContainer"] h6 {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
    }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li {
        color: #1F2937 !important;
        -webkit-text-fill-color: #1F2937 !important;
    }
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
    }

    /* Input Fields, Number Inputs, Text Areas & Disabled States */
    div[data-testid="stTextInput"] > label,
    div[data-testid="stTextInput"] > label p,
    div[data-testid="stNumberInput"] > label,
    div[data-testid="stNumberInput"] > label p,
    div[data-testid="stTextArea"] > label,
    div[data-testid="stTextArea"] > label p,
    div[data-testid="stSelectbox"] > label,
    div[data-testid="stSelectbox"] > label p {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        font-weight: 600 !important;
    }

    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stTextArea"] div[data-baseweb="textarea"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 10px !important;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        caret-color: #0477A8 !important;
        opacity: 1 !important;
    }
    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stNumberInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }
    div[data-testid="stTextInput"] input:disabled,
    div[data-testid="stNumberInput"] input:disabled,
    div[data-testid="stTextArea"] textarea:disabled {
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        opacity: 1 !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #F8FAFC !important;
        color: #1E293B !important;
        border-color: #CBD5E1 !important;
    }
    div[data-testid="stNumberInput"] button svg {
        fill: #1E293B !important;
        stroke: #1E293B !important;
    }

    /* Selectbox & Popover Dropdown Menu */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] div {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
        fill: #334155 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul[role="listbox"],
    div[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #111827 !important;
    }
    div[data-baseweb="popover"] li[role="option"],
    div[data-baseweb="menu"] li {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
    }
    div[data-baseweb="popover"] li[role="option"]:hover,
    div[data-baseweb="menu"] li:hover {
        background-color: #E8F5FB !important;
        color: #063F5B !important;
        -webkit-text-fill-color: #063F5B !important;
    }
    div[data-baseweb="popover"] li[role="option"][aria-selected="true"] {
        background-color: #DBEAFE !important;
        color: #1E3A8A !important;
        -webkit-text-fill-color: #1E3A8A !important;
        font-weight: 700 !important;
    }

    /* Tabs (e.g. VOC Biomarker Tabs) */
    .stApp div[data-testid="stTabs"] [role="tablist"] {
        background-color: rgba(255, 255, 255, 0.72) !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        padding: 0.25rem !important;
        gap: 0.35rem !important;
    }
    .stApp div[data-testid="stTabs"] button[role="tab"] {
        color: #334155 !important;
        -webkit-text-fill-color: #334155 !important;
        background-color: transparent !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stApp div[data-testid="stTabs"] button[role="tab"]:hover {
        background-color: #E8F5FB !important;
        color: #0477A8 !important;
        -webkit-text-fill-color: #0477A8 !important;
    }
    .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
        background-color: #0477A8 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Expanders & JSON Viewers Globally */
    .stApp div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
    }
    .stApp div[data-testid="stExpander"] summary {
        background-color: #F8FAFC !important;
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
        font-weight: 600 !important;
    }
    .stApp div[data-testid="stExpander"] summary *,
    .stApp div[data-testid="stExpanderDetails"],
    .stApp div[data-testid="stExpanderDetails"] p,
    .stApp div[data-testid="stExpanderDetails"] span,
    .stApp div[data-testid="stExpanderDetails"] li,
    .stApp div[data-testid="stExpanderDetails"] code {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
    }
    .stApp div[data-testid="stExpander"] summary svg {
        fill: #1E293B !important;
        stroke: #1E293B !important;
    }
    .stApp [data-testid="stJson"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        padding: 0.75rem !important;
    }

    /* Global Alert Containers (st.info, st.warning, st.error, st.success) */
    .stApp [data-testid="stAlertContainer"] {
        color: #1E293B !important;
        border-radius: 10px !important;
    }
    .stApp [data-testid="stAlertContainer"] p,
    .stApp [data-testid="stAlertContainer"] span,
    .stApp [data-testid="stAlertContainer"] div {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
    }
    .stApp [data-testid="stAlertContainer"] svg {
        fill: currentColor !important;
    }

    /* Audio Input Recorder */
    .stApp [data-testid="stAudioInput"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        color: #1E293B !important;
    }
    .stApp [data-testid="stAudioInput"] * {
        color: #1E293B !important;
        -webkit-text-fill-color: #1E293B !important;
    }
    </style>
    """


def get_chatbot_response(query: str) -> str:
    """
    Professional chatbot response engine for JIVA.
    Emoji-free markdown formatting.
    """
    q = query.lower().strip()
    
    if any(k in q for k in ["voc", "breath", "biomarker", "gas", "volatile"]):
        return (
            "VOC Analysis Module\n\n"
            "This module evaluates 27 Volatile Organic Compounds (VOCs) captured in exhaled breath "
            "(such as CH2O, C2H4O, C3H6O, C5H10O). Elevated or altered concentrations of specific VOCs "
            "correlate with metabolic cellular changes associated with pulmonary neoplasms."
        )
    elif any(k in q for k in ["predict", "class", "cancer", "benign", "control", "risk"]):
        return (
            "Multi-Class Prediction Model\n\n"
            "The system classifies subjects into three clinical categories:\n"
            "- Benign: Non-cancerous pulmonary condition\n"
            "- Cancer: Malignant lung carcinoma\n"
            "- Control: Healthy baseline individual\n\n"
            "Predictions are generated using a Bagging Ensemble Classifier trained on clinical VOC profiles."
        )
    elif any(k in q for k in ["metric", "accuracy", "f1", "recall", "performance", "score", "mcc", "roc"]):
        return (
            "Model Performance Summary\n\n"
            "- Best Classification Model: Bagging Ensemble Classifier\n"
            "- Accuracy: Approximately 80.2%\n"
            "- Macro F1: Approximately 0.72\n"
            "- Weighted F1: Approximately 0.79\n"
            "- Cancer Recall: Approximately 90.6%\n"
            "- Best Regressor: MLP Regressor (predicting CH2O concentration levels)."
        )
    elif any(k in q for k in ["shap", "xai", "explain", "importance", "feature"]):
        return (
            "Explainable AI (SHAP / XAI)\n\n"
            "We use SHAP (SHapley Additive exPlanations) KernelExplainer to compute feature contributions. "
            "Model-agnostic SHAP sampling computes local and global feature impact without relying on single-tree assumptions."
        )
    elif any(k in q for k in ["audio", "stetholm", "cough", "breath sound", "auscultation"]):
        return (
            "Cardiopulmonary Audio Analysis\n\n"
            "The Cardiopulmonary Audio Analysis module processes acoustic auscultation recordings (.wav) to detect "
            "adventitious sound anomalies such as wheezes, fine inspiratory crackles, or rhonchi, returning structured clinical observations."
        )
    elif any(k in q for k in ["xray", "x-ray", "image", "ct", "radiology"]):
        return (
            "X-ray Analysis Module\n\n"
            "The X-ray analysis module evaluates chest radiographs (PNG/JPG) for parenchymal abnormalities, "
            "focal opacities, consolidations, or interstitial patterns, returning structured radiological observations."
        )
    elif any(k in q for k in ["workflow", "pipeline", "architecture", "step"]):
        return (
            "System Workflow\n\n"
            "1. Input Data: Submit VOC biomarker concentrations, acoustic audio, or chest radiographs.\n"
            "2. Preprocessing: Missing value imputation, Yeo-Johnson power transform, and Robust Scaling.\n"
            "3. Inference: Single-pass prediction via trained ensemble classifiers.\n"
            "4. Explanation: SHAP feature contribution analysis.\n"
            "5. Multimodal Integration: Connecting biomarker, acoustic, and radiological evidence."
        )
    elif any(k in q for k in ["limit", "disclaimer", "accuracy limit", "caution", "safety"]):
        return (
            "Clinical Limitations & Disclaimers\n\n"
            "- This application is developed strictly for research and diagnostic support purposes.\n"
            "- It should not be used as a standalone diagnostic tool.\n"
            "- Predictions must be verified by licensed medical professionals and clinical diagnostic tests."
        )
    else:
        return (
            "JIVA AI Assistant\n\n"
            "I can answer questions regarding:\n"
            "1. VOC Analysis - Volatile organic compound screening\n"
            "2. Cardiopulmonary Audio - Acoustic sound reasoning\n"
            "3. X-ray Analysis - Radiograph inspection\n"
            "4. Model Performance - Metrics (Accuracy 80.2%, Recall 90.6%)\n"
            "5. SHAP / XAI - Feature contribution explanations\n"
            "6. Application Workflow & Limitations\n\n"
            "How can I assist you?"
        )

def plot_class_probabilities(probabilities, class_names):
    """Generates a probability distribution bar plot styled for light background."""
    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    
    colors = ["#10b981", "#ef4444", "#4b63e6"]
    bars = ax.barh(class_names, probabilities * 100, color=colors, height=0.45, edgecolor="#e8e8e8")
    
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)", color="#707070", fontsize=9, fontweight="500")
    ax.tick_params(colors="#252525", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e8e8e8")
    ax.spines["bottom"].set_color("#e8e8e8")
    ax.grid(axis="x", linestyle="--", alpha=0.3, color="#e8e8e8")
    
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 2, bar.get_y() + bar.get_height()/2, f"{width:.1f}%", 
                va="center", color="#252525", fontsize=9, fontweight="600")
        
    plt.tight_layout()
    return fig

def plot_confusion_matrix_fig(cm, class_names):
    """Generates a confusion matrix heatmap styled for light theme."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                annot_kws={"size": 11, "weight": "bold", "color": "#1e2033"})
    
    ax.set_xlabel("Predicted Label", color="#707070", fontsize=9, fontweight="500")
    ax.set_ylabel("True Label", color="#707070", fontsize=9, fontweight="500")
    ax.tick_params(colors="#252525", labelsize=9)
    plt.tight_layout()
    return fig

def explain_prediction_shap(classifier, input_df, X_background, feature_names, class_names):
    """
    Computes SHAP explanations safely for Bagging Classifier.
    Model-agnostic KernelExplainer with small background set on light background.
    Never crashes the web app.
    """
    try:
        import shap
        
        if len(X_background) > 15:
            bg_sample = X_background.sample(15, random_state=42)
        else:
            bg_sample = X_background
            
        def predict_fn(data):
            if not isinstance(data, pd.DataFrame):
                data = pd.DataFrame(data, columns=feature_names)
            return classifier.predict_proba(data)
            
        explainer = shap.KernelExplainer(predict_fn, bg_sample)
        shap_vals = explainer.shap_values(input_df, nsamples=30)
        
        fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="#ffffff")
        ax.set_facecolor("#ffffff")
        
        if isinstance(shap_vals, np.ndarray) and len(shap_vals.shape) == 3:
            vals = shap_vals[0]
            mean_imp = np.abs(vals).mean(axis=1)
        elif isinstance(shap_vals, list):
            vals_list = [np.abs(sv[0]) for sv in shap_vals]
            mean_imp = np.mean(vals_list, axis=0)
        else:
            mean_imp = np.abs(shap_vals[0])
            
        top_idx = np.argsort(mean_imp)[-10:]
        top_features = [feature_names[i] for i in top_idx]
        top_values = mean_imp[top_idx]
        
        ax.barh(top_features, top_values, color="#4b63e6", edgecolor="#3b82f6", height=0.55)
        ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)", color="#707070", fontsize=9)
        ax.tick_params(colors="#252525", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#e8e8e8")
        ax.spines["bottom"].set_color("#e8e8e8")
        ax.grid(axis="x", linestyle="--", alpha=0.3, color="#e8e8e8")
        plt.title("Feature Contribution (Top 10 VOCs)", color="#252525", fontsize=11, fontweight="bold")
        plt.tight_layout()
        
        return fig, "SHAP local contribution computed successfully.", None
        
    except Exception as e:
        fallback_msg = f"SHAP explanation fallback triggered: {str(e)}"
        return None, fallback_msg, str(e)


def check_connectivity(
    url: str = "https://huggingface.co",
    timeout: int = 2,
) -> bool:
    """
    Checks whether internet connectivity is available.

    Sends a single HTTPS HEAD request to `url` with a `timeout`-second
    deadline.  HEAD is used because it transfers no body, keeping the probe
    as lightweight as possible.

    Parameters
    ----------
    url : str
        The endpoint to probe.  Defaults to huggingface.co — the same host
        that the HuggingFace model loaders contact — so a True result means
        the model-loading network path is reachable.
    timeout : int
        Maximum seconds to wait for the server to respond.  Defaults to 2.

    Returns
    -------
    bool
        True  — HTTP response received within the timeout (internet reachable).
        False — Any exception (timeout, DNS failure, no route, SSL error, …).

    Notes
    -----
    * Uses only ``urllib.request`` from the standard library; adds no new
      package dependencies.
    * Never raises — all exceptions are caught and mapped to False.
    """
    import urllib.request

    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False
