"""
app.py — Surveillance: Multi-Camera Security, Object Detection & Evidence Management Portal.

Run locally with:
    venv\\Scripts\\streamlit.exe run app.py --server.address 127.0.0.1
"""

from __future__ import annotations

import base64
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

# Disable oneDNN/MKLDNN on Windows before any Paddle/detector imports
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(__file__).resolve().parent / ".paddlex"))

import cv2
import pandas as pd
import streamlit as st

from alerts import AlertClipRecorder, cleanup_old_evidence, save_face_crop, save_snapshot, send_telegram_alert
from database import WatchlistManager, validate_camera_source, validate_email, validate_mobile

DATA_DIR = Path("data")
PERSONS_DIR = DATA_DIR / "persons"
VEHICLES_DIR = DATA_DIR / "vehicles"
AVATARS_DIR = DATA_DIR / "avatars"
CLIPS_DIR = Path("saved_clips")

CAMERA_SVG = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 8l12-4 4 7-12 4z"/><path d="M16 11l4 2v4l-4-1"/><path d="M7 14v5H3"/></svg>'

CUSTOM_CSS = """
<style>
html, body, .stApp, .main {
    background-color: #F6F8FA !important;
    color: #0F172A !important;
    overflow-x: hidden !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container { padding-top: 2rem !important; padding-bottom: 24px !important; max-width: 1380px !important; }
.surv-corner-logo {
    position: fixed; top: 10px; left: 56px; z-index: 999999;
    display: inline-flex; align-items: center; gap: 8px;
    font-weight: 700; font-size: 0.95rem; letter-spacing: 0.05em;
    color: #0F172A; background: rgba(246, 248, 250, 0.88);
    backdrop-filter: blur(6px); padding: 5px 12px;
    border-radius: 8px; border: 1px solid #E2E8F0;
    pointer-events: none;
}
.surv-topbar {
    background: transparent; color: #0F172A;
    border-bottom: 1px solid #E2E8F0;
    display: flex; align-items: center; justify-content: flex-end;
    padding: 4px 4px 12px 4px; gap: 12px; margin-bottom: 16px;
}
.surv-brand { display: inline-flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1rem; letter-spacing: 0.04em; color: #0F172A; }
.surv-sub { font-size: 0.72rem; color: #64748B; font-weight: 400; letter-spacing: 0; }
.surv-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 0.76rem; font-family: "JetBrains Mono", Consolas, monospace; }
.surv-pill {
    padding: 4px 10px; border-radius: 999px;
    border: 1px solid #E2E8F0; background: #F8FAFC; color: #334155;
}
.surv-pill-live { background: #F0FDF4; border-color: #BBF7D0; color: #16A34A; font-weight: 600; }
.surv-user-pill { display: inline-flex; align-items: center; gap: 8px; padding: 3px 12px 3px 4px; border-radius: 999px; border: 1px solid #CBD5E1; background: #FFFFFF; color: #0F172A; font-weight: 600; }
.surv-avatar { width: 26px; height: 26px; border-radius: 50%; object-fit: cover; border: 1px solid #94A3B8; }
.surv-avatar-init { width: 26px; height: 26px; border-radius: 50%; background: #1E293B; color: #FFFFFF; display: inline-flex; align-items: center; justify-content: center; font-size: 0.72rem; font-weight: 700; }
.hub-card {
    border: 1px solid #E2E8F0; border-radius: 10px; padding: 18px;
    background: #FFFFFF; min-height: 175px; margin-bottom: 6px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.hub-title { font-size: 1.05rem; font-weight: 600; color: #0F172A; margin: 8px 0 6px 0; }
.hub-desc { font-size: 0.84rem; color: #475569; line-height: 1.45; min-height: 54px; }
.hub-tag {
    display: inline-block; font-size: 0.74rem; padding: 2px 9px;
    border-radius: 999px; border: 1px solid #E2E8F0;
    background: #F8FAFC; color: #334155; margin-top: 8px;
}
.nvr-cam-bar {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 8px 8px 0 0; padding: 6px 10px;
    font-family: "JetBrains Mono", Consolas, monospace; font-size: 0.78rem;
    color: #0F172A; display: flex; justify-content: space-between; align-items: center;
}
.nvr-live-dot { color: #16A34A; font-weight: 600; }
details.guide-card {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 10px;
    color: #0F172A; transition: background-color 0.2s ease;
}
details.guide-card[open] { background: #F8FAFC; }
details.guide-card summary {
    cursor: pointer; font-weight: 600; min-height: 42px;
    display: flex; align-items: center; justify-content: space-between;
}
.guide-tag {
    font-size: 0.72rem; font-weight: 500; padding: 2px 8px; border-radius: 5px;
    border: 1px solid #E2E8F0; background: #F8FAFC; color: #475569;
}
.surv-footer {
    margin-top: 32px; padding: 14px 16px;
    border-top: 1px solid #E2E8F0;
    display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 10px; font-size: 0.76rem; color: #64748B;
}
input, textarea, select,
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div,
[data-testid="stExpander"],
[data-testid="stDataFrame"] {
    box-sizing: border-box !important; max-width: 100% !important;
    overflow-wrap: break-word !important; word-break: break-word !important;
}
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    min-height: 42px !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1.5px solid #94A3B8 !important;
}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #F1F5F9 !important;
    border-color: #475569 !important;
}
.stButton > button[kind="primary"],
[data-testid="baseButton-primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    border: 1.5px solid #1E293B !important;
    font-weight: 700 !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="baseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    background-color: #0F172A !important;
    border-color: #0F172A !important;
}
[data-baseweb="tab"] { min-height: 42px !important; border-radius: 6px !important; font-weight: 600 !important; }
.st-key-surv_nav [data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    align-items: center !important;
}
.st-key-surv_nav [data-testid="stHorizontalBlock"] > div {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}
.st-key-surv_nav button {
    white-space: nowrap !important;
    width: auto !important;
    padding: 0 16px !important;
}
.st-key-surv_nav button p {
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
.cctv-timeline-bar {
    display: flex; flex-wrap: wrap; gap: 8px;
    padding: 10px; border: 1px solid #E2E8F0; border-radius: 8px;
    background: #FFFFFF; margin-bottom: 12px;
}
.cctv-chapter {
    position: relative; display: inline-block;
    padding: 5px 10px; border-radius: 6px;
    background: #F1F5F9; border: 1px solid #CBD5E1;
    font-family: "JetBrains Mono", Consolas, monospace; font-size: 0.78rem;
    color: #0F172A; cursor: pointer;
}
.cctv-chapter:hover { background: #1E293B; color: #FFFFFF; }
.cctv-tooltip {
    display: none; position: absolute; bottom: 115%; left: 0; z-index: 9999;
    width: 220px; padding: 8px; border-radius: 8px;
    background: #FFFFFF; color: #0F172A;
    border: 1px solid #CBD5E1; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.18);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 0.76rem;
}
.cctv-chapter:hover .cctv-tooltip { display: block; }
@media (max-width: 767px) {
    input, textarea, select { font-size: 16px !important; }
    .surv-pills { display: none; }
}
</style>
"""


def play_alert_beep() -> None:
    try:
        import winsound

        winsound.Beep(1000, 250)
    except Exception:
        pass


@st.cache_resource
def load_detector():
    """Lazy-load YOLO + PaddleOCR + YuNet/SFace only when monitoring or enrolling faces."""
    from detector import VehicleDetector

    return VehicleDetector(model_path="yolo11n.pt", conf_threshold=0.40, no_plate_threshold=5)


def render_footer() -> None:
    ts_now = datetime.now().strftime("%I:%M %p")
    st.markdown(
        f'<div class="surv-footer"><span>Surveillance System running on Local Network Node • Restricted to authenticated operators • Data stored in local SQLite database</span><span>Last updated: {ts_now}</span></div>',
        unsafe_allow_html=True,
    )


def render_auth_gate(db: WatchlistManager) -> Optional[dict]:
    """Screen 1: Centered two-column Sign In / Register portal with locked top nav."""
    if st.session_state.get("user"):
        return st.session_state["user"]

    st.markdown(
        f'<div class="surv-corner-logo">{CAMERA_SVG}<span>SURVEILLANCE</span></div>'
        f'<div class="surv-topbar"><div class="surv-pills"><span class="surv-pill">Secure Local Portal</span><span class="surv-pill">v2.5.0 • Node: Localhost</span></div></div>',
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1, 4.5, 1])
    with center_col:
        with st.container(border=True):
            col_left, col_right = st.columns(2, gap="large")
            with col_left:
                st.subheader("Sign In")
                st.caption("Access live monitoring and evidence logs")
                with st.form("login_form"):
                    email = st.text_input("Email ID", placeholder="e.g., operator@example.com")
                    pw = st.text_input("Password", type="password", placeholder="••••••••")
                    c_rem, c_fp = st.columns(2)
                    c_rem.checkbox("Remember me", value=False)
                    c_fp.markdown('<div style="text-align:right;font-size:0.8rem;opacity:0.7;padding-top:8px;">Forgot password?</div>', unsafe_allow_html=True)
                    if st.form_submit_button("Sign In to Dashboard", type="primary", use_container_width=True):
                        user = db.authenticate_user(email, pw)
                        if user:
                            st.session_state["user"] = user
                            st.session_state["active_page"] = "Overview"
                            st.rerun()
                        else:
                            st.error("Invalid Email ID or password.")

                st.caption("Or continue with")
                sc1, sc2 = st.columns(2)
                if sc1.button("Continue with Google", use_container_width=True):
                    st.info("Configure `GOOGLE_OAUTH_CLIENT_ID` in `.streamlit/secrets.toml` to enable Google Sign-In.")
                if sc2.button("Other SSO / Passkey", use_container_width=True):
                    st.info("Configure an OIDC/SSO provider in `.streamlit/secrets.toml` to enable external SSO.")
                st.caption("Authorized personnel only. Sessions are audited.")

            with col_right:
                st.subheader("Register Account")
                st.caption("Create operator credentials")
                admin_exists = db.has_admin()
                role_choices = ["Field Operator"] if admin_exists else ["System Administrator", "Field Operator"]
                with st.form("register_form"):
                    fn = st.text_input("Full Name", placeholder="e.g., Rajesh Kumar")
                    reg_email = st.text_input("Email ID", placeholder="e.g., rajesh@example.com")
                    mob = st.text_input("Mobile Number", placeholder="e.g., 9876543210")
                    org = st.text_input("Organization / Unit", placeholder="e.g., Security Gate / Operations")
                    role = st.selectbox("Role", role_choices)
                    pw1 = st.text_input("Password", type="password", placeholder="Minimum 8 characters")
                    pw2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    if st.form_submit_button("Create Account", type="primary", use_container_width=True):
                        ok_e, e_msg = validate_email(reg_email)
                        ok_m, m_msg = validate_mobile(mob)
                        if not fn.strip():
                            st.error("Full Name is required.")
                        elif not ok_e:
                            st.error(e_msg)
                        elif not ok_m or not m_msg:
                            st.error("Please enter a valid 10-digit mobile number.")
                        elif len(pw1) < 8:
                            st.error("Password must be at least 8 characters.")
                        elif pw1 != pw2:
                            st.error("Passwords do not match.")
                        else:
                            ok, msg = db.register_user(fn, e_msg, m_msg, org, role, pw1)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)
                st.caption(
                    "New public accounts are Field Operators. Only an existing Administrator can promote roles."
                    if admin_exists
                    else "Initial setup: create the primary System Administrator account."
                )
    render_footer()
    return None


def _avatar_html(user: dict) -> str:
    """Return a circular profile image tag or initials circle for the user."""
    av_path = Path(str(user.get("avatar_path") or ""))
    if av_path.is_file():
        b64 = base64.b64encode(av_path.read_bytes()).decode("utf-8")
        ext = av_path.suffix.lstrip(".").lower() or "jpeg"
        return f'<img class="surv-avatar" src="data:image/{ext};base64,{b64}" alt="avatar"/>'
    initials = "".join(p[0].upper() for p in str(user.get("full_name", "U")).split()[:2]) or "U"
    return f'<span class="surv-avatar-init">{initials}</span>'


def render_topbar(user: dict, active_cams_count: int, free_pct: int) -> None:
    """Locked corner Surveillance logo + transparent right-aligned status pills."""
    av_tag = _avatar_html(user)
    html = (
        f'<div class="surv-corner-logo">{CAMERA_SVG}<span>SURVEILLANCE</span></div>'
        f'<div class="surv-topbar">'
        f'<div class="surv-pills">'
        f'<span class="surv-pill surv-pill-live">● System Online</span>'
        f'<span class="surv-pill">{active_cams_count} Active Cameras</span>'
        f'<span class="surv-pill">Localhost:8501</span>'
        f'<span class="surv-pill">Disk: {free_pct}% Free</span>'
        f'<span class="surv-user-pill">{av_tag}<span>{user["full_name"]} ({user["role"]})</span></span>'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_account_settings(db: WatchlistManager, user: dict) -> None:
    """Account Settings: view/edit profile details, upload circular avatar, delete account, or logout."""
    st.subheader("Account Settings")
    c_left, c_right = st.columns([1, 2], gap="large")
    with c_left:
        with st.container(border=True):
            av_path = Path(str(user.get("avatar_path") or ""))
            if av_path.is_file():
                st.image(str(av_path), width=120)
            else:
                st.markdown(f'<div style="transform:scale(2.2);transform-origin:top left;margin-bottom:36px;">{_avatar_html(user)}</div>', unsafe_allow_html=True)
            st.markdown(f"### {user['full_name']}")
            st.caption(f"Email: `{user.get('email', '')}`")
            st.caption(f"Role: `{user['role']}`")
            st.caption(f"Mobile: `{user.get('mobile_number', 'N/A')}`")
            st.caption(f"Org: `{user.get('organization', 'N/A')}`")
            if st.button("Logout from Settings", type="primary", use_container_width=True, key="settings_logout"):
                st.session_state.pop("user", None)
                st.session_state["monitoring"] = False
                st.rerun()

    with c_right:
        with st.form("edit_account_form"):
            st.markdown("**Edit Account Details**")
            u_name = st.text_input("Full Name*", value=user["full_name"])
            u_mob = st.text_input("Mobile Number*", value=user.get("mobile_number", ""))
            u_org = st.text_input("Organization / Unit", value=user.get("organization", ""))
            u_av = st.file_uploader("Profile Photo (optional)", type=["jpg", "jpeg", "png"])
            if st.form_submit_button("Save Profile Changes", type="primary"):
                ok_m, m_msg = validate_mobile(u_mob)
                if not u_name.strip():
                    st.error("Full Name is required.")
                elif not ok_m or not m_msg:
                    st.error("Please enter a valid 10-digit mobile number.")
                else:
                    new_av_path = None
                    if u_av is not None:
                        AVATARS_DIR.mkdir(parents=True, exist_ok=True)
                        ext = Path(u_av.name).suffix or ".jpg"
                        dest = AVATARS_DIR / f"user_{user['id']}{ext}"
                        dest.write_bytes(u_av.getvalue())
                        new_av_path = str(dest)
                    updated = db.update_user_profile(user["id"], u_name, m_msg, u_org, new_av_path)
                    if updated:
                        st.session_state["user"] = updated
                        st.success("Profile updated successfully.")
                        st.rerun()

        with st.expander("Delete Account", expanded=False):
            st.warning("Deleting your account permanently removes your login credentials.")
            del_chk = st.checkbox("I confirm I want to delete my account permanently.", key="del_acc_chk")
            if st.button("Delete My Account", key="del_acc_btn"):
                if not del_chk:
                    st.error("Please check the confirmation box first.")
                else:
                    db.delete_user_account(user["id"])
                    st.session_state.pop("user", None)
                    st.session_state["monitoring"] = False
                    st.rerun()

        if user["role"] == "System Administrator":
            st.divider()
            st.subheader("Administrator: User & Role Management")
            users_df = db.get_users_df()
            st.dataframe(users_df, use_container_width=True)
            if not users_df.empty:
                u_opts = [f"#{r['id']} | {r['full_name']} ({r['email']}) — {r['role']}" for _, r in users_df.iterrows()]
                sel_u = st.selectbox("Select User to Manage", u_opts, key="adm_sel_u")
                target_id = int(sel_u.split("|")[0].strip().lstrip("#"))
                c_r1, c_r2 = st.columns(2)
                new_r = c_r1.selectbox("Assign Role", ["Field Operator", "System Administrator"], key="adm_new_role")
                if c_r2.button("Update User Role", key="adm_upd_role"):
                    ok, msg = db.update_user_role(target_id, new_r, user["role"])
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)


def render_sidebar(user: dict) -> dict:
    """Sidebar account summary, engine switcher, surveillance target & cleanup controls."""
    st.sidebar.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">{_avatar_html(user)}'
        f'<div><strong>{user["full_name"]}</strong><br><span style="font-size:0.78rem;color:#64748B;">{user["role"]}</span></div></div>',
        unsafe_allow_html=True,
    )
    sb1, sb2 = st.sidebar.columns(2)
    if sb1.button("Settings", use_container_width=True):
        st.session_state["active_page"] = "Settings"
        st.rerun()
    if sb2.button("Logout", use_container_width=True):
        st.session_state.pop("user", None)
        st.session_state["monitoring"] = False
        st.rerun()

    st.sidebar.divider()
    engine_mode = st.sidebar.radio(
        "AI Engine Mode",
        ["Free Unlimited (100% Local)", "Strong AI Model (Vision API)"],
    )
    vlm_provider = "Gemini Flash"
    vlm_api_key = ""
    vlm_base_url = ""
    if engine_mode == "Strong AI Model (Vision API)":
        vlm_provider = st.sidebar.selectbox(
            "Vision API Provider", ["Gemini Flash", "OpenAI-Compatible (Groq/OpenRouter)"]
        )
        vlm_api_key = st.sidebar.text_input("API Key (falls back to Local if empty)", type="password")
        if vlm_provider != "Gemini Flash":
            vlm_base_url = st.sidebar.text_input("Base URL", value="https://api.groq.com/openai/v1")

    surveillance_mode = st.sidebar.selectbox(
        "Surveillance Target",
        ["Vehicles + Persons", "Vehicles Only", "Person Surveillance Only"],
    )
    enable_beep = st.sidebar.checkbox("Enable Audio Beep on Alert", value=True)
    show_person_boxes = st.sidebar.checkbox("Show Person Boxes", value=False)

    col1, col2 = st.sidebar.columns(2)
    if col1.button("Start Monitoring", type="primary", use_container_width=True):
        st.session_state["monitoring"] = True
        st.session_state["active_page"] = "Live Monitoring"
        st.session_state["jump_to_live"] = True
        st.rerun()
    if col2.button("Stop Monitoring", use_container_width=True):
        st.session_state["monitoring"] = False

    st.sidebar.divider()
    st.sidebar.subheader("Storage & Auto-Cleanup")
    retention_days = st.sidebar.number_input("Max Retention (Days)", min_value=1, max_value=90, value=7)
    if st.sidebar.button("Run Disk Cleanup Now", use_container_width=True):
        deleted, free_gb = cleanup_old_evidence(max_age_days=int(retention_days), min_free_gb=2.0)
        st.sidebar.success(f"Removed {deleted} old file(s). Free space: {free_gb:.2f} GB")

    return {
        "engine_mode": engine_mode,
        "vlm_provider": vlm_provider,
        "vlm_api_key": vlm_api_key,
        "vlm_base_url": vlm_base_url,
        "surveillance_mode": surveillance_mode,
        "enable_beep": enable_beep,
        "show_person_boxes": show_person_boxes,
    }


def render_overview_hub(db: WatchlistManager, user: dict) -> None:
    """Screen 2: Role-Scoped Surveillance Dashboard Hub."""
    scope_label = (
        "Administrator Console • System-Wide Visibility"
        if user["role"] == "System Administrator"
        else f"Operator Workspace ({user['full_name']}) • Private Isolated View"
    )
    st.subheader("Surveillance Dashboard")
    st.caption(f"Multi-Camera Security, Object Detection & Evidence Portal — {scope_label}")

    cams = db.get_cameras(user_id=user["id"], user_role=user["role"])
    active_cams = [c for c in cams if c["is_active"]]

    cards = [
        (
            "Live Monitoring",
            f"Real-time feed across {len(active_cams)} active camera(s). Live activity tracking, known/unknown detection, and active alert monitoring.",
            f"{len(active_cams)} Feeds Active",
            "Open Live View",
            "Live Monitoring",
        ),
        (
            "Camera Logs",
            "Logs grouped per camera with selection filters. Review camera-specific activity, connection logs, and captured frames.",
            f"{len(cams)} Configured Cameras",
            "View Camera Logs",
            "Cameras",
        ),
        (
            "Vehicle Surveillance",
            "Vehicle Watchlist & Reference entries. View registered plates, vehicle make/model (Splendor, Alto, etc.), and multi-angle reference photos.",
            "Watchlist & Reference",
            "Manage Vehicles",
            "Vehicle Surveillance",
        ),
        (
            "Person Surveillance",
            "Person Watchlist & Reference management. Enroll staff, visitors, and suspects with address, mobile, organization, and face photos.",
            "Faces & Profiles",
            "Manage Persons",
            "Person Surveillance",
        ),
        (
            "Alert & Evidence",
            "Organized evidence archive. Filterable detection logs, snapshot images, playable .mp4 clips, and location map coordinates.",
            "Evidence Archives",
            "Browse Evidence",
            "Alert & Evidence",
        ),
        (
            "Help & Setup Guide",
            "Step-by-step interactive setup and troubleshooting guides. Connecting USB, smartphone, IP, and CCTV cameras.",
            "9 Connection Guides",
            "View Setup Guide",
            "Help & Setup Guide",
        ),
    ]

    for row_idx in range(0, 6, 3):
        cols = st.columns(3, gap="medium")
        for col_idx, card in enumerate(cards[row_idx : row_idx + 3]):
            title, desc, badge, btn_label, target_page = card
            with cols[col_idx]:
                st.markdown(
                    f"""
                    <div class="hub-card">
                        <div class="hub-title">{title}</div>
                        <div class="hub-desc">{desc}</div>
                        <span class="hub-tag">{badge}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(btn_label, key=f"hub_{target_page}", use_container_width=True):
                    st.session_state["active_page"] = target_page
                    st.rerun()


def _friendly_camera_error(cam: dict, exc: Exception) -> str:
    """Convert technical camera exceptions into clear, non-technical guidance."""
    raw = str(exc).lower()
    src = str(cam.get("source", ""))
    if src.isdigit():
        return (
            f"Camera '{cam['name']}' (USB #{src}) is not responding. "
            "Please check that the webcam is plugged in and not being used by another app."
        )
    if "http" in raw or "rtsp" in raw or "could not open" in raw:
        return (
            f"Cannot connect to '{cam['name']}' at {src}. "
            "Please verify your phone/CCTV is turned on, connected to the same Wi-Fi/hotspot, and using the right IP/port (usually :8080/video)."
        )
    return (
        f"Camera '{cam['name']}' encountered a temporary issue and stopped showing video. "
        "Please check its cable or network connection and click Start Monitoring again."
    )


def render_live_monitoring(db: WatchlistManager, cfg: dict, user: dict) -> None:
    st.markdown('<div id="live-monitoring-anchor"></div>', unsafe_allow_html=True)
    if st.session_state.pop("jump_to_live", False):
        st.components.v1.html(
            "<script>window.parent.document.getElementById('live-monitoring-anchor')?.scrollIntoView({behavior:'smooth'});</script>",
            height=0,
        )

    st.subheader("Live Monitoring")
    active_cams = db.get_cameras(active_only=True, user_id=user["id"], user_role=user["role"])
    c_view, c_focus = st.columns([2, 2])
    view_mode = c_view.radio(
        "Camera Grid Size", ["2x2 Grid", "Compact (3-Col)", "Single-Camera Focus"], horizontal=True
    )
    if view_mode == "Single-Camera Focus" and active_cams:
        focus_name = c_focus.selectbox(
            "Focus Camera", [f"{c['name']} ({c['location']})" for c in active_cams]
        )
        active_cams = [c for c in active_cams if f"{c['name']} ({c['location']})" == focus_name]

    alert_placeholder = st.empty()
    if not st.session_state["monitoring"]:
        st.info("Click **Start Monitoring** in the sidebar to begin live detection.")
    elif not active_cams:
        st.warning("No active cameras configured. Enable or add a camera in **Cameras**.")
    else:
        from detector import CameraStream

        detector = load_detector()
        if detector.vlm_quota_exhausted and cfg["engine_mode"].startswith("Strong AI"):
            st.warning("API quota reached — running Local Unlimited")

        num_cols = 3 if view_mode == "Compact (3-Col)" else (2 if view_mode == "2x2 Grid" else 1)
        cam_cols = st.columns(num_cols)
        cam_slots = []
        for idx, cam in enumerate(active_cams):
            src: int | str = int(cam["source"]) if cam["source"].isdigit() else cam["source"]
            stream = None
            recorder = None
            err_msg = ""
            try:
                stream = CameraStream(src).start()
                recorder = AlertClipRecorder(output_dir=CLIPS_DIR, fps=10.0, buffer_seconds=5)
            except Exception as exc:
                err_msg = _friendly_camera_error(cam, exc)

            with cam_cols[idx % num_cols]:
                bar_ph = st.empty()
                if err_msg:
                    bar_ph.markdown(
                        f'<div class="nvr-cam-bar"><span>{cam["location"]} • {cam["name"]}</span>'
                        f'<span style="color:#DC2626;font-weight:600;">● OFFLINE</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    bar_ph.markdown(
                        f'<div class="nvr-cam-bar"><span>{cam["location"]} • {cam["name"]}</span>'
                        f'<span class="nvr-live-dot">● LIVE</span></div>',
                        unsafe_allow_html=True,
                    )
                ph = st.empty()
                if err_msg:
                    ph.error(err_msg)
            cam_slots.append((cam, stream, recorder, ph, bar_ph, err_msg))

        working_streams = [s for s in cam_slots if s[1] is not None]
        try:
            user_id = st.session_state["user"]["id"]
            while st.session_state.get("monitoring", False) and working_streams:
                all_alerts: list[str] = []
                for cam, stream, recorder, ph, bar_ph, _ in working_streams:
                    try:
                        st_label = getattr(stream, "status", "Live")
                        fps_val = getattr(stream, "fps", 0.0)
                        dot_color = "#16A34A" if st_label == "Live" else ("#D97706" if st_label == "Reconnecting" else "#DC2626")
                        bar_ph.markdown(
                            f'<div class="nvr-cam-bar"><span>{cam["location"]} • {cam["name"]} ({fps_val:.1f} FPS)</span>'
                            f'<span style="color:{dot_color};font-weight:600;">● {st_label.upper()}</span></div>',
                            unsafe_allow_html=True,
                        )

                        ret, frame = stream.read()
                        if not ret or frame is None:
                            continue

                        annotated, detections, _ = detector.process_frame(
                            frame,
                            draw=True,
                            show_person_boxes=cfg["show_person_boxes"],
                            surveillance_mode=cfg["surveillance_mode"],
                            engine_mode=cfg["engine_mode"],
                            vlm_provider=cfg["vlm_provider"],
                            vlm_api_key=cfg["vlm_api_key"],
                            vlm_base_url=cfg["vlm_base_url"],
                            location_label=cam["location"],
                            op_start_hour=int(cam.get("op_start_hour", 0)),
                            op_end_hour=int(cam.get("op_end_hour", 24)),
                            zone_coords=str(cam.get("zone_coords", "")),
                        )
                        detected_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                        if detector.last_tamper_alert:
                            all_alerts.append(f"[{detected_ts} | {cam['location']}] {detector.last_tamper_alert}")
                            if detector.should_log_event(f"tamper_{cam['name']}", cooldown_sec=20.0):
                                tamper_snap = save_snapshot(frame, "CAMERA_TAMPER", location=cam["location"], timestamp=detected_ts)
                                recorder.trigger_alert("CAMERA_TAMPER")
                                db.log_detection(
                                    location=cam["location"],
                                    camera_name=cam["name"],
                                    engine_mode=cfg["engine_mode"],
                                    category="camera",
                                    alert_type="CAMERA_TAMPER",
                                    observed_activity=detector.last_tamper_alert,
                                    severity="High",
                                    snapshot_path=tamper_snap,
                                    timestamp=detected_ts,
                                    latitude=cam.get("latitude", 18.5204),
                                    longitude=cam.get("longitude", 73.8567),
                                    created_by=user_id,
                                )

                        for det in detections:
                            x1, y1, x2, y2 = det.bbox
                            crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
                            is_visible = crop.size > 0 and crop.shape[0] >= 60 and crop.shape[1] >= 60

                            if det.label in ("car", "motorcycle", "bus", "truck"):
                                alert_status = "CLEAR"
                                person_details = ""
                                if det.no_plate_alert:
                                    alert_status = "NO_PLATE"
                                else:
                                    pm = db.check_plate(det.plate_text, det.label, det.color)
                                    if pm.alert_status.startswith("WATCHLIST_"):
                                        alert_status = "THEFT_MATCH"
                                    elif pm.alert_status == "SUSPECT_FAKE_PLATE":
                                        alert_status = "SUSPECT_FAKE_PLATE"
                                    else:
                                        vm = db.match_stolen_vehicle(crop)
                                        if vm.alert_status == "STOLEN_VISUAL_MATCH":
                                            alert_status = "SIMILAR_VEHICLE"

                                if det.observed_activity != "Normal Entry" and alert_status == "CLEAR":
                                    alert_status = det.observed_activity.upper().replace(" ", "_").replace("/", "_")

                                if det.plate_text:
                                    person_details = db.get_person_details(plate=det.plate_text)

                                snap = (
                                    save_snapshot(crop, alert_status, location=cam["location"], timestamp=detected_ts)
                                    if (alert_status != "CLEAR" and is_visible)
                                    else ""
                                )
                                if alert_status != "CLEAR":
                                    msg = f"[{detected_ts} | {cam['location']}] {alert_status}: {det.color or ''} {det.vlm_description or det.label} {det.plate_text or ''}".strip()
                                    if person_details:
                                        msg += f" ({person_details})"
                                    all_alerts.append(msg)
                                    recorder.trigger_alert(alert_status)

                                if detector.should_log_event(f"veh_{cam['name']}_{det.track_id}_{alert_status}", cooldown_sec=12.0):
                                    db.log_detection(
                                        location=cam["location"],
                                        camera_name=cam["name"],
                                        engine_mode=cfg["engine_mode"],
                                        category="vehicle",
                                        vehicle_type=det.label,
                                        vehicle_description=det.vlm_description or f"{det.color or ''} {det.label}".strip(),
                                        color=det.color or "",
                                        plate_number=det.plate_text or "Unreadable / None",
                                        person_details=person_details,
                                        alert_type=alert_status,
                                        confidence=det.confidence,
                                        snapshot_path=snap,
                                        timestamp=detected_ts,
                                        latitude=cam.get("latitude", 18.5204),
                                        longitude=cam.get("longitude", 73.8567),
                                        match_status="Known" if alert_status in ("THEFT_MATCH", "SIMILAR_VEHICLE") else "Unknown",
                                        observed_activity=det.observed_activity,
                                        duration_sec=det.duration_sec,
                                        severity=det.severity,
                                        created_by=user_id,
                                    )

                            elif det.label == "person":
                                is_known = bool(det.person_name)
                                alert_status = "WATCHLIST_MATCH" if is_known else (
                                    det.observed_activity.upper().replace(" ", "_").replace("/", "_")
                                    if det.observed_activity != "Normal Entry"
                                    else "CLEAR"
                                )
                                person_details = db.get_person_details(full_name=det.person_name) if is_known else ""
                                snap = (
                                    save_snapshot(
                                        frame,
                                        det.person_name or f"visitor_{det.track_id or 0}",
                                        location=cam["location"],
                                        timestamp=detected_ts,
                                    )
                                    if is_visible
                                    else ""
                                )
                                face_p = (
                                    save_face_crop(
                                        det.face_crop if det.face_crop is not None else crop,
                                        det.person_name or f"visitor_{det.track_id or 0}",
                                    )
                                    if is_visible
                                    else ""
                                )
                                linked_veh_txt = ""
                                linked_plate = ""
                                linked_vtype = ""
                                linked_vcolor = ""
                                linked_vdesc = ""
                                if det.linked_vehicle:
                                    linked_plate = det.linked_vehicle["plate_number"]
                                    linked_vtype = det.linked_vehicle["vehicle_type"]
                                    linked_vcolor = det.linked_vehicle["color"]
                                    linked_vdesc = det.linked_vehicle["description"]
                                    linked_veh_txt = f"{linked_vdesc} ({linked_plate})"

                                if is_known or alert_status != "CLEAR":
                                    all_alerts.append(
                                        f"[{detected_ts} | {cam['location']}] {alert_status}: {person_details or det.person_name or f'Unknown Visitor #{det.track_id or 0}'} • {det.observed_activity}"
                                    )
                                    recorder.trigger_alert(alert_status)

                                if detector.should_log_event(f"per_{cam['name']}_{det.track_id}_{alert_status}", cooldown_sec=12.0):
                                    db.log_detection(
                                        location=cam["location"],
                                        camera_name=cam["name"],
                                        engine_mode=cfg["engine_mode"],
                                        category="person",
                                        vehicle_type=linked_vtype,
                                        vehicle_description=linked_vdesc or linked_veh_txt,
                                        color=linked_vcolor,
                                        plate_number=linked_plate,
                                        person_name=det.person_name or f"Unknown Visitor #{det.track_id or 0}",
                                        person_details=person_details,
                                        alert_type=alert_status,
                                        confidence=det.face_score if is_known else det.confidence,
                                        snapshot_path=snap,
                                        face_crop_path=face_p,
                                        observed_activity=det.observed_activity,
                                        upper_body_color=det.upper_body_color,
                                        arrival_mode=det.arrival_mode,
                                        duration_sec=det.duration_sec,
                                        severity=det.severity,
                                        timestamp=detected_ts,
                                        latitude=cam.get("latitude", 18.5204),
                                        longitude=cam.get("longitude", 73.8567),
                                        match_status="Known" if is_known else "Unknown",
                                        occupation="Known" if is_known else "Unknown",
                                        created_by=user_id,
                                    )

                        saved_clip = recorder.update(annotated)
                        if saved_clip is not None:
                            db.update_latest_clip(cam["name"], str(saved_clip))
                            send_telegram_alert(
                                f"Surveillance Alert [{cam['location']}]: {saved_clip.stem}",
                                video_path=saved_clip,
                            )

                        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        ph.image(rgb, channels="RGB", use_container_width=True)
                    except Exception as cam_exc:
                        ph.warning(_friendly_camera_error(cam, cam_exc))

                if all_alerts:
                    alert_placeholder.error(" | ".join(all_alerts))
                    if cfg["enable_beep"]:
                        play_alert_beep()
                else:
                    alert_placeholder.empty()
        finally:
            for cam, stream, recorder, _, _, _ in working_streams:
                if recorder is not None:
                    flushed = recorder.flush()
                    if flushed is not None:
                        db.update_latest_clip(cam["name"], str(flushed))
                if stream is not None:
                    stream.stop()

    st.divider()
    st.subheader("Recent Live Activity (Last 30 Min)")
    live_filter = st.radio(
        "Filter Activity", ["All Recent", "Known Only", "Unknown Only"], horizontal=True, key="live_act_filter"
    )
    recent_df = db.get_recent_detections_df(
        minutes=30, limit=25, user_id=user["id"], user_role=user["role"]
    )
    if recent_df.empty:
        st.info("No recent activity in the last 30 minutes.")
    else:
        if live_filter == "Known Only":
            recent_df = recent_df[recent_df["match_status"] == "Known"]
        elif live_filter == "Unknown Only":
            recent_df = recent_df[recent_df["match_status"] == "Unknown"]
        cols = [
            c
            for c in ["timestamp", "location", "camera_name", "match_status", "person_name", "plate_number", "vehicle_description", "alert_type"]
            if c in recent_df.columns
        ]
        st.dataframe(recent_df[cols], use_container_width=True, height=220)


def render_cameras_page(db: WatchlistManager, user: dict) -> None:
    st.subheader("Cameras & Per-Camera Logs")
    c_scan, c_gps = st.columns(2)
    if c_scan.button("Scan Connected USB Cameras (0–5)"):
        from detector import scan_usb_cameras

        found = scan_usb_cameras(5)
        if found:
            st.success(f"Connected USB camera indices: {found}")
        else:
            st.warning("No USB cameras found on 0–5.")
    if c_gps.button("Detect My Location (GPS/IP)"):
        try:
            import requests as _req

            r = _req.get("http://ip-api.com/json", timeout=5).json()
            if r.get("status") == "success":
                st.session_state["gps_lat"] = float(r["lat"])
                st.session_state["gps_lon"] = float(r["lon"])
                st.success(f"Detected: {r.get('city', '')} ({r['lat']:.4f}, {r['lon']:.4f})")
        except Exception:
            st.warning("Could not auto-detect GPS; enter Latitude/Longitude manually.")

    with st.expander("Add New Camera", expanded=False):
        with st.form("add_camera_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            cam_name = c1.text_input("Camera Name*", placeholder="Gate Cam 1")
            cam_loc = c2.text_input("Location*", placeholder="Main Gate")
            cam_src = c3.text_input("Source (Index or URL)*", placeholder="0 or http://192.168.1.5:8080/video")
            c4, c5, c6, c7, c8 = st.columns(5)
            cam_lat = c4.number_input("Latitude (0 = unset)", value=float(st.session_state.get("gps_lat", 0.0)), format="%.6f")
            cam_lon = c5.number_input("Longitude (0 = unset)", value=float(st.session_state.get("gps_lon", 0.0)), format="%.6f")
            op_start = c6.number_input("Open Hour (0-23)", min_value=0, max_value=23, value=0)
            op_end = c7.number_input("Close Hour (1-24)", min_value=1, max_value=24, value=24)
            z_coords = c8.text_input("Alert Zone % (x1,y1,x2,y2)", placeholder="20,20,80,80")
            if st.form_submit_button("Add Camera", type="primary"):
                ok_src, msg_or_src = validate_camera_source(cam_src)
                if not cam_name.strip() or not cam_loc.strip():
                    st.error("Camera Name and Location are required.")
                elif not ok_src:
                    st.error(msg_or_src)
                else:
                    db.add_camera(cam_name, msg_or_src, cam_loc, cam_lat, cam_lon, created_by=user["id"], op_start_hour=int(op_start), op_end_hour=int(op_end), zone_coords=z_coords)
                    st.success(f"Added camera '{cam_name}' at '{cam_loc}'.")
                    st.rerun()

    for idx, cam in enumerate(db.get_cameras(user_id=user["id"], user_role=user["role"]), start=1):
        cols = st.columns([3, 3, 2, 1])
        cols[0].write(f"**#{idx} {cam['name']}** ({cam['location']})")
        cols[1].code(cam["source"])
        active = cols[2].checkbox("Active", value=cam["is_active"], key=f"cam_act_{cam['id']}")
        if active != cam["is_active"]:
            db.toggle_camera(cam["id"], active, user_id=user["id"], user_role=user["role"])
            st.rerun()
        if cols[3].button("Delete", key=f"cam_del_{cam['id']}"):
            db.delete_camera(cam["id"], user_id=user["id"], user_role=user["role"])
            st.rerun()
        with st.expander(f"Edit Camera #{idx}: {cam['name']}", expanded=False):
            with st.form(f"edit_cam_form_{cam['id']}"):
                ec1, ec2, ec3 = st.columns(3)
                e_name = ec1.text_input("Camera Name*", value=cam["name"], key=f"en_{cam['id']}")
                e_loc = ec2.text_input("Location*", value=cam["location"], key=f"el_{cam['id']}")
                e_src = ec3.text_input("Source*", value=cam["source"], key=f"es_{cam['id']}")
                ec4, ec5 = st.columns(2)
                e_lat = ec4.number_input("Latitude", value=float(cam.get("latitude", 18.5204)), format="%.6f", key=f"elat_{cam['id']}")
                e_lon = ec5.number_input("Longitude", value=float(cam.get("longitude", 73.8567)), format="%.6f", key=f"elon_{cam['id']}")
                if st.form_submit_button("Save Changes"):
                    ok_s, msg_s = validate_camera_source(e_src)
                    if not e_name.strip() or not e_loc.strip():
                        st.error("Camera Name and Location are required.")
                    elif not ok_s:
                        st.error(msg_s)
                    else:
                        db.update_camera(cam["id"], e_name, msg_s, e_loc, e_lat, e_lon, user_id=user["id"], user_role=user["role"])
                        st.success(f"Updated Camera #{idx}.")
                        st.rerun()

    st.divider()
    st.subheader("Per-Camera Logs & Evidence")
    cams_list = db.get_cameras(user_id=user["id"], user_role=user["role"])
    cam_options = ["All Cameras"] + [f"Camera #{i} — {c['name']} ({c['location']})" for i, c in enumerate(cams_list, start=1)]
    sel_cam_opt = st.selectbox("Camera Selection Bar", cam_options, key="cam_log_selector")
    chosen_cam_name = sel_cam_opt.split("—", 1)[1].rsplit("(", 1)[0].strip() if sel_cam_opt != "All Cameras" else None

    cam_df = db.get_detections_by_camera(chosen_cam_name, user_id=user["id"], user_role=user["role"])
    cam_search = st.text_input("Search camera logs (plate, person, alert, timestamp)", "", key="cam_log_search")
    if cam_search.strip() and not cam_df.empty:
        mask = cam_df.apply(lambda r: r.astype(str).str.contains(cam_search.strip(), case=False, na=False).any(), axis=1)
        cam_df = cam_df[mask]

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Events", len(cam_df))
    m2.metric("Alerts", int((cam_df["alert_type"] != "CLEAR").sum()) if not cam_df.empty else 0)
    m3.metric("Known Matches", int((cam_df["match_status"] == "Known").sum()) if (not cam_df.empty and "match_status" in cam_df.columns) else 0)

    if cam_df.empty:
        st.info("No detection logs found for the selected camera.")
    else:
        cols_show = [c for c in ["id", "timestamp", "camera_name", "location", "match_status", "person_name", "plate_number", "vehicle_description", "alert_type"] if c in cam_df.columns]
        st.dataframe(cam_df[cols_show], use_container_width=True, height=220)


def render_vehicle_surveillance(db: WatchlistManager, user: dict) -> None:
    """Screen 3: Vehicle Surveillance (Vehicle Watchlist + Vehicle Reference)."""
    st.subheader("Vehicle Surveillance")
    st.caption("Monitor watchlists, reference photos, and matching detection logs")

    v_tab1, v_tab2 = st.tabs(["Vehicle Watchlist", "Vehicle Reference"])
    with v_tab1:
        wl_df = db.get_watchlist_df()
        det_df = db.get_detections_df(user_id=user["id"], user_role=user["role"])
        veh_det = det_df[det_df["category"] == "vehicle"].copy() if not det_df.empty else pd.DataFrame()

        fc1, fc2, fc3, fc4 = st.columns([3, 1.5, 1.5, 2])
        v_q = fc1.text_input("Search by plate, model, color, or status...", "", key="v_search")
        v_type_f = fc2.selectbox("Type", ["All Vehicles", "Car", "Bike", "Bus", "Truck"], key="v_type_f")
        v_stat_f = fc3.selectbox("Status", ["All", "STOLEN", "SUSPECT"], key="v_stat_f")
        fc4.markdown(
            f"**Watchlist:** {len(wl_df)} &nbsp;|&nbsp; **Flagged:** {int((wl_df['status'] == 'STOLEN').sum()) if not wl_df.empty else 0} &nbsp;|&nbsp; **Logs:** {len(veh_det)}"
        )

        filtered_wl = wl_df.copy()
        if v_type_f != "All Vehicles" and not filtered_wl.empty:
            filtered_wl = filtered_wl[filtered_wl["vehicle_type"].str.lower() == v_type_f.lower()]
        if v_stat_f != "All" and not filtered_wl.empty:
            filtered_wl = filtered_wl[filtered_wl["status"].str.upper() == v_stat_f]
        if v_q.strip() and not filtered_wl.empty:
            mask = filtered_wl.apply(lambda r: r.astype(str).str.contains(v_q.strip(), case=False, na=False).any(), axis=1)
            filtered_wl = filtered_wl[mask]

        col_left, col_right = st.columns([1.4, 1], gap="medium")
        with col_left:
            st.markdown("**Vehicle Watchlist**")
            st.dataframe(filtered_wl, use_container_width=True, height=280)
        with col_right:
            if not filtered_wl.empty:
                plates = filtered_wl["plate_number"].tolist()
                sel_plate = st.selectbox("Select Vehicle for Targeted Logs & Photos", plates, key="wl_sel_plate")
                wrow = filtered_wl[filtered_wl["plate_number"] == sel_plate].iloc[0]
                st.markdown(f"**Selected: {sel_plate} — {wrow['model'] or wrow['vehicle_type']}**")
                owner_info = db.get_person_details(plate=sel_plate)
                if owner_info:
                    st.caption(f"Linked Person: {owner_info}")
                st.caption(f"Type: {wrow['vehicle_type']} | Color: {wrow['color']} | Status: {wrow['status']}")

                # Matching Detection Logs strictly for this selected plate
                if not veh_det.empty:
                    p_logs = veh_det[veh_det["plate_number"].astype(str).str.upper() == sel_plate]
                    st.markdown("**Matching Detection Logs**")
                    if p_logs.empty:
                        st.info("No live detection logs recorded for this plate yet.")
                    else:
                        for _, lr in p_logs.head(5).iterrows():
                            st.write(f"• `{lr['timestamp']}` • {lr['location']} ({lr['camera_name']}) • `{lr['alert_type']}`")
                            cp = Path(str(lr.get("clip_path", "")))
                            if cp.is_file():
                                st.video(cp.read_bytes())

    with v_tab2:
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("**Add to Vehicle Watchlist**")
            with st.form("watchlist_form", clear_on_submit=True):
                plate = st.text_input("Plate Number*", placeholder="MH12AB1234")
                vtype = st.selectbox("Vehicle Type", ["Car", "Bike", "Bus", "Truck"])
                model = st.text_input("Model", placeholder="Hero Splendor, Maruti Alto")
                color = st.text_input("Color", placeholder="White")
                status = st.selectbox("Status", ["STOLEN", "SUSPECT"])
                notes = st.text_area("Notes", placeholder="Location, time, or details")
                if st.form_submit_button("Save Watchlist Entry", type="primary"):
                    cleaned = re.sub(r"[^A-Z0-9]", "", plate.upper())
                    if len(cleaned) < 6:
                        st.error("Please enter a valid plate number (at least 6 alphanumeric characters).")
                    else:
                        db.add_watchlist_entry(cleaned, vtype, model, color, status, notes)
                        st.success(f"Saved {cleaned} to watchlist.")
                        st.rerun()
        with col_b:
            st.markdown("**Visual Vehicle Reference Profiles (Multi-Photo)**")
            with st.form("add_vehicle_ref_form", clear_on_submit=True):
                v_plate = st.text_input("Plate Number (optional)", placeholder="MH12AB1234")
                v_type = st.selectbox("Vehicle Type", ["Car", "Bike", "Bus", "Truck"], key="vr_type")
                v_model = st.text_input("Model Name*", placeholder="Hero Splendor, Maruti Alto")
                v_color = st.text_input("Color", placeholder="Black", key="vr_col")
                v_status = st.selectbox("Status", ["Stolen", "Wanted", "Suspect", "Authorized", "Other"], key="vr_stat")
                v_notes = st.text_area("Notes", placeholder="Distinguishing marks", key="vr_notes")
                v_photos = st.file_uploader(
                    "Reference Photos (optional — improves visual matching)",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="vr_photos",
                )
                if st.form_submit_button("Save Visual Profile", type="primary"):
                    if not v_model.strip():
                        st.error("Model Name is required.")
                    else:
                        vid = db.add_vehicle(v_plate, v_type, v_model, v_color, v_status, None, v_notes)
                        if v_photos:
                            v_dir = VEHICLES_DIR / str(vid)
                            v_dir.mkdir(parents=True, exist_ok=True)
                            for idx, f in enumerate(v_photos):
                                (v_dir / f"veh_{idx}_{f.name}").write_bytes(f.getvalue())
                            db.reload_vehicle_refs()
                        st.success(f"Saved '{v_model.strip()}' ({len(v_photos) if v_photos else 0} photo(s)).")


def render_person_surveillance(db: WatchlistManager, user: dict) -> None:
    """Screen 4: Person Surveillance (Person Watchlist + Person Reference)."""
    st.subheader("Person Surveillance")
    p_tab1, p_tab2 = st.tabs(["Person Watchlist", "Person Reference"])

    with p_tab1:
        df_p = db.get_persons_df(user_id=user["id"], user_role=user["role"])
        det_df = db.get_detections_df(user_id=user["id"], user_role=user["role"])
        per_det = det_df[det_df["category"] == "person"].copy() if not det_df.empty else pd.DataFrame()

        grp = st.radio(
            "Occupation / Group Filter",
            ["All Groups", "Staff", "Security", "Visitor", "Suspect", "Wanted", "Unknown Entries"],
            horizontal=True,
            key="p_grp_filter",
        )
        p_q = st.text_input("Search by name, mobile, organization, or linked plate...", "", key="p_search")

        col_l, col_r = st.columns([1.4, 1], gap="medium")
        if grp == "Unknown Entries":
            with col_l:
                st.markdown("**Unknown Person Entries**")
                unk_df = per_det[per_det["match_status"] == "Unknown"] if (not per_det.empty and "match_status" in per_det.columns) else pd.DataFrame()
                if unk_df.empty:
                    st.info("No unknown person detections logged yet.")
                else:
                    st.dataframe(unk_df[["id", "timestamp", "location", "camera_name", "alert_type"]], use_container_width=True, height=280)
        else:
            f_p = df_p.copy()
            if grp != "All Groups" and not f_p.empty:
                f_p = f_p[f_p["category"].str.lower() == grp.lower()]
            if p_q.strip() and not f_p.empty:
                mask = f_p.apply(lambda r: r.astype(str).str.contains(p_q.strip(), case=False, na=False).any(), axis=1)
                f_p = f_p[mask]

            with col_l:
                st.markdown("**Person Watchlist Table**")
                st.dataframe(f_p, use_container_width=True, height=280)
            with col_r:
                st.markdown("**Person Details & Recent Activity**")
                if f_p.empty:
                    st.info("No matching enrolled profiles.")
                else:
                    sel_p_name = st.selectbox("Select Person to Inspect", f_p["full_name"].tolist(), key="p_inspect_name")
                    prow = f_p[f_p["full_name"] == sel_p_name].iloc[0]
                    st.markdown(f"### {prow['full_name']}")
                    st.caption(f"Category: `{prow['category']}` | Mobile: `{prow['mobile_number'] or 'N/A'}` | Org: `{prow['organization'] or 'N/A'}`")
                    st.write(f"**Address:** {prow['address'] or 'N/A'} | **Linked Plate:** {prow['linked_plate'] or 'None'}")

                    # Display enrolled reference photos from data/persons/<name>/
                    safe_dir = PERSONS_DIR / "".join(
                        c if c.isalnum() or c in ("-", "_", " ") else "_" for c in str(prow["full_name"]).strip()
                    )
                    ref_imgs = (
                        [p for p in safe_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
                        if safe_dir.exists()
                        else []
                    )
                    if ref_imgs:
                        st.caption("Enrolled Reference Photos")
                        rcols = st.columns(min(3, len(ref_imgs)))
                        for r_i, r_path in enumerate(ref_imgs[:6]):
                            with rcols[r_i % len(rcols)]:
                                st.image(str(r_path), use_container_width=True)
                    else:
                        st.caption("No reference photos enrolled yet.")

                    # Only this person's recent activity
                    if not per_det.empty:
                        my_logs = per_det[per_det["person_name"] == sel_p_name]
                        if my_logs.empty:
                            st.info("No live camera matches recorded for this person yet.")
                        else:
                            for _, lr in my_logs.head(5).iterrows():
                                st.write(f"• `{lr['timestamp']}` • {lr['location']} ({lr['camera_name']})")
                                sp = Path(str(lr.get("snapshot_path", "")))
                                if sp.is_file():
                                    st.image(str(sp), width=160)

        with st.expander("Edit Enrolled Person Profiles", expanded=False):
            if not df_p.empty:
                cats = ["Suspect", "Wanted", "Staff", "Visitor", "Security", "Other"]
                for p_idx, (_, prow) in enumerate(df_p.iterrows(), start=1):
                    with st.expander(f"Edit Person #{p_idx}: {prow['full_name']}", expanded=False):
                        with st.form(f"edit_person_{prow['id']}"):
                            ep_name = st.text_input("Full Name*", value=prow["full_name"], key=f"epname_{prow['id']}")
                            pc1, pc2, pc3 = st.columns(3)
                            ep_mob = pc1.text_input("Mobile", value=prow["mobile_number"], key=f"epm_{prow['id']}")
                            ep_org = pc2.text_input("Organization", value=prow["organization"], key=f"epo_{prow['id']}")
                            ep_cat = pc3.selectbox("Category", cats, index=cats.index(prow["category"]) if prow["category"] in cats else 0, key=f"epc_{prow['id']}")
                            pc4, pc5 = st.columns(2)
                            ep_plate = pc4.text_input("Linked Plate", value=prow["linked_plate"], key=f"epp_{prow['id']}")
                            ep_addr = pc5.text_input("Address", value=prow["address"], key=f"epa_{prow['id']}")
                            ep_notes = st.text_area("Notes", value=prow["notes"], key=f"epn_{prow['id']}")
                            if st.form_submit_button("Save Person Changes"):
                                ok_m, m_msg = validate_mobile(ep_mob)
                                if not ep_name.strip():
                                    st.error("Full Name is required.")
                                elif not ok_m:
                                    st.error(m_msg)
                                else:
                                    db.update_person_by_id(int(prow["id"]), ep_name, ep_addr, m_msg, ep_org, ep_cat, ep_plate, ep_notes, user_id=user["id"], user_role=user["role"])
                                    st.success(f"Updated Person #{p_idx} ({ep_name.strip()}).")
                                    st.rerun()

    with p_tab2:
        st.markdown("**Enroll New Person Profile**")
        with st.form("enroll_person_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            full_name = c1.text_input("Full Name*", placeholder="Sanket Sharma")
            mobile = c2.text_input("Mobile (10 digits)", placeholder="9876543210")
            org = c3.text_input("Organization", placeholder="ABC Logistics")
            c4, c5, c6 = st.columns(3)
            category = c4.selectbox("Category", ["Suspect", "Wanted", "Staff", "Security", "Visitor", "Other"])
            linked_plate = c5.text_input("Linked Plate (optional)", placeholder="MH12AB1234")
            address = c6.text_input("Address", placeholder="Pune, MH")
            notes = st.text_area("Notes", placeholder="Additional details")
            photos = st.file_uploader(
                "Face Photos (optional — improves face matching accuracy)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            if st.form_submit_button("Save Person Profile", type="primary"):
                ok_mob, mob_msg = validate_mobile(mobile)
                if not full_name.strip():
                    st.error("Full Name is required.")
                elif not ok_mob:
                    st.error(mob_msg)
                else:
                    db.upsert_person(full_name, address, mob_msg, org, category, linked_plate, notes, created_by=user["id"])
                    if photos:
                        safe_dir = PERSONS_DIR / "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in full_name.strip())
                        safe_dir.mkdir(parents=True, exist_ok=True)
                        for idx, f in enumerate(photos):
                            (safe_dir / f"face_{idx}_{f.name}").write_bytes(f.getvalue())
                        load_detector().face_recognizer.reload_faces()
                    st.success(f"Saved '{full_name.strip()}' ({len(photos) if photos else 0} photo(s)).")


def render_alert_evidence(db: WatchlistManager, user: dict) -> None:
    """Screen 5: Two-level Alert & Evidence Logs + Event Inspection."""
    st.subheader("Alert & Evidence")
    df = db.get_detections_df(user_id=user["id"], user_role=user["role"])
    if df.empty:
        st.info("No detections logged yet. Start monitoring to record events.")
        return

    df["day"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.day_name().fillna("")
    col_feed, col_detail = st.columns([1, 1.8], gap="large")

    with col_feed:
        st.markdown(f"**Alert & Evidence Logs** (`{len(df)}` records)")
        q_f = st.text_input("Search name, plate, group, location...", "", key="ev_q")
        fc1, fc2, fc3 = st.columns(3)
        locs = ["All Cameras"] + sorted([x for x in df["camera_name"].dropna().unique() if str(x).strip()])
        cam_f = fc1.selectbox("Camera", locs, key="ev_cam")
        cat_f = fc2.selectbox("Types", ["All", "person", "vehicle"], key="ev_cat")
        stat_f = fc3.selectbox("Match", ["All", "Known", "Unknown"], key="ev_stat")

        filtered = df.copy()
        if cam_f != "All Cameras":
            filtered = filtered[filtered["camera_name"] == cam_f]
        if cat_f != "All":
            filtered = filtered[filtered["category"] == cat_f]
        if stat_f != "All" and "match_status" in filtered.columns:
            filtered = filtered[filtered["match_status"] == stat_f]
        if q_f.strip():
            mask = filtered.apply(lambda r: r.astype(str).str.contains(q_f.strip(), case=False, na=False).any(), axis=1)
            filtered = filtered[mask]

        if filtered.empty:
            st.info("No matching events.")
            return

        opts = [
            f"#{r['id']} | {r['timestamp']} • {r['location']} | {r['plate_number'] or r['person_name'] or r['vehicle_description']} | {r['alert_type']}"
            for _, r in filtered.head(60).iterrows()
        ]
        sel = st.selectbox("Select Event to Inspect", opts, key="ev_inspect")
        st.download_button(
            "Download Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="surveillance_evidence.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("Role-Scoped Log Cleanup", expanded=False):
            confirm_chk = st.checkbox("Confirm permanent deletion of alert logs", key="role_del_chk")
            if st.button("Clear Allowed Alert Logs", key="role_del_btn"):
                if not confirm_chk:
                    st.warning("Check the confirmation box first.")
                else:
                    ok, cnt, msg = db.clear_alert_logs(user["id"], user["role"])
                    if ok:
                        st.success(f"{msg} Deleted {cnt} record(s).")
                        st.rerun()
                    else:
                        st.error(msg)

    with col_detail:
        sel_id = int(sel.split("|")[0].strip().lstrip("#"))
        row = filtered[filtered["id"] == sel_id].iloc[0]
        st.markdown(f"### Event Inspection: `#EV-{row['id']}`")
        st.caption(f"{row['day']}, {row['timestamp']} • {row['location']} ({row['camera_name']}) • Status: `{row['alert_type']}`")

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.markdown("**Snapshot Evidence & Face Crop**")
            snap_p = Path(str(row.get("snapshot_path", "")))
            face_p = Path(str(row.get("face_crop_path", "")))
            sc1, sc2 = st.columns([2, 1])
            with sc1:
                if snap_p.is_file():
                    st.image(str(snap_p), caption="Full Frame", use_container_width=True)
                else:
                    st.info("No snapshot saved.")
            with sc2:
                if face_p.is_file():
                    st.image(str(face_p), caption="Face Crop", use_container_width=True)
        with r1c2:
            st.markdown("**Adjustable Location Map**")
            lat_val = float(row.get("latitude") or 0.0)
            lon_val = float(row.get("longitude") or 0.0)
            if lat_val != 0.0 and lon_val != 0.0:
                zoom_lvl = st.slider("Map Zoom", 10, 18, 15, key=f"zoom_{row['id']}")
                st.map(pd.DataFrame([{"lat": lat_val, "lon": lon_val}]), zoom=zoom_lvl)
            else:
                st.info("Location coordinates not set for this camera. Edit the camera to add Latitude/Longitude.")
            if st.button("Delete This Event", key=f"del_ev_{row['id']}"):
                ok_d, msg_d = db.delete_detection_by_id(int(row["id"]), user["id"], user["role"])
                if ok_d:
                    st.session_state.pop("ev_inspect", None)
                    st.success(msg_d)
                    st.rerun()
                else:
                    st.error(msg_d)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.markdown("**Video Evidence**")
            clip_p = Path(str(row.get("clip_path", "")))
            if clip_p.is_file():
                v_bytes = clip_p.read_bytes()
                st.video(v_bytes)
                st.download_button("Export Clip (.mp4)", data=v_bytes, file_name=clip_p.name, mime="video/mp4", key=f"dl_ev_{row['id']}")
            else:
                st.info("No video clip saved for this event.")
        with r2c2:
            st.markdown("**Linked Profile, Activity & Attributes**")
            details_lines = [
                f"- **Entity:** {row['category'].title()}",
                f"- **Match Status:** {row.get('match_status', 'Unknown')}",
                f"- **Observed Activity:** {row.get('observed_activity', 'Normal Entry')} (Severity: `{row.get('severity', 'Low')}`, Duration: `{float(row.get('duration_sec') or 0.0):.1f}s`)",
                f"- **Confidence:** {float(row.get('confidence') or 0.0):.2f}",
            ]
            if row.get("upper_body_color"):
                details_lines.append(f"- **Attributes:** Upper Body `{row.get('upper_body_color')}` | Arrival: `{row.get('arrival_mode', 'On Foot')}`")
            if row.get("plate_number") or row.get("vehicle_description"):
                details_lines.append(f"- **Vehicle & Plate:** {row.get('vehicle_description') or 'N/A'} | Plate: `{row.get('plate_number') or 'Unreadable / None'}`")
            if str(row.get("person_name", "")).strip() or str(row.get("person_details", "")).strip():
                details_lines.append(f"- **Person:** {row.get('person_name') or 'Linked'} ({row.get('occupation', 'Unknown')})")
                if str(row.get("person_details", "")).strip():
                    details_lines.append(f"- **Profile:** {row.get('person_details')}")
            st.markdown("\n".join(details_lines))

            with st.form(f"review_form_{row['id']}"):
                rev_opts = ["New", "Reviewed", "Resolved"]
                cur_rev = row.get("review_status") if row.get("review_status") in rev_opts else "New"
                new_rev = st.selectbox("Review Status", rev_opts, index=rev_opts.index(cur_rev))
                new_notes = st.text_area("Investigation Notes", value=str(row.get("investigation_notes") or ""))
                if st.form_submit_button("Save Incident Review"):
                    ok, msg = db.update_detection_review(int(row["id"]), new_rev, new_notes, user["id"], user["role"])
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)


def render_cctv_review(db: WatchlistManager, user: dict) -> None:
    """Recorded CCTV Footage Scanner + YouTube-Style Hover Preview & Clickable Timeline."""
    st.subheader("CCTV Footage Review & Timeline")
    st.caption("Scan recorded .mp4 CCTV footage for persons, vehicles, plates, and jump to any timestamp.")

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    saved_mp4s = [str(p) for p in sorted(CLIPS_DIR.glob("*.mp4"), reverse=True)]
    c1, c2, c3 = st.columns([2, 1, 1])
    video_choice = c1.selectbox("Select Saved Clip", ["(Custom Local Path / Upload)"] + saved_mp4s)
    custom_path = c1.text_input("Or Enter Local .mp4 Path", "")
    uploaded_vid = c1.file_uploader("Or Upload .mp4 Recording", type=["mp4"])
    rec_date = c2.date_input("Recording Start Date", value=datetime.now().date())
    rec_time = c2.time_input("Recording Start Time", value=datetime.now().time())
    frame_step = c3.slider("Frame Step (CPU Speed)", 5, 60, 15)
    loc_name = c3.text_input("Camera Location", value="Main Gate")

    active_video_path = ""
    if uploaded_vid is not None:
        tmp_dir = DATA_DIR / "uploaded_cctv"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dest = tmp_dir / uploaded_vid.name
        dest.write_bytes(uploaded_vid.getvalue())
        active_video_path = str(dest.resolve())
    elif custom_path.strip():
        active_video_path = str(Path(custom_path.strip()).resolve())
    elif video_choice != "(Custom Local Path / Upload)":
        active_video_path = str(Path(video_choice).resolve())

    if st.button("Scan CCTV Footage", type="primary"):
        if not active_video_path or not Path(active_video_path).is_file():
            st.error("Please select or provide a valid .mp4 file first.")
        else:
            from detector import scan_cctv_video

            start_dt = datetime.combine(rec_date, rec_time)
            with st.spinner("Scanning CCTV footage on CPU..."):
                detector = load_detector()
                events = scan_cctv_video(active_video_path, detector, frame_step=frame_step, start_dt=start_dt, location_label=loc_name)
                db.clear_cctv_timeline(active_video_path, user["id"])
                for ev in events:
                    snap_p = save_snapshot(ev["annotated_frame"], f"cctv_{ev['offset_seconds']}s", location=loc_name, timestamp=ev["real_timestamp"])
                    db.add_cctv_timeline_event(
                        Path(active_video_path).name,
                        active_video_path,
                        ev["offset_seconds"],
                        ev["hhmmss"],
                        ev["real_timestamp"],
                        "CCTV Recording",
                        loc_name,
                        ev["entity_label"],
                        ev["activity"],
                        ev["attributes"],
                        ev["linked_vehicle"],
                        snap_p,
                        user["id"],
                    )
                st.success(f"Scan complete: found {len(events)} timestamped event(s).")

    if active_video_path and Path(active_video_path).is_file():
        tl_df = db.get_cctv_timeline_events(active_video_path, user["id"], user["role"])
        col_v, col_tl = st.columns([1.4, 1], gap="large")
        with col_v:
            jump_sec = int(st.session_state.get("cctv_jump_sec", 0))
            st.video(Path(active_video_path).read_bytes(), start_time=jump_sec)
            if not tl_df.empty:
                chips_html = ['<div class="cctv-timeline-bar">']
                for _, er in tl_df.iterrows():
                    img_tag = ""
                    sp = Path(str(er.get("snapshot_path", "")))
                    if sp.is_file():
                        b64 = base64.b64encode(sp.read_bytes()).decode("utf-8")
                        img_tag = f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;border-radius:4px;margin-bottom:4px;"/>'
                    chips_html.append(
                        f'<span class="cctv-chapter">{er["hhmmss"]} • {er["entity_label"]}'
                        f'<span class="cctv-tooltip">{img_tag}<strong>{er["hhmmss"]}</strong> • {er["entity_label"]}<br/>{er["activity"]} • {er["linked_vehicle"]}</span>'
                        f'</span>'
                    )
                chips_html.append("</div>")
                st.markdown("".join(chips_html), unsafe_allow_html=True)

        with col_tl:
            st.markdown("**Clickable Timeline Chapters**")
            if tl_df.empty:
                st.info("No scanned timeline events yet. Click **Scan CCTV Footage** above.")
            else:
                for _, er in tl_df.iterrows():
                    btn_lbl = f"{er['hhmmss']} • {er['entity_label']} • {er['activity']}"
                    if st.button(btn_lbl, key=f"tl_jump_{er['id']}", use_container_width=True):
                        st.session_state["cctv_jump_sec"] = int(er["offset_seconds"])
                        st.rerun()
                    st.caption(f"Real Time: {er['real_timestamp']} | {er['attributes']} | Vehicle: {er['linked_vehicle']}")


def render_help_guide() -> None:
    """Screen 6: Interactive Help & Setup Guide with Quick Connection Reference."""
    c_title, c_search = st.columns([2, 1])
    with c_title:
        st.subheader("Help & Setup Guide")
        st.caption("Step-by-step configuration, camera connection, and system troubleshooting guides")
    guide_q = c_search.text_input("Search guides, connection formats, or error codes...", "", key="help_q")

    guide_cat = st.radio(
        "Category", ["All Guides", "Camera Setup", "App Usage", "AI Engine Modes", "Troubleshooting"], horizontal=True
    )

    col_main, col_ref = st.columns([2, 1], gap="large")
    guides = [
        ("Camera Setup", "1. Connect USB Webcams (Built-In & External)", "USB Camera • Index 0, 1, 2",
         "1. Plug camera into any USB port and open **Cameras**.<br>2. Click <b>Scan Connected USB Cameras (0–5)</b>.<br>3. Enter <code>0</code> for built-in webcam or <code>1</code> / <code>2</code> for external USB cameras."),
        ("Camera Setup", "2. Connect Smartphone via IP Webcam (Wi-Fi / USB Tethering)", "Mobile • Wireless / Wired",
         "<b>Wi-Fi/Hotspot:</b> Connect phone and laptop to the same network, start IP Webcam, enter <code>http://&lt;phone-ip&gt;:8080/video</code>.<br><b>USB Tethering:</b> Enable USB Tethering + IP Webcam, enter <code>http://192.168.42.129:8080/video</code>."),
        ("Camera Setup", "3. Connect RTSP CCTV Cameras & NVR Channels", "RTSP • PoE / IP CCTV",
         "Use <code>rtsp://username:password@&lt;ip&gt;:554/stream1</code> (Hikvision/Dahua/CP Plus/Tapo).<br><i>Tip: CPU smooth rakhne ke liye NVR ka sub-stream (640x480) use karein.</i>"),
        ("AI Engine Modes", "4. Configure AI Engine Modes", "AI Engine • Local / API",
         "<b>Free Unlimited Local:</b> 100% offline YOLO + PaddleOCR + YuNet/SFace.<br><b>Strong AI Model:</b> Calls Vision API once per tracked vehicle (5s cooldown) and auto-falls back to Local on quota limits."),
        ("App Usage", "5. Multi-Photo Enrollment & Cross-Linking", "Profiles • Persons & Vehicles",
         "Reference photos are optional when saving profiles. Uploading front/side/rear photos improves visual matching when plates are hidden."),
        ("Troubleshooting", "6. Troubleshooting & Connection Fixes", "Troubleshooting • Diagnostics",
         "• Verify port <code>:8080</code> and <code>/video</code> path.<br>• Ensure phone & PC are on the same Wi-Fi/hotspot.<br>• Use <b>Run Disk Cleanup Now</b> in the sidebar if C: free space drops below 2 GB."),
    ]
    with col_main:
        for cat, title, tag, body in guides:
            if (guide_cat == "All Guides" or guide_cat == cat) and (
                not guide_q.strip() or guide_q.lower() in title.lower() or guide_q.lower() in body.lower()
            ):
                st.markdown(
                    f'<details class="guide-card"><summary><span>{title}</span><span class="guide-tag">{tag}</span></summary>'
                    f'<div style="padding-top:10px;font-size:0.9rem;line-height:1.5;">{body}</div></details>',
                    unsafe_allow_html=True,
                )
    with col_ref:
        with st.container(border=True):
            st.markdown("**Quick Connection Reference**")
            st.caption("Hikvision RTSP")
            st.code("rtsp://admin:pass@<ip>:554/Streaming/Channels/101")
            st.caption("Dahua RTSP")
            st.code("rtsp://admin:pass@<ip>:554/cam/realmonitor?channel=1&subtype=1")
            st.caption("IP Webcam")
            st.code("http://192.168.1.50:8080/video")
            st.caption("DroidCam (USB)")
            st.code("http://127.0.0.1:4747/video")
            st.markdown("**Best Practices for 4+ Cameras**")
            st.markdown("- Set sub-stream to `640x480` for smooth CPU tracking\n- Keep phone & laptop on the same Wi-Fi subnet")
            st.divider()
            st.markdown("**Support & Contact**")
            st.info("For help and queries, contact on [sdeeppawar@gmail.com](mailto:sdeeppawar@gmail.com)")


def main() -> None:
    st.set_page_config(page_title="Surveillance", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    db = WatchlistManager(data_dir=DATA_DIR)
    user = render_auth_gate(db)
    if user is None:
        return

    if "monitoring" not in st.session_state:
        st.session_state["monitoring"] = False
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    active_cams = db.get_cameras(active_only=True, user_id=user["id"], user_role=user["role"])
    disk = shutil.disk_usage(".")
    free_pct = int((disk.free / disk.total) * 100) if disk.total else 0
    render_topbar(user, len(active_cams), free_pct)

    cfg = render_sidebar(user)

    pages = [
        "Overview",
        "Live Monitoring",
        "Cameras",
        "Vehicle Surveillance",
        "Person Surveillance",
        "Alert & Evidence",
        "CCTV Review",
        "Help & Setup Guide",
        "Settings",
    ]
    with st.container(key="surv_nav"):
        nav_cols = st.columns(len(pages))
        for i, page_name in enumerate(pages):
            btn_type = "primary" if st.session_state["active_page"] == page_name else "secondary"
            if nav_cols[i].button(page_name, key=f"nav_{page_name}", type=btn_type, help=page_name):
                st.session_state["active_page"] = page_name
                st.rerun()

    st.divider()
    current = st.session_state["active_page"]
    try:
        if current == "Overview":
            render_overview_hub(db, user)
        elif current == "Live Monitoring":
            render_live_monitoring(db, cfg, user)
        elif current == "Cameras":
            render_cameras_page(db, user)
        elif current == "Vehicle Surveillance":
            render_vehicle_surveillance(db, user)
        elif current == "Person Surveillance":
            render_person_surveillance(db, user)
        elif current == "Alert & Evidence":
            render_alert_evidence(db, user)
        elif current == "CCTV Review":
            render_cctv_review(db, user)
        elif current == "Help & Setup Guide":
            render_help_guide()
        elif current == "Settings":
            render_account_settings(db, user)
    except Exception:
        st.error(
            "Something went wrong while loading this section. "
            "Please refresh the page or check your camera and database settings."
        )

    render_footer()


if __name__ == "__main__":
    main()
