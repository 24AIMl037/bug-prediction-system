import os
import io
import json
import requests
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split

# Page config
st.set_page_config(
    page_title="Bug Prediction System - Dashboard",
    page_icon="🐛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATASET_PATH = os.path.join(DATA_DIR, 'bug_dataset.csv')
BUG_MODEL_PATH = os.path.join(MODELS_DIR, 'bug_classifier.pkl')
SEVERITY_MODEL_PATH = os.path.join(MODELS_DIR, 'severity_classifier.pkl')
COMPONENT_MODEL_PATH = os.path.join(MODELS_DIR, 'component_classifier.pkl')

API_URL = "http://localhost:8000"

# ─── GLOBAL CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c20 0%, #15102a 50%, #090714 100%);
    color: #e2e8f0;
}
.glass-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.37);
    backdrop-filter: blur(8px);
    margin-bottom: 20px;
    transition: transform 0.2s, border-color 0.2s;
}
.glass-card:hover { transform: translateY(-2px); border-color: rgba(138,43,226,0.3); }
.metric-title { font-size:13px; text-transform:uppercase; letter-spacing:1.5px; color:#94a3b8; margin-bottom:6px; font-weight:600; }
.metric-value { font-size:34px; font-weight:700; background:linear-gradient(90deg,#a78bfa,#8b5cf6); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0; }
.metric-value-red { font-size:34px; font-weight:700; background:linear-gradient(90deg,#f87171,#dc2626); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0; }
.metric-value-green { font-size:34px; font-weight:700; background:linear-gradient(90deg,#34d399,#059669); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0; }
.badge { display:inline-block; padding:6px 14px; border-radius:9999px; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.5px; }
.badge-bug { background:rgba(239,68,68,.15); color:#ef4444; border:1px solid rgba(239,68,68,.3); }
.badge-feature { background:rgba(16,185,129,.15); color:#10b981; border:1px solid rgba(16,185,129,.3); }
.badge-critical { background:rgba(220,38,38,.25); color:#f87171; border:1px solid rgba(220,38,38,.5); animation:pulse 2s infinite; }
.badge-high { background:rgba(245,158,11,.15); color:#fbbf24; border:1px solid rgba(245,158,11,.3); }
.badge-medium { background:rgba(59,130,246,.15); color:#60a5fa; border:1px solid rgba(59,130,246,.3); }
.badge-low { background:rgba(107,114,128,.15); color:#9ca3af; border:1px solid rgba(107,114,128,.3); }
.alert-critical {
    background: rgba(220,38,38,0.15);
    border: 1px solid rgba(220,38,38,0.5);
    border-left: 4px solid #dc2626;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    animation: pulse 2s infinite;
}
.auth-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(139,92,246,0.3);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.45);
    backdrop-filter: blur(12px);
    margin-bottom: 16px;
}
.project-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 600;
    background: rgba(139,92,246,0.18);
    color: #c4b5fd;
    border: 1px solid rgba(139,92,246,0.35);
    margin-right: 6px;
}
.status-active { background:rgba(16,185,129,.18); color:#34d399; border:1px solid rgba(16,185,129,.35); }
.status-review { background:rgba(245,158,11,.18); color:#fbbf24; border:1px solid rgba(245,158,11,.35); }
.status-completed { background:rgba(59,130,246,.18); color:#60a5fa; border:1px solid rgba(59,130,246,.35); }
.status-archived { background:rgba(107,114,128,.18); color:#9ca3af; border:1px solid rgba(107,114,128,.35); }
@keyframes pulse { 0%{opacity:.8} 50%{opacity:1;box-shadow:0 0 10px rgba(220,38,38,.3)} 100%{opacity:.8} }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ────────────────────────────────────────────────────────────
for key, default in [
    ("auth_token", None),
    ("current_user", None),
    ("active_project_id", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def auth_headers():
    token = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {token}"} if token else {}

def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def api_login(identifier: str, password: str):
    r = requests.post(f"{API_URL}/auth/login", json={"identifier": identifier, "password": password}, timeout=5)
    return r

def api_signup(full_name: str, username: str, email: str, password: str, role: str):
    r = requests.post(
        f"{API_URL}/auth/signup",
        json={"full_name": full_name, "username": username, "email": email, "password": password, "role": role},
        timeout=5,
    )
    return r

def api_logout():
    try:
        if st.session_state.get("auth_token"):
            requests.post(f"{API_URL}/auth/logout", headers=auth_headers(), timeout=3)
    except Exception:
        pass
    st.session_state["auth_token"] = None
    st.session_state["current_user"] = None
    st.session_state["active_project_id"] = None

def fetch_projects(status_filter: str = "All"):
    try:
        params = {"status": status_filter} if status_filter and status_filter != "All" else {}
        r = requests.get(f"{API_URL}/projects", params=params, headers=auth_headers(), timeout=4)
        if r.status_code == 200:
            return r.json().get("projects", [])
    except Exception:
        pass
    return []

def status_badge(status_val: str) -> str:
    cls_map = {
        "Active": "status-active",
        "In Review": "status-review",
        "Completed": "status-completed",
        "Archived": "status-archived",
    }
    cls = cls_map.get(status_val, "status-archived")
    return f'<span class="badge {cls}">{status_val}</span>'

@st.cache_data
def load_dataset():
    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)
    return None

@st.cache_resource
def load_models_local():
    models = {}
    for name, path in [("bug", BUG_MODEL_PATH), ("severity", SEVERITY_MODEL_PATH), ("component", COMPONENT_MODEL_PATH)]:
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

def sev_badge(sev):
    cls = {"Critical": "badge-critical", "High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(sev, "badge-low")
    icon = {"Critical": "🚨", "High": "⚠️", "Medium": "🔷", "Low": "🔘"}.get(sev, "")
    return f'<span class="badge {cls}">{icon} {sev.upper()}</span>'

def plotly_dark():
    return dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font_color='#94a3b8', title_font_color='#e2e8f0', title_font_size=16)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
api_status = check_api()
df = load_dataset()
local_models = load_models_local()

# ─── SIGN IN / SIGN UP GATE ───────────────────────────────────────────────────
if st.session_state["current_user"] is None:
    st.markdown("""
    <div style="text-align:center;margin:20px 0 10px 0;">
      <span style="font-size:52px;">🐛</span>
      <h1 style="margin:6px 0 4px 0;font-size:34px;font-weight:700;background:linear-gradient(90deg,#ec4899,#8b5cf6,#3b82f6);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Bug Prediction System v2.0</h1>
      <p style="margin:0;color:#94a3b8;font-size:14px;">Sign in to access AI Bug Triage, Project Workspaces &amp; Analytics</p>
    </div>
    """, unsafe_allow_html=True)

    _, mid_col, _ = st.columns([1.1, 2.0, 1.1])
    with mid_col:
        if not api_status:
            st.error("🔴 FastAPI Backend is OFFLINE. Start it first to sign in:")
            st.code("uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload", language="bash")
            if st.button("🔄 Retry Backend Connection", use_container_width=True):
                st.rerun()
        else:
            st.success("🟢 Backend API Connected")

        auth_tab_in, auth_tab_up = st.tabs(["🔑 Sign In", "📝 Create Account"])

        with auth_tab_in:
            with st.form("signin_form"):
                identifier = st.text_input("Username or Email", placeholder="demo@bugai.dev or admin")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                signin_submit = st.form_submit_button("🔓 Sign In to Dashboard", type="primary", use_container_width=True)

            if signin_submit:
                if not api_status:
                    st.error("Backend API must be running to sign in.")
                elif not identifier.strip() or not password:
                    st.warning("Please enter both username/email and password.")
                else:
                    try:
                        res = api_login(identifier.strip(), password)
                        if res.status_code == 200:
                            payload = res.json()
                            st.session_state["auth_token"] = payload["token"]
                            st.session_state["current_user"] = payload["user"]
                            st.rerun()
                        else:
                            st.error(res.json().get("detail", "Invalid credentials."))
                    except Exception as e:
                        st.error(f"Sign in failed: {e}")

            st.markdown("---")
            st.caption("⚡ Quick Exam Demo Accounts:")
            dc1, dc2 = st.columns(2)
            with dc1:
                if st.button("👤 Demo User (demo@bugai.dev)", use_container_width=True, disabled=not bool(api_status)):
                    try:
                        res = api_login("demo@bugai.dev", "demo123")
                        if res.status_code == 200:
                            payload = res.json()
                            st.session_state["auth_token"] = payload["token"]
                            st.session_state["current_user"] = payload["user"]
                            st.rerun()
                        else:
                            st.error(res.json().get("detail", "Demo login failed."))
                    except Exception as e:
                        st.error(f"Connection error: {e}")
            with dc2:
                if st.button("🛡️ Lead QA (admin@bugai.dev)", use_container_width=True, disabled=not bool(api_status)):
                    try:
                        res = api_login("admin@bugai.dev", "admin123")
                        if res.status_code == 200:
                            payload = res.json()
                            st.session_state["auth_token"] = payload["token"]
                            st.session_state["current_user"] = payload["user"]
                            st.rerun()
                        else:
                            st.error(res.json().get("detail", "Admin login failed."))
                    except Exception as e:
                        st.error(f"Connection error: {e}")

        with auth_tab_up:
            with st.form("signup_form"):
                su_name = st.text_input("Full Name", placeholder="e.g. Priya Sharma")
                su_user = st.text_input("Username", placeholder="e.g. priya_s")
                su_email = st.text_input("Email Address", placeholder="e.g. priya@college.edu")
                su_role = st.selectbox("Role", ["Developer", "QA Engineer", "Lead QA", "Student / Researcher", "Project Manager"])
                su_pass = st.text_input("Password", type="password", placeholder="Minimum 4 characters")
                su_confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                signup_submit = st.form_submit_button("✨ Create Account & Sign In", type="primary", use_container_width=True)

            if signup_submit:
                if not api_status:
                    st.error("Backend API must be running to create an account.")
                elif not su_name.strip() or not su_user.strip() or not su_email.strip() or not su_pass:
                    st.warning("Please fill out all required fields.")
                elif len(su_pass) < 4:
                    st.warning("Password must be at least 4 characters.")
                elif su_pass != su_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        res = api_signup(su_name.strip(), su_user.strip(), su_email.strip(), su_pass, su_role)
                        if res.status_code == 200:
                            payload = res.json()
                            st.session_state["auth_token"] = payload["token"]
                            st.session_state["current_user"] = payload["user"]
                            st.success("Account created! Loading dashboard...")
                            st.rerun()
                        else:
                            st.error(res.json().get("detail", "Could not create account."))
                    except Exception as e:
                        st.error(f"Sign up failed: {e}")

    st.stop()

# ─── LOAD PROJECTS FOR SIGNED-IN WORKSPACE ────────────────────────────────────
current_user = st.session_state["current_user"]
projects_list = fetch_projects() if api_status else []
project_id_map = {p["id"]: p for p in projects_list}
if st.session_state["active_project_id"] not in project_id_map:
    st.session_state["active_project_id"] = None

# ─── HEADER ───────────────────────────────────────────────────────────────────
active_proj_obj = project_id_map.get(st.session_state["active_project_id"])
active_proj_label = active_proj_obj["name"] if active_proj_obj else "All Projects"
st.markdown(f"""
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:20px;flex-wrap:wrap;gap:12px;">
  <div style="display:flex;align-items:center;">
    <span style="font-size:42px;margin-right:14px;">🐛</span>
    <div>
      <h1 style="margin:0;font-size:30px;font-weight:700;background:linear-gradient(90deg,#ec4899,#8b5cf6,#3b82f6);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Bug Prediction System v2.0</h1>
      <p style="margin:0;color:#94a3b8;font-size:13px;">AI-Powered Software Quality Intelligence · FastAPI + Streamlit + SQLite</p>
    </div>
  </div>
  <div>
    <span class="project-pill">🗂️ Workspace: {active_proj_label}</span>
    <span class="project-pill">👤 {current_user['full_name']} ({current_user['role']})</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div class="glass-card" style="padding:14px 16px;margin-bottom:14px;">
      <div style="font-weight:700;font-size:15px;color:#f8fafc;">👤 {current_user['full_name']}</div>
      <div style="font-size:12px;color:#94a3b8;">@{current_user['username']} · {current_user['role']}</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🚪 Sign Out", use_container_width=True):
        api_logout()
        st.rerun()

    st.markdown("---")
    st.markdown("### 🗂️ Active Project")
    proj_options = [None] + [p["id"] for p in projects_list]
    def _fmt_proj(pid):
        if pid is None:
            return "All Projects (Workspace)"
        p = project_id_map.get(pid, {})
        return f"{p.get('name', 'Project')} ({p.get('status', 'Active')})"
    current_idx = proj_options.index(st.session_state["active_project_id"]) if st.session_state["active_project_id"] in proj_options else 0
    selected_pid = st.selectbox("Select Project", options=proj_options, index=current_idx, format_func=_fmt_proj)
    if selected_pid != st.session_state["active_project_id"]:
        st.session_state["active_project_id"] = selected_pid
        st.rerun()

    if active_proj_obj:
        st.caption(f"Stack: {active_proj_obj.get('tech_stack', 'N/A')} · Bugs: {active_proj_obj.get('bug_count', 0)}")

    st.markdown("---")
    st.markdown("### ⚙️ Platform Status")
    if api_status:
        if api_status.get("status") == "healthy":
            st.success("🟢 API: ONLINE & HEALTHY")
        else:
            st.warning("🟡 API: DEGRADED (models missing)")
    else:
        st.error("🔴 API: OFFLINE")
        st.info("Start API:\n```\nuvicorn api.app:app --port 8000 --reload\n```")
    if df is not None:
        st.success(f"📊 Dataset: {len(df):,} records loaded")
    if local_models:
        st.success(f"🤖 Models: {len(local_models)}/3 loaded locally")
    st.markdown("---")
    st.markdown("### 📌 Quick Links")
    st.markdown("- [API Docs](http://localhost:8000/docs)")
    st.markdown("- [Health Check](http://localhost:8000/health)")
    st.markdown("- [Projects API](http://localhost:8000/projects)")
    st.markdown("---")
    st.markdown("**Workspace Features:**")
    st.markdown("- 🔐 User Sign In / Sign Up\n- 🗂️ Project Management Dashboard\n- 🗄️ SQLite prediction log\n- 📁 Batch CSV predictions\n- 🔗 GitHub Issues fetcher\n- 📈 Model performance metrics")

if df is None:
    st.error("⚠️ Dataset missing! Run: `python models/train_model.py`")
    st.stop()

# ─── TABS ─────────────────────────────────────────────────────────────────────
tab_proj, tab_dash, tab_perf, tab_pred, tab_batch, tab_github, tab_hist, tab_data = st.tabs([
    "🗂️ Projects",
    "📊 Analytics",
    "📈 Model Performance",
    "🔮 AI Predict",
    "📁 Batch Predict",
    "🔗 GitHub Issues",
    "📜 Prediction History",
    "📋 Dataset Explorer"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 0 — PROJECTS WORKSPACE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_proj:
    st.markdown("### 🗂️ Project Management & Bug Triage Workspace")
    st.write("Create software projects, track AI-detected bugs per project, and manage project statuses.")

    total_projects = len(projects_list)
    active_projects = sum(1 for p in projects_list if p.get("status") == "Active")
    total_proj_preds = sum(int(p.get("total_predictions", 0)) for p in projects_list)
    total_proj_bugs = sum(int(p.get("bug_count", 0)) for p in projects_list)
    total_proj_crit = sum(int(p.get("critical_count", 0)) for p in projects_list)

    pk1, pk2, pk3, pk4 = st.columns(4)
    with pk1:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Total Projects</div><div class="metric-value">{total_projects}</div></div>', unsafe_allow_html=True)
    with pk2:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Active Projects</div><div class="metric-value-green">{active_projects}</div></div>', unsafe_allow_html=True)
    with pk3:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Project Bugs Found</div><div class="metric-value-red">{total_proj_bugs} / {total_proj_preds}</div></div>', unsafe_allow_html=True)
    with pk4:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Critical Alerts</div><div class="metric-value-red">{total_proj_crit}</div></div>', unsafe_allow_html=True)

    col_new, col_list = st.columns([4, 6])

    with col_new:
        st.markdown("#### ➕ Create New Project")
        with st.form("create_project_form", clear_on_submit=True):
            p_name = st.text_input("Project Name *", placeholder="e.g. Student Exam Portal")
            p_stack = st.text_input("Tech Stack", value="Python / FastAPI / Streamlit")
            p_repo = st.text_input("Repository URL (optional)", placeholder="https://github.com/org/repo")
            p_status = st.selectbox("Initial Status", ["Active", "In Review", "Completed", "Archived"])
            p_desc = st.text_area("Description", placeholder="Short overview of modules and features...", height=100)
            create_proj_btn = st.form_submit_button("🚀 Create Project", type="primary", use_container_width=True)

        if create_proj_btn:
            if not api_status:
                st.error("API is offline.")
            elif len(p_name.strip()) < 2:
                st.warning("Project Name must be at least 2 characters.")
            else:
                try:
                    res = requests.post(
                        f"{API_URL}/projects",
                        json={
                            "name": p_name.strip(),
                            "tech_stack": p_stack.strip(),
                            "repo_url": p_repo.strip(),
                            "status": p_status,
                            "description": p_desc.strip(),
                        },
                        headers=auth_headers(),
                        timeout=5,
                    )
                    if res.status_code in (200, 201):
                        created = res.json()["project"]
                        st.session_state["active_project_id"] = created["id"]
                        st.success(f"✅ Created project **{created['name']}**!")
                        st.rerun()
                    else:
                        st.error(res.json().get("detail", "Failed to create project."))
                except Exception as e:
                    st.error(f"Request failed: {e}")

    with col_list:
        st.markdown("#### 📋 Your Projects")
        f1, f2 = st.columns([3, 2])
        with f1:
            proj_search = st.text_input("🔍 Filter projects", placeholder="Search by name or stack...")
        with f2:
            proj_status_filter = st.selectbox("Status Filter", ["All", "Active", "In Review", "Completed", "Archived"])

        filtered_projects = projects_list
        if proj_status_filter != "All":
            filtered_projects = [p for p in filtered_projects if p.get("status") == proj_status_filter]
        if proj_search.strip():
            q = proj_search.strip().lower()
            filtered_projects = [
                p for p in filtered_projects
                if q in p.get("name", "").lower()
                or q in p.get("tech_stack", "").lower()
                or q in p.get("description", "").lower()
            ]

        if not filtered_projects:
            st.info("No matching projects found. Create a new project on the left!")
        else:
            for proj in filtered_projects:
                is_selected = (st.session_state["active_project_id"] == proj["id"])
                border_style = "border:1px solid #8b5cf6;" if is_selected else ""
                repo_link = f'<a href="{proj["repo_url"]}" target="_blank" style="color:#818cf8;font-size:12px;">🔗 Repository</a>' if proj.get("repo_url") else ""
                st.markdown(f"""
                <div class="glass-card" style="padding:16px 20px;margin-bottom:12px;{border_style}">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;">
                    <div>
                      <div style="font-size:18px;font-weight:700;color:#f8fafc;">
                        {'⭐ ' if is_selected else ''}{proj['name']}
                      </div>
                      <div style="font-size:13px;color:#94a3b8;margin:4px 0 8px 0;">{proj.get('description') or 'No description provided.'}</div>
                      <span class="project-pill">🛠️ {proj.get('tech_stack') or 'General'}</span>
                      {status_badge(proj.get('status', 'Active'))}
                      &nbsp;{repo_link}
                    </div>
                    <div style="text-align:right;min-width:150px;">
                      <div style="font-size:12px;color:#94a3b8;">Reports: <strong style="color:#e2e8f0;">{proj.get('total_predictions', 0)}</strong></div>
                      <div style="font-size:12px;color:#94a3b8;">Bugs: <strong style="color:#f87171;">{proj.get('bug_count', 0)}</strong> · Critical: <strong style="color:#ef4444;">{proj.get('critical_count', 0)}</strong></div>
                      <div style="font-size:11px;color:#64748b;margin-top:4px;">Owner: {proj.get('owner_name', 'Team')}</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                ac1, ac2, ac3 = st.columns([2, 2, 1])
                with ac1:
                    btn_label = "✅ Selected Workspace" if is_selected else "📂 Open Workspace"
                    if st.button(btn_label, key=f"sel_proj_{proj['id']}", use_container_width=True, type="primary" if is_selected else "secondary"):
                        st.session_state["active_project_id"] = proj["id"]
                        st.rerun()
                with ac2:
                    statuses = ["Active", "In Review", "Completed", "Archived"]
                    cur_s = proj.get("status", "Active")
                    new_s = st.selectbox(
                        "Status",
                        statuses,
                        index=statuses.index(cur_s) if cur_s in statuses else 0,
                        key=f"stat_sel_{proj['id']}",
                        label_visibility="collapsed",
                    )
                    if new_s != cur_s:
                        try:
                            requests.patch(
                                f"{API_URL}/projects/{proj['id']}",
                                json={"status": new_s},
                                headers=auth_headers(),
                                timeout=4,
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"Update failed: {e}")
                with ac3:
                    if st.button("🗑️ Delete", key=f"del_proj_{proj['id']}", use_container_width=True):
                        try:
                            r = requests.delete(f"{API_URL}/projects/{proj['id']}", headers=auth_headers(), timeout=4)
                            if r.status_code == 200:
                                if st.session_state["active_project_id"] == proj["id"]:
                                    st.session_state["active_project_id"] = None
                                st.rerun()
                        except Exception as e:
                            st.error(f"Delete failed: {e}")

    # ── Selected Project Inspector ──
    if active_proj_obj:
        st.markdown("---")
        st.markdown(f"### 🔎 Active Project Inspector: **{active_proj_obj['name']}**")
        try:
            det_res = requests.get(f"{API_URL}/projects/{active_proj_obj['id']}", headers=auth_headers(), timeout=5)
            if det_res.status_code == 200:
                det = det_res.json()
                p_stats = det["stats"]
                p_preds = det["predictions"]

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Project Reports", p_stats["total_predictions"])
                s2.metric("Bugs Detected", p_stats["bug_count"])
                s3.metric("Critical Bugs", p_stats["critical_count"])
                s4.metric("Features / Clean", p_stats["non_bug_count"])

                if p_preds:
                    pdf = pd.DataFrame(p_preds)
                    pc1, pc2 = st.columns(2)
                    with pc1:
                        sev_c = pdf["severity"].value_counts().reset_index()
                        sev_c.columns = ["Severity", "Count"]
                        fig_ps = px.pie(
                            sev_c, values="Count", names="Severity",
                            title=f"{active_proj_obj['name']} — Severity Breakdown", hole=0.45,
                            color="Severity",
                            color_discrete_map={"Critical": "#dc2626", "High": "#fbbf24", "Medium": "#60a5fa", "Low": "#9ca3af"}
                        )
                        fig_ps.update_layout(**plotly_dark())
                        st.plotly_chart(fig_ps, use_container_width=True)
                    with pc2:
                        comp_c = pdf["component"].value_counts().reset_index()
                        comp_c.columns = ["Component", "Count"]
                        fig_pc = px.bar(
                            comp_c, x="Component", y="Count",
                            title=f"{active_proj_obj['name']} — Affected Components",
                            color="Count", color_continuous_scale="purples"
                        )
                        fig_pc.update_layout(**plotly_dark())
                        st.plotly_chart(fig_pc, use_container_width=True)

                    disp_p = pdf[["timestamp", "title", "is_bug", "severity", "component", "bug_probability", "priority"]].copy()
                    disp_p["is_bug"] = disp_p["is_bug"].map({1: "🐛 Bug", 0: "💡 Feature"})
                    disp_p["bug_probability"] = (disp_p["bug_probability"] * 100).round(1).astype(str) + "%"
                    st.dataframe(disp_p, use_container_width=True, height=240)
                else:
                    st.info("No predictions logged for this project yet. Open the **🔮 AI Predict** or **📁 Batch Predict** tab to analyze issues for this project!")
        except Exception as e:
            st.warning(f"Could not load project details: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_dash:
    total_issues = len(df)
    bug_count = int(df['is_bug'].sum())
    bug_rate = (bug_count / total_issues) * 100
    critical_count = len(df[(df['is_bug'] == 1) & (df['severity'] == 'Critical')])
    avg_comments = df[df['is_bug'] == 1]['comments_count'].mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Total Reports</div><div class="metric-value">{total_issues:,}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Bug Defect Rate</div><div class="metric-value-red">{bug_rate:.1f}%</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Critical Bugs</div><div class="metric-value-red">{critical_count}</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="glass-card"><div class="metric-title">Avg Comments / Bug</div><div class="metric-value">{avg_comments:.1f}</div></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(df, names='is_bug', title='Bug vs Feature/Noise',
                     color='is_bug', color_discrete_map={1: '#f87171', 0: '#34d399'}, hole=0.45)
        fig.update_traces(labels=['Feature/Noise', 'Bug'], textinfo='percent+label',
                          marker=dict(line=dict(color='#090714', width=2)))
        fig.update_layout(**plotly_dark())
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        comp = df[df['is_bug'] == 1]['component'].value_counts().reset_index()
        comp.columns = ['Component', 'Count']
        fig2 = px.bar(comp, y='Component', x='Count', orientation='h',
                      title='Bugs by Component', color='Count', color_continuous_scale='purples')
        fig2.update_layout(**plotly_dark(), xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        sev = df['severity'].value_counts().reset_index()
        sev.columns = ['Severity', 'Count']
        fig3 = px.pie(sev, values='Count', names='Severity', title='Severity Distribution', hole=0.5,
                      color='Severity', color_discrete_map={'Critical':'#dc2626','High':'#fbbf24','Medium':'#60a5fa','Low':'#9ca3af'})
        fig3.update_traces(textinfo='percent+label', marker=dict(line=dict(color='#090714', width=2)))
        fig3.update_layout(**plotly_dark())
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        prio = df.groupby('priority')['is_bug'].mean().reset_index()
        prio.columns = ['Priority', 'Bug Rate']
        prio['Bug Rate %'] = prio['Bug Rate'] * 100
        fig4 = px.bar(prio, x='Priority', y='Bug Rate %', title='Bug Rate by Priority',
                      color='Bug Rate %', color_continuous_scale='pinkyl')
        fig4.update_layout(**plotly_dark(), yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### 👥 Reporter Experience Analysis")
    exp_df = df.groupby(['reporter_experience', 'is_bug']).size().reset_index()
    exp_df.columns = ['Experience', 'Is Bug', 'Count']
    exp_df['Is Bug'] = exp_df['Is Bug'].map({1: 'Bug', 0: 'Feature/Noise'})
    fig5 = px.bar(exp_df, x='Experience', y='Count', color='Is Bug', barmode='group',
                  title='Issue Submissions by Reporter Experience',
                  color_discrete_map={'Bug': '#f87171', 'Feature/Noise': '#34d399'})
    fig5.update_layout(**plotly_dark(), yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'))
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    st.markdown("### 📈 ML Model Performance Metrics")
    st.write("Computed on a held-out 20% test split of the 2,000-record dataset.")

    if not local_models:
        st.error("Local models not found. Run `python models/train_model.py` first.")
    else:
        df['text_content'] = df['title'] + " " + df['description']
        _, X_test, _, y_bug_test = train_test_split(df['text_content'], df['is_bug'], test_size=0.2, random_state=42)
        _, _, _, y_sev_test = train_test_split(df['text_content'], df['severity'], test_size=0.2, random_state=42)
        _, _, _, y_comp_test = train_test_split(df['text_content'], df['component'], test_size=0.2, random_state=42)

        def perf_card(name, clf, X, y_true, label_names=None):
            y_pred = clf.predict(X)
            acc = accuracy_score(y_true, y_pred) * 100
            report = classification_report(y_true, y_pred, output_dict=True)
            cm = confusion_matrix(y_true, y_pred, labels=label_names if label_names else sorted(y_true.unique()))

            st.markdown(f"#### 🤖 {name}")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Accuracy", f"{acc:.1f}%")
            with m2:
                macro_f1 = report.get('macro avg', {}).get('f1-score', 0) * 100
                st.metric("Macro F1-Score", f"{macro_f1:.1f}%")
            with m3:
                weighted_prec = report.get('weighted avg', {}).get('precision', 0) * 100
                st.metric("Weighted Precision", f"{weighted_prec:.1f}%")

            # Confusion matrix heatmap
            labels = label_names if label_names else sorted(y_true.unique())
            fig_cm = ff.create_annotated_heatmap(
                z=cm, x=[str(l) for l in labels], y=[str(l) for l in labels],
                colorscale='Purples', showscale=True
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix — {name}",
                xaxis_title="Predicted", yaxis_title="Actual",
                **plotly_dark(), height=350
            )
            fig_cm.update_xaxes(side="bottom")
            st.plotly_chart(fig_cm, use_container_width=True)

        if "bug" in local_models:
            perf_card("Bug Classifier (Random Forest)", local_models["bug"], X_test, y_bug_test,
                      label_names=[0, 1])
            st.markdown("---")
        if "severity" in local_models:
            perf_card("Severity Predictor (Gradient Boosting)", local_models["severity"], X_test, y_sev_test,
                      label_names=['Low', 'Medium', 'High', 'Critical'])
            st.markdown("---")
        if "component" in local_models:
            perf_card("Component Predictor (Logistic Regression)", local_models["component"], X_test, y_comp_test,
                      label_names=['API', 'Auth', 'Backend', 'Core', 'Database', 'Frontend', 'UI'])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SINGLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    st.markdown("### 🔮 Real-Time AI Bug Triage Engine")
    if not api_status or api_status.get("status") != "healthy":
        st.error("🛑 API backend is OFFLINE or missing trained models.")
        st.info("Start API: `uvicorn api.app:app --port 8000 --reload`")
    else:
        col_f, col_r = st.columns([5, 4])
        with col_f:
            with st.form("predict_form"):
                st.subheader("📝 Issue Report Input")
                pred_proj_opts = [None] + [p["id"] for p in projects_list]
                pred_proj_idx = pred_proj_opts.index(st.session_state["active_project_id"]) if st.session_state["active_project_id"] in pred_proj_opts else 0
                target_proj_id = st.selectbox(
                    "Target Project",
                    options=pred_proj_opts,
                    index=pred_proj_idx,
                    format_func=lambda pid: "Unassigned / General" if pid is None else project_id_map.get(pid, {}).get("name", f"Project #{pid}"),
                )
                title_in = st.text_input("Issue Title", value="NullPointerException on user checkout confirmation click")
                desc_in = st.text_area("Description",
                    value="Steps: 1. Log in. 2. Add item to cart. 3. Click checkout. 4. Server returns 500. Logs show java.lang.NullPointerException at checkout.service.processPayment line 87.",
                    height=160)
                c1, c2 = st.columns(2)
                with c1:
                    prio_in = st.selectbox("Priority", ["P1", "P2", "P3", "P4"], index=1)
                    exp_in = st.selectbox("Reporter Experience", ["Novice", "Intermediate", "Expert"], index=2)
                with c2:
                    comments_in = st.number_input("Comments Count", 0, 50, 0)
                    attach_in = st.number_input("Attachments", 0, 10, 0)
                submitted = st.form_submit_button("🚀 Analyze with BugAI", type="primary", use_container_width=True)

        with col_r:
            if submitted:
                payload = {"title": title_in, "description": desc_in, "priority": prio_in,
                           "reporter_experience": exp_in, "comments_count": int(comments_in),
                           "attachments_count": int(attach_in), "project_id": target_proj_id}
                with st.spinner("Running AI triage models..."):
                    try:
                        res = requests.post(f"{API_URL}/predict", json=payload, headers=auth_headers(), timeout=10)
                        if res.status_code == 200:
                            d = res.json()
                            is_bug = d["is_bug"]
                            bug_prob = d["bug_probability"]
                            sev = d["severity"]
                            comp = d["component"]

                            st.markdown("#### 🎯 Prediction Results")

                            # Critical alert banner
                            if is_bug == 1 and sev == "Critical":
                                st.markdown('<div class="alert-critical">🚨 <strong>CRITICAL BUG DETECTED</strong> — Immediate developer attention required!</div>', unsafe_allow_html=True)

                            # Bug/Not Bug badge
                            if is_bug == 1:
                                st.markdown(f'<span class="badge badge-bug">🐛 Bug Detected · {bug_prob*100:.1f}%</span>', unsafe_allow_html=True)
                            else:
                                st.markdown(f'<span class="badge badge-feature">💡 Feature/Noise · {(1-bug_prob)*100:.1f}%</span>', unsafe_allow_html=True)
                            st.progress(bug_prob)

                            st.markdown("---")
                            c1, c2 = st.columns(2)
                            with c1:
                                st.markdown("**Severity:**")
                                st.markdown(sev_badge(sev), unsafe_allow_html=True)
                            with c2:
                                st.markdown("**Component:**")
                                st.markdown(f'<span class="badge" style="background:rgba(139,92,246,.15);color:#c084fc;border:1px solid rgba(139,92,246,.3);">🧩 {comp}</span>', unsafe_allow_html=True)

                            st.markdown("---")
                            comp_probs = d["component_probabilities"]
                            comp_df = pd.DataFrame(list(comp_probs.items()), columns=['Component', 'Confidence'])
                            comp_df = comp_df.sort_values('Confidence')
                            fig_cp = px.bar(comp_df, y='Component', x='Confidence', orientation='h',
                                            height=220, color='Confidence', color_continuous_scale='purples')
                            fig_cp.update_layout(**plotly_dark(), coloraxis_showscale=False,
                                                 margin=dict(l=10, r=10, t=10, b=10),
                                                 xaxis=dict(range=[0, 1], showgrid=True, gridcolor='rgba(255,255,255,0.05)'))
                            st.plotly_chart(fig_cp, use_container_width=True)
                            proj_tag = project_id_map.get(target_proj_id, {}).get("name", "Unassigned") if target_proj_id else "Unassigned"
                            st.caption(f"✅ Prediction logged to SQLite history (Project: {proj_tag})")
                        else:
                            st.error(f"API Error {res.status_code}: {res.text}")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
            else:
                st.info("Fill in the report form and click **Analyze with BugAI** to get predictions.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BATCH PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📁 Batch Bug Report Prediction")
    st.write("Upload a CSV file with multiple bug reports and get AI predictions for all of them at once.")

    batch_proj_opts = [None] + [p["id"] for p in projects_list]
    batch_proj_idx = batch_proj_opts.index(st.session_state["active_project_id"]) if st.session_state["active_project_id"] in batch_proj_opts else 0
    batch_proj_id = st.selectbox(
        "Assign Batch Results to Project",
        options=batch_proj_opts,
        index=batch_proj_idx,
        key="batch_project_select",
        format_func=lambda pid: "Unassigned / General" if pid is None else project_id_map.get(pid, {}).get("name", f"Project #{pid}"),
    )

    with st.expander("📋 Required CSV Format"):
        st.code("title,description,priority,reporter_experience\nApp crashes on login,Steps: 1. Click login 2. Crash,P1,Expert\nAdd dark mode,Feature request for dark theme,P4,Novice", language="csv")

    uploaded = st.file_uploader("Upload your CSV file (max 500 rows)", type=["csv"])
    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(batch_df)} rows")
            st.dataframe(batch_df.head(5), use_container_width=True)

            if "title" not in batch_df.columns or "description" not in batch_df.columns:
                st.error("CSV must have at least 'title' and 'description' columns.")
            else:
                if st.button("🚀 Run Batch Predictions", type="primary"):
                    if not api_status or api_status.get("status") != "healthy":
                        st.error("API is offline. Start the FastAPI server first.")
                    else:
                        reports = []
                        for _, row in batch_df.iterrows():
                            reports.append({
                                "title": str(row.get("title", "")),
                                "description": str(row.get("description", "")),
                                "priority": str(row.get("priority", "P3")),
                                "reporter_experience": str(row.get("reporter_experience", "Intermediate")),
                                "comments_count": int(row.get("comments_count", 0)),
                                "attachments_count": int(row.get("attachments_count", 0)),
                                "project_id": batch_proj_id,
                            })
                        with st.spinner(f"Running predictions for {len(reports)} reports..."):
                            try:
                                res = requests.post(f"{API_URL}/batch_predict", json=reports, headers=auth_headers(), timeout=30)
                                if res.status_code == 200:
                                    data = res.json()
                                    results_df = pd.DataFrame(data["results"])
                                    st.success(f"✅ Predictions complete for {data['total']} reports!")

                                    # Critical alerts
                                    critical_bugs = results_df[(results_df.get('is_bug', pd.Series()) == 1) &
                                                               (results_df.get('severity', pd.Series()) == 'Critical')]
                                    if len(critical_bugs) > 0:
                                        st.markdown(f'<div class="alert-critical">🚨 <strong>{len(critical_bugs)} CRITICAL BUG(S) DETECTED</strong> — Immediate action required!</div>', unsafe_allow_html=True)

                                    # Summary charts
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        bug_counts = results_df['is_bug'].map({1: 'Bug', 0: 'Feature/Noise'}).value_counts()
                                        fig_b = px.pie(values=bug_counts.values, names=bug_counts.index,
                                                       title='Batch: Bug vs Feature/Noise',
                                                       color_discrete_sequence=['#f87171', '#34d399'], hole=0.4)
                                        fig_b.update_layout(**plotly_dark())
                                        st.plotly_chart(fig_b, use_container_width=True)
                                    with col2:
                                        sev_counts = results_df['severity'].value_counts()
                                        fig_s = px.bar(x=sev_counts.index, y=sev_counts.values,
                                                       title='Batch: Severity Distribution',
                                                       color=sev_counts.values, color_continuous_scale='pinkyl',
                                                       labels={'x': 'Severity', 'y': 'Count'})
                                        fig_s.update_layout(**plotly_dark())
                                        st.plotly_chart(fig_s, use_container_width=True)

                                    # Results table
                                    st.dataframe(results_df, use_container_width=True)

                                    # Download
                                    csv_out = results_df.to_csv(index=False).encode('utf-8')
                                    st.download_button("📥 Download Predictions CSV", data=csv_out,
                                                       file_name="batch_predictions.csv", mime="text/csv")
                                else:
                                    st.error(f"API Error {res.status_code}: {res.text}")
                            except Exception as e:
                                st.error(f"Batch prediction failed: {e}")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — GITHUB ISSUES FETCHER
# ══════════════════════════════════════════════════════════════════════════════
with tab_github:
    st.markdown("### 🔗 GitHub Issues AI Triage")
    st.write("Fetch open issues from any **public** GitHub repository and run AI predictions on them.")

    col_g1, col_g2, col_g3 = st.columns([3, 3, 2])
    with col_g1:
        gh_owner = st.text_input("GitHub Owner / Org", value="microsoft", placeholder="e.g. facebook")
    with col_g2:
        gh_repo = st.text_input("Repository Name", value="vscode", placeholder="e.g. react")
    with col_g3:
        gh_limit = st.slider("Number of Issues", 5, 30, 10)

    if st.button("🔍 Fetch & Analyze GitHub Issues", type="primary"):
        if not api_status or api_status.get("status") != "healthy":
            st.error("API is offline. Start the FastAPI server first.")
        else:
            with st.spinner(f"Fetching {gh_limit} issues from github.com/{gh_owner}/{gh_repo}..."):
                try:
                    res = requests.get(f"{API_URL}/github_issues",
                                       params={"owner": gh_owner, "repo": gh_repo, "limit": gh_limit})
                    if res.status_code == 200:
                        data = res.json()
                        issues = data.get("issues", [])
                        if not issues:
                            st.warning("No open issues found (or repo has no issues).")
                        else:
                            st.success(f"✅ Fetched and analyzed {len(issues)} issues from **{data['repo']}**")

                            gh_df = pd.DataFrame(issues)

                            # Metrics
                            bug_issues = gh_df[gh_df['ai_is_bug'] == 1]
                            crit_issues = gh_df[gh_df['ai_severity'] == 'Critical']
                            g1, g2, g3 = st.columns(3)
                            with g1:
                                st.markdown(f'<div class="glass-card"><div class="metric-title">Total Fetched</div><div class="metric-value">{len(gh_df)}</div></div>', unsafe_allow_html=True)
                            with g2:
                                st.markdown(f'<div class="glass-card"><div class="metric-title">AI-Detected Bugs</div><div class="metric-value-red">{len(bug_issues)}</div></div>', unsafe_allow_html=True)
                            with g3:
                                st.markdown(f'<div class="glass-card"><div class="metric-title">Critical Severity</div><div class="metric-value-red">{len(crit_issues)}</div></div>', unsafe_allow_html=True)

                            # Critical alerts
                            if len(crit_issues) > 0:
                                st.markdown(f'<div class="alert-critical">🚨 <strong>{len(crit_issues)} CRITICAL issue(s)</strong> detected in this repository!</div>', unsafe_allow_html=True)

                            # Display issues as cards
                            for _, row in gh_df.iterrows():
                                severity = row.get("ai_severity", "Low")
                                is_bug = row.get("ai_is_bug", 0)
                                prob = row.get("ai_bug_probability", 0)
                                comp = row.get("ai_component", "Unknown")
                                labels = ", ".join(row.get("github_labels", [])) or "none"

                                col_icon = "🐛" if is_bug == 1 else "💡"
                                st.markdown(f"""
                                <div class="glass-card" style="margin-bottom:10px;padding:14px 18px;">
                                  <div style="display:flex;justify-content:space-between;align-items:center;">
                                    <div>
                                      <strong style="color:#e2e8f0;">{col_icon} #{row['github_issue_number']} — {row['title'][:80]}</strong><br>
                                      <small style="color:#94a3b8;">GitHub labels: {labels} · Created: {str(row.get('created_at',''))[:10]}</small>
                                    </div>
                                    <div style="text-align:right;min-width:160px;">
                                      {sev_badge(severity)}&nbsp;
                                      <span class="badge" style="background:rgba(139,92,246,.15);color:#c084fc;border:1px solid rgba(139,92,246,.3);">🧩 {comp}</span>
                                    </div>
                                  </div>
                                  <div style="margin-top:6px;font-size:12px;color:#64748b;">
                                    <a href="{row['github_url']}" target="_blank" style="color:#818cf8;">🔗 View on GitHub</a>
                                    &nbsp;·&nbsp; Bug probability: <strong style="color:#f87171;">{prob*100:.0f}%</strong>
                                  </div>
                                </div>
                                """, unsafe_allow_html=True)
                    elif res.status_code == 404:
                        st.error(f"Repository '{gh_owner}/{gh_repo}' not found or is private.")
                    elif res.status_code == 429:
                        st.warning("GitHub API rate limit reached. Wait 1 minute and try again.")
                    else:
                        st.error(f"API Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Request failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — PREDICTION HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_hist:
    st.markdown("### 📜 Prediction History Log")
    st.write("Every prediction made through the AI Engine or Batch Upload is automatically saved here.")

    hf1, hf2 = st.columns([2, 2])
    with hf1:
        limit_hist = st.slider("Show last N predictions", 10, 200, 50, step=10)
    with hf2:
        hist_proj_opts = [None] + [p["id"] for p in projects_list]
        hist_proj_idx = hist_proj_opts.index(st.session_state["active_project_id"]) if st.session_state["active_project_id"] in hist_proj_opts else 0
        hist_proj_filter = st.selectbox(
            "Filter by Project",
            options=hist_proj_opts,
            index=hist_proj_idx,
            key="hist_project_filter",
            format_func=lambda pid: "All Projects" if pid is None else project_id_map.get(pid, {}).get("name", f"Project #{pid}"),
        )

    if st.button("🔄 Refresh History"):
        st.cache_data.clear()

    try:
        hist_params = {"limit": limit_hist}
        if hist_proj_filter is not None:
            hist_params["project_id"] = hist_proj_filter
        hist_res = requests.get(f"{API_URL}/history", params=hist_params, headers=auth_headers(), timeout=5)
        if hist_res.status_code == 200:
            hist_data = hist_res.json()
            records = hist_data.get("records", [])
            if not records:
                st.info("No predictions logged yet. Use the AI Predict or Batch Predict tabs to generate predictions.")
            else:
                hist_df = pd.DataFrame(records)
                st.success(f"Showing {len(hist_df)} most recent predictions")

                # KPIs
                h1, h2, h3, h4 = st.columns(4)
                with h1:
                    st.metric("Total Logged", len(hist_df))
                with h2:
                    bugs = int(hist_df['is_bug'].sum())
                    st.metric("Bugs Detected", bugs)
                with h3:
                    crit = len(hist_df[hist_df['severity'] == 'Critical'])
                    st.metric("Critical Severity", crit)
                with h4:
                    avg_prob = hist_df['bug_probability'].mean()
                    st.metric("Avg Bug Probability", f"{avg_prob*100:.1f}%")

                # Charts
                hc1, hc2 = st.columns(2)
                with hc1:
                    comp_hist = hist_df['component'].value_counts().reset_index()
                    comp_hist.columns = ['Component', 'Count']
                    fig_h1 = px.bar(comp_hist, x='Component', y='Count',
                                    title='Predicted Components (History)',
                                    color='Count', color_continuous_scale='purples')
                    fig_h1.update_layout(**plotly_dark())
                    st.plotly_chart(fig_h1, use_container_width=True)
                with hc2:
                    sev_hist = hist_df['severity'].value_counts().reset_index()
                    sev_hist.columns = ['Severity', 'Count']
                    fig_h2 = px.pie(sev_hist, values='Count', names='Severity',
                                    title='Predicted Severities (History)', hole=0.4,
                                    color='Severity',
                                    color_discrete_map={'Critical':'#dc2626','High':'#fbbf24','Medium':'#60a5fa','Low':'#9ca3af'})
                    fig_h2.update_layout(**plotly_dark())
                    st.plotly_chart(fig_h2, use_container_width=True)

                # Table (formatted)
                cols_to_show = ['timestamp', 'project_name', 'title', 'is_bug', 'severity', 'component', 'bug_probability', 'priority']
                if 'project_name' not in hist_df.columns:
                    hist_df['project_name'] = 'Unassigned'
                display = hist_df[cols_to_show].copy()
                display['is_bug'] = display['is_bug'].map({1: '🐛 Bug', 0: '💡 Feature'})
                display['bug_probability'] = (display['bug_probability'] * 100).round(1).astype(str) + '%'
                st.dataframe(display, use_container_width=True, height=350)

                # Download
                csv_hist = hist_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download History CSV", data=csv_hist,
                                   file_name="prediction_history.csv", mime="text/csv")
        else:
            st.warning("Could not fetch history. Is the API running?")
    except Exception as e:
        st.warning(f"Could not connect to API history endpoint: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### 📋 Interactive Dataset Explorer")
    st.write("Browse, search, filter and export the 2,000-record synthetic bug dataset.")

    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    with col_f1:
        comp_filter = st.multiselect("Component", df['component'].unique())
    with col_f2:
        sev_filter = st.multiselect("Severity", df['severity'].unique())
    with col_f3:
        prio_filter = st.multiselect("Priority", df['priority'].unique())
    with col_f4:
        label_filter = st.selectbox("Type", ["All Reports", "Bugs Only", "Features/Noise Only"])

    search_q = st.text_input("🔍 Search title or description", placeholder="e.g. crash, checkout, css")

    fdf = df.copy()
    if comp_filter:
        fdf = fdf[fdf['component'].isin(comp_filter)]
    if sev_filter:
        fdf = fdf[fdf['severity'].isin(sev_filter)]
    if prio_filter:
        fdf = fdf[fdf['priority'].isin(prio_filter)]
    if label_filter == "Bugs Only":
        fdf = fdf[fdf['is_bug'] == 1]
    elif label_filter == "Features/Noise Only":
        fdf = fdf[fdf['is_bug'] == 0]
    if search_q:
        q = search_q.lower()
        fdf = fdf[fdf['title'].str.lower().str.contains(q) | fdf['description'].str.lower().str.contains(q)]

    st.markdown(f"**Showing {len(fdf):,} of {len(df):,} records**")
    disp = fdf.copy()
    disp['is_bug'] = disp['is_bug'].map({1: '🐛 Bug', 0: '💡 Feature/Noise'})
    st.dataframe(disp[['title', 'component', 'severity', 'priority', 'reporter_experience',
                         'comments_count', 'attachments_count', 'is_bug']],
                 use_container_width=True, height=420)

    csv_out = fdf.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Filtered Dataset", data=csv_out,
                       file_name="filtered_bug_reports.csv", mime="text/csv")
