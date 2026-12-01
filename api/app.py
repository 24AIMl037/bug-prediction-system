import os
import hmac
import hashlib
import secrets
import sqlite3
import joblib
import pandas as pd
import numpy as np
import requests as http_requests
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, status, Query, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

# Define directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Paths
BUG_MODEL_PATH = os.path.join(MODELS_DIR, 'bug_classifier.pkl')
SEVERITY_MODEL_PATH = os.path.join(MODELS_DIR, 'severity_classifier.pkl')
COMPONENT_MODEL_PATH = os.path.join(MODELS_DIR, 'component_classifier.pkl')
DATASET_PATH = os.path.join(DATA_DIR, 'bug_dataset.csv')
DB_PATH = os.path.join(DATA_DIR, 'predictions_log.db')

app = FastAPI(
    title="Bug Prediction System - AI REST API",
    description="Software Quality Intelligence Platform API for automatic bug triage, severity assessment, and component mapping.",
    version="2.0.0"
)

# Allow CORS for dashboard
app.add_middleware(
    CORSMiddleware,
    
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model references
models = {
    "bug_classifier": None,
    "severity_classifier": None,
    "component_classifier": None
}

# ---------------------------------------------------------
# Security & Auth Helpers
# ---------------------------------------------------------
def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a password with a per-user random salt using PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salted PBKDF2 hash."""
    try:
        salt, _ = stored_hash.split("$", 1)
        expected = hash_password(password, salt)
        return hmac.compare_digest(expected, stored_hash)
    except Exception:
        return False

def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def create_session(conn: sqlite3.Connection, user_id: int) -> str:
    """Create and persist a bearer session token for the given user."""
    token = secrets.token_urlsafe(32)
    now = datetime.now()
    expires = now + timedelta(days=7)
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (token, user_id, now.strftime("%Y-%m-%d %H:%M:%S"), expires.strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    return token

def _user_from_token(authorization: Optional[str]) -> Optional[dict]:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else authorization.strip()
    if not token:
        return None
    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT u.id, u.full_name, u.username, u.email, u.role, u.created_at, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,)
        ).fetchone()
        if not row:
            return None
        if datetime.strptime(row["expires_at"], "%Y-%m-%d %H:%M:%S") < datetime.now():
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
            return None
        return {
            "id": row["id"],
            "full_name": row["full_name"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
            "token": token,
        }
    finally:
        conn.close()

def get_current_user(authorization: Optional[str] = Header(default=None)) -> dict:
    user = _user_from_token(authorization)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session token. Please sign in.")
    return user

def get_optional_user(authorization: Optional[str] = Header(default=None)) -> Optional[dict]:
    return _user_from_token(authorization)

# ---------------------------------------------------------
# Database Setup & Seed Data
# ---------------------------------------------------------
def init_db():
    """Initialize SQLite database for predictions, users, sessions, and projects."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Engineer',
            created_at TEXT NOT NULL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            tech_stack TEXT DEFAULT 'Python / FastAPI',
            repo_url TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Active',
            owner_id INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY (owner_id) REFERENCES users (id)
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            title TEXT,
            description TEXT,
            priority TEXT,
            reporter_experience TEXT,
            is_bug INTEGER,
            bug_probability REAL,
            severity TEXT,
            component TEXT,
            project_id INTEGER,
            user_id INTEGER
        )
    ''')

    # Migrate existing predictions table if needed
    existing_cols = {row["name"] for row in c.execute("PRAGMA table_info(predictions)").fetchall()}
    if "project_id" not in existing_cols:
        c.execute("ALTER TABLE predictions ADD COLUMN project_id INTEGER")
    if "user_id" not in existing_cols:
        c.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Seed demo accounts if empty
    user_count = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        c.execute(
            "INSERT INTO users (full_name, username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("Alex Rivera", "admin", "admin@bugai.dev", hash_password("admin123"), "Lead QA", now_str)
        )
        c.execute(
            "INSERT INTO users (full_name, username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("Demo Student", "demo", "demo@bugai.dev", hash_password("demo123"), "Developer", now_str)
        )

    # Seed starter projects if empty
    proj_count = c.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    if proj_count == 0:
        first_user = c.execute("SELECT id FROM users ORDER BY id ASC LIMIT 1").fetchone()
        owner_id = first_user["id"] if first_user else 1
        starter_projects = [
            (
                "E-Commerce Checkout API",
                "Payment gateway, cart validation, and order confirmation microservices.",
                "Python / FastAPI / PostgreSQL",
                "https://github.com/org/checkout-api",
                "Active",
                owner_id,
                now_str,
            ),
            (
                "Auth & SSO Portal",
                "OAuth2 login flows, JWT refresh tokens, and role-based access control.",
                "React / Node.js / Redis",
                "https://github.com/org/auth-sso-portal",
                "Active",
                owner_id,
                now_str,
            ),
            (
                "Analytics Dashboard UI",
                "Real-time telemetry charts, CSV export, and responsive frontend layout.",
                "Streamlit / Plotly / SQLite",
                "https://github.com/org/analytics-ui",
                "In Review",
                owner_id,
                now_str,
            ),
        ]
        c.executemany(
            "INSERT INTO projects (name, description, tech_stack, repo_url, status, owner_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            starter_projects,
        )

    # Seed a few sample records if predictions table is completely empty
    pred_count = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    proj_rows = c.execute("SELECT id FROM projects ORDER BY id ASC LIMIT 3").fetchall()
    if pred_count == 0 and proj_rows:
        p1 = proj_rows[0]["id"]
        p2 = proj_rows[1]["id"] if len(proj_rows) > 1 else p1
        p3 = proj_rows[2]["id"] if len(proj_rows) > 2 else p1
        sample_preds = [
            (now_str, "NullPointerException in payment callback", "500 error when checkout submits empty billing address", "P1", "Expert", 1, 0.94, "Critical", "API", p1, 1),
            (now_str, "OAuth token expires early on Safari", "Session drops after 5 minutes on iOS Safari", "P2", "Intermediate", 1, 0.87, "High", "Auth", p2, 1),
            (now_str, "Add dark mode toggle to header", "Feature request for user theme preference", "P4", "Novice", 0, 0.14, "Low", "UI", p3, 1),
        ]
        c.executemany(
            """
            INSERT INTO predictions
            (timestamp, title, description, priority, reporter_experience, is_bug, bug_probability, severity, component, project_id, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            sample_preds,
        )

    conn.commit()
    conn.close()

def log_prediction(title, description, priority, reporter_experience, is_bug, bug_prob, severity, component, project_id=None, user_id=None):
    """Log a single prediction to the SQLite database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions
            (timestamp, title, description, priority, reporter_experience, is_bug, bug_probability, severity, component, project_id, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            title[:200],
            description[:500],
            priority,
            reporter_experience,
            is_bug,
            bug_prob,
            severity,
            component,
            project_id,
            user_id
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: Could not log prediction: {e}")

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
def load_models():
    """Attempt to load the pre-trained model pipelines."""
    try:
        if os.path.exists(BUG_MODEL_PATH):
            models["bug_classifier"] = joblib.load(BUG_MODEL_PATH)
        if os.path.exists(SEVERITY_MODEL_PATH):
            models["severity_classifier"] = joblib.load(SEVERITY_MODEL_PATH)
        if os.path.exists(COMPONENT_MODEL_PATH):
            models["component_classifier"] = joblib.load(COMPONENT_MODEL_PATH)
    except Exception as e:
        print(f"Error loading models: {e}")

@app.on_event("startup")
def startup_event():
    init_db()
    load_models()

# ---------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------
class SignUpRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100, example="Alex Rivera")
    username: str = Field(..., min_length=3, max_length=40, example="alex_r")
    email: str = Field(..., min_length=5, max_length=120, example="alex@bugai.dev")
    password: str = Field(..., min_length=4, max_length=128, example="secret123")
    role: str = Field(default="Engineer", example="QA Engineer")

class LoginRequest(BaseModel):
    identifier: str = Field(..., example="demo@bugai.dev", description="Username or email address")
    password: str = Field(..., example="demo123")

class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, example="Student Portal v2")
    description: str = Field(default="", max_length=500, example="Main student portal backend and UI")
    tech_stack: str = Field(default="Python / FastAPI", max_length=120, example="Python / Streamlit")
    repo_url: str = Field(default="", max_length=250, example="https://github.com/org/portal")
    status: str = Field(default="Active", example="Active")

class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    tech_stack: Optional[str] = Field(default=None, max_length=120)
    repo_url: Optional[str] = Field(default=None, max_length=250)
    status: Optional[str] = Field(default=None)

class PredictionRequest(BaseModel):
    title: str = Field(..., example="App crashes on login screen")
    description: str = Field(..., example="Steps: 1. Click login. 2. NullPointerException appears.")
    priority: str = Field(default="P3", example="P2")
    reporter_experience: str = Field(default="Intermediate", example="Expert")
    comments_count: int = Field(default=0, example=2)
    attachments_count: int = Field(default=0, example=1)
    project_id: Optional[int] = Field(default=None, example=1)

class PredictionResponse(BaseModel):
    is_bug: int
    bug_probability: float
    severity: str
    severity_probabilities: dict
    component: str
    component_probabilities: dict

class BatchPredictionResponse(BaseModel):
    total: int
    results: List[dict]

# ---------------------------------------------------------
# Helper: Run Prediction Pipeline
# ---------------------------------------------------------
def run_prediction(title: str, description: str):
    text_payload = f"{title} {description}"
    bug_clf = models["bug_classifier"]
    severity_clf = models["severity_classifier"]
    component_clf = models["component_classifier"]

    is_bug = int(bug_clf.predict([text_payload])[0])
    bug_prob = float(bug_clf.predict_proba([text_payload])[0][1])
    severity_pred = str(severity_clf.predict([text_payload])[0])
    severity_probs = {str(c): float(p) for c, p in zip(severity_clf.classes_, severity_clf.predict_proba([text_payload])[0])}
    component_pred = str(component_clf.predict([text_payload])[0])
    component_probs = {str(c): float(p) for c, p in zip(component_clf.classes_, component_clf.predict_proba([text_payload])[0])}

    return is_bug, bug_prob, severity_pred, severity_probs, component_pred, component_probs

# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/", tags=["General"])
def index():
    return {
        "message": "Welcome to the Bug Prediction System API v2.0",
        "version": "2.0.0",
        "documentation": "/docs",
        "endpoints": [
            "/health", "/auth/signup", "/auth/login", "/auth/me", "/auth/logout",
            "/projects", "/predict", "/batch_predict", "/stats", "/history", "/github_issues"
        ]
    }

# ---------------------------------------------------------
# Authentication Endpoints
# ---------------------------------------------------------
@app.post("/auth/signup", tags=["Authentication"])
def signup(req: SignUpRequest):
    """Register a new user account and return an active session token."""
    conn = get_db_connection()
    try:
        username = req.username.strip().lower()
        email = req.email.strip().lower()
        existing = conn.execute(
            "SELECT id FROM users WHERE lower(username) = ? OR lower(email) = ?",
            (username, email)
        ).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="Username or email is already registered.")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur = conn.execute(
            "INSERT INTO users (full_name, username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (req.full_name.strip(), username, email, hash_password(req.password), req.role.strip() or "Engineer", now_str)
        )
        user_id = cur.lastrowid
        token = create_session(conn, user_id)
        return {
            "token": token,
            "user": {
                "id": user_id,
                "full_name": req.full_name.strip(),
                "username": username,
                "email": email,
                "role": req.role.strip() or "Engineer",
                "created_at": now_str,
            }
        }
    finally:
        conn.close()

@app.post("/auth/login", tags=["Authentication"])
def login(req: LoginRequest):
    """Authenticate by username or email and return a bearer token."""
    conn = get_db_connection()
    try:
        ident = req.identifier.strip().lower()
        row = conn.execute(
            "SELECT * FROM users WHERE lower(username) = ? OR lower(email) = ?",
            (ident, ident)
        ).fetchone()
        if not row or not verify_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid username/email or password.")
        token = create_session(conn, row["id"])
        return {
            "token": token,
            "user": {
                "id": row["id"],
                "full_name": row["full_name"],
                "username": row["username"],
                "email": row["email"],
                "role": row["role"],
                "created_at": row["created_at"],
            }
        }
    finally:
        conn.close()

@app.get("/auth/me", tags=["Authentication"])
def get_me(current_user: dict = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return {"user": {k: v for k, v in current_user.items() if k != "token"}}

@app.post("/auth/logout", tags=["Authentication"])
def logout(current_user: dict = Depends(get_current_user)):
    """Invalidate the current bearer session token."""
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM sessions WHERE token = ?", (current_user["token"],))
        conn.commit()
        return {"message": "Signed out successfully."}
    finally:
        conn.close()

# ---------------------------------------------------------
# Project Management Endpoints
# ---------------------------------------------------------
@app.get("/projects", tags=["Projects"])
def list_projects(status_filter: Optional[str] = Query(default=None, alias="status")):
    """List all projects with aggregated bug prediction counts."""
    conn = get_db_connection()
    try:
        query = """
            SELECT
                p.id, p.name, p.description, p.tech_stack, p.repo_url, p.status, p.owner_id, p.created_at,
                COALESCE(u.full_name, 'Team') AS owner_name,
                COUNT(pr.id) AS total_predictions,
                COALESCE(SUM(CASE WHEN pr.is_bug = 1 THEN 1 ELSE 0 END), 0) AS bug_count,
                COALESCE(SUM(CASE WHEN pr.is_bug = 1 AND pr.severity = 'Critical' THEN 1 ELSE 0 END), 0) AS critical_count
            FROM projects p
            LEFT JOIN users u ON u.id = p.owner_id
            LEFT JOIN predictions pr ON pr.project_id = p.id
        """
        params = []
        if status_filter and status_filter != "All":
            query += " WHERE p.status = ?"
            params.append(status_filter)
        query += " GROUP BY p.id ORDER BY p.id DESC"
        rows = conn.execute(query, params).fetchall()
        return {"projects": [dict(r) for r in rows], "total": len(rows)}
    finally:
        conn.close()

@app.post("/projects", status_code=201, tags=["Projects"])
def create_project(req: ProjectCreateRequest, current_user: Optional[dict] = Depends(get_optional_user)):
    """Create a new project workspace for organizing bug predictions."""
    conn = get_db_connection()
    try:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        owner_id = current_user["id"] if current_user else None
        cur = conn.execute(
            "INSERT INTO projects (name, description, tech_stack, repo_url, status, owner_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (req.name.strip(), req.description.strip(), req.tech_stack.strip(), req.repo_url.strip(), req.status.strip() or "Active", owner_id, now_str)
        )
        conn.commit()
        proj_id = cur.lastrowid
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (proj_id,)).fetchone()
        return {"project": dict(row)}
    finally:
        conn.close()

@app.get("/projects/{project_id}", tags=["Projects"])
def get_project_detail(project_id: int):
    """Fetch a single project with its prediction stats and recent reports."""
    conn = get_db_connection()
    try:
        proj = conn.execute(
            """
            SELECT p.*, COALESCE(u.full_name, 'Team') AS owner_name
            FROM projects p
            LEFT JOIN users u ON u.id = p.owner_id
            WHERE p.id = ?
            """,
            (project_id,)
        ).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found.")
        preds = conn.execute(
            "SELECT * FROM predictions WHERE project_id = ? ORDER BY id DESC LIMIT 100",
            (project_id,)
        ).fetchall()
        pred_list = [dict(r) for r in preds]
        bug_count = sum(1 for p in pred_list if p.get("is_bug") == 1)
        critical_count = sum(1 for p in pred_list if p.get("is_bug") == 1 and p.get("severity") == "Critical")
        return {
            "project": dict(proj),
            "stats": {
                "total_predictions": len(pred_list),
                "bug_count": bug_count,
                "critical_count": critical_count,
                "non_bug_count": len(pred_list) - bug_count,
            },
            "predictions": pred_list
        }
    finally:
        conn.close()

@app.patch("/projects/{project_id}", tags=["Projects"])
def update_project(project_id: int, req: ProjectUpdateRequest):
    """Update a project's metadata or status."""
    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Project not found.")
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        if not updates:
            return {"project": dict(existing)}
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = [v.strip() if isinstance(v, str) else v for v in updates.values()] + [project_id]
        conn.execute(f"UPDATE projects SET {set_clause} WHERE id = ?", values)
        conn.commit()
        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return {"project": dict(updated)}
    finally:
        conn.close()

@app.delete("/projects/{project_id}", tags=["Projects"])
def delete_project(project_id: int):
    """Delete a project and unlink any associated predictions."""
    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Project not found.")
        conn.execute("UPDATE predictions SET project_id = NULL WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        conn.commit()
        return {"message": f"Project {project_id} deleted."}
    finally:
        conn.close()

@app.get("/health", tags=["General"])
def health():
    if None in models.values():
        load_models()
    status_info = {}
    all_loaded = True
    for name, model in models.items():
        loaded = model is not None
        status_info[name] = "Loaded" if loaded else "Missing (Run models/train_model.py)"
        if not loaded:
            all_loaded = False
    dataset_exists = os.path.exists(DATASET_PATH)
    db_exists = os.path.exists(DB_PATH)
    return {
        "status": "healthy" if all_loaded and dataset_exists else "degraded",
        "models": status_info,
        "dataset_exists": dataset_exists,
        "prediction_log_db": db_exists
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict(request: PredictionRequest, current_user: Optional[dict] = Depends(get_optional_user)):
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded. Run models/train_model.py first.")
    try:
        is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(
            request.title, request.description
        )
        # Log to SQLite
        log_prediction(
            request.title, request.description, request.priority,
            request.reporter_experience, is_bug, bug_prob, severity, component,
            project_id=request.project_id,
            user_id=current_user["id"] if current_user else None,
        )
        return PredictionResponse(
            is_bug=is_bug, bug_probability=bug_prob,
            severity=severity, severity_probabilities=severity_probs,
            component=component, component_probabilities=component_probs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Predictions"])
def batch_predict(requests_list: List[PredictionRequest], current_user: Optional[dict] = Depends(get_optional_user)):
    """Predict for a list of bug reports at once."""
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded. Run models/train_model.py first.")
    if len(requests_list) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 reports per batch request.")
    results = []
    uid = current_user["id"] if current_user else None
    for req in requests_list:
        try:
            is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(
                req.title, req.description
            )
            log_prediction(req.title, req.description, req.priority, req.reporter_experience,
                           is_bug, bug_prob, severity, component, project_id=req.project_id, user_id=uid)
            results.append({
                "title": req.title,
                "is_bug": is_bug,
                "bug_probability": round(bug_prob, 3),
                "severity": severity,
                "component": component,
                "priority": req.priority,
                "project_id": req.project_id
            })
        except Exception as e:
            results.append({"title": req.title, "error": str(e)})
    return BatchPredictionResponse(total=len(results), results=results)

@app.get("/history", tags=["Analytics"])
def get_history(
    limit: int = Query(default=50, le=500, description="Number of recent predictions to return"),
    project_id: Optional[int] = Query(default=None, description="Optional project ID filter")
):
    """Return recent predictions from the SQLite log."""
    if not os.path.exists(DB_PATH):
        return {"records": [], "total": 0}
    try:
        conn = get_db_connection()
        query = """
            SELECT pr.*, COALESCE(p.name, 'Unassigned') AS project_name
            FROM predictions pr
            LEFT JOIN projects p ON p.id = pr.project_id
        """
        params = []
        if project_id is not None:
            query += " WHERE pr.project_id = ?"
            params.append(project_id)
        query += " ORDER BY pr.id DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        conn.close()
        records = [dict(r) for r in rows]
        return {"records": records, "total": len(records)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB read error: {str(e)}")

@app.get("/github_issues", tags=["Integrations"])
def fetch_github_issues(
    owner: str = Query(..., example="microsoft"),
    repo: str = Query(..., example="vscode"),
    limit: int = Query(default=10, le=30)
):
    """
    Fetch open issues from a public GitHub repository and run AI predictions on them.
    """
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded.")
    try:
        github_url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        params = {"state": "open", "per_page": limit, "sort": "created"}
        headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "BugPredictionSystem/2.0"}
        response = http_requests.get(github_url, params=params, headers=headers, timeout=10)

        if response.status_code == 404:
            raise HTTPException(status_code=404, detail=f"GitHub repo '{owner}/{repo}' not found or is private.")
        if response.status_code == 403:
            raise HTTPException(status_code=429, detail="GitHub API rate limit exceeded. Try again in a minute.")
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail="GitHub API error.")

        issues = response.json()
        # Filter out pull requests (GitHub includes PRs in issues endpoint)
        issues = [i for i in issues if "pull_request" not in i]

        results = []
        for issue in issues[:limit]:
            title = issue.get("title", "")
            body = issue.get("body", "") or ""
            is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(title, body)
            results.append({
                "github_issue_number": issue.get("number"),
                "github_url": issue.get("html_url"),
                "title": title,
                "github_labels": [l["name"] for l in issue.get("labels", [])],
                "created_at": issue.get("created_at"),
                "ai_is_bug": is_bug,
                "ai_bug_probability": round(bug_prob, 3),
                "ai_severity": severity,
                "ai_component": component
            })
        return {"repo": f"{owner}/{repo}", "total_fetched": len(results), "issues": results}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching GitHub issues: {str(e)}")

@app.get("/stats", tags=["Analytics"])
def get_stats():
    if not os.path.exists(DATASET_PATH):
        raise HTTPException(status_code=404, detail="Dataset CSV not found. Train models first.")
    try:
        df = pd.read_csv(DATASET_PATH)
        total_reports = len(df)
        bug_count = int(df['is_bug'].sum())
        non_bug_count = total_reports - bug_count
        bug_rate = float(bug_count / total_reports) if total_reports > 0 else 0.0
        component_dist = df['component'].value_counts().to_dict()
        severity_dist = df['severity'].value_counts().to_dict()
        priority_dist = df['priority'].value_counts().to_dict()
        experience_dist = df['reporter_experience'].value_counts().to_dict()
        bug_metrics = df.groupby('is_bug')[['comments_count', 'attachments_count']].mean().to_dict()
        formatted_metrics = {
            "average_comments": {
                "non_bugs": float(bug_metrics["comments_count"].get(0, 0.0)),
                "bugs": float(bug_metrics["comments_count"].get(1, 0.0))
            },
            "average_attachments": {
                "non_bugs": float(bug_metrics["attachments_count"].get(0, 0.0)),
                "bugs": float(bug_metrics["attachments_count"].get(1, 0.0))
            }
        }
        priority_bug_rate = {}
        for p in df['priority'].unique():
            sub = df[df['priority'] == p]
            priority_bug_rate[p] = float(sub['is_bug'].mean())
        return {
            "total_reports": total_reports,
            "bug_count": bug_count,
            "non_bug_count": non_bug_count,
            "bug_rate": bug_rate,
            "distributions": {
                "component": component_dist,
                "severity": severity_dist,
                "priority": priority_dist,
                "reporter_experience": experience_dist
            },
            "metrics": formatted_metrics,
            "priority_bug_rate": priority_bug_rate
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats error: {str(e)}")
