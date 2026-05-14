from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import os
import pickle
import threading
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
 
app = Flask(__name__)
# IMPORTANT: For production, set SECRET_KEY as an environment variable and do NOT provide a default fallback here.
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(24) # Fallback to random for simple dev, but env var is preferred
app.config["SESSION_PERMANENT"] = False

# Global variable to cache the model in memory
_cached_model = None
_model_lock = threading.Lock()

# database setup
 
def get_db():
    """Connect to the SQLite database."""
    conn = sqlite3.connect("phishing_detector.db")
    conn.row_factory = sqlite3.Row  # Lets us access columns by name
    return conn
 
 
def init_db():
    """Create tables if they don't exist, and add default admin/user accounts."""
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    UNIQUE NOT NULL,
            password TEXT    NOT NULL,
            role     TEXT    NOT NULL DEFAULT 'user'
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            email_text  TEXT    NOT NULL,
            result      TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            scanned_at  TEXT    NOT NULL
        )
    """)

    c.execute("SELECT * FROM users WHERE username = 'admin'")
    if not c.fetchone():
        hashed_pw = generate_password_hash("admin123")
        c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                  ("admin", hashed_pw, "admin"))
 
    c.execute("SELECT * FROM users WHERE username = 'user1'")
    if not c.fetchone():
        hashed_pw = generate_password_hash("user123")
        c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                  ("user1", hashed_pw, "user"))
 
    conn.commit()
    conn.close()
 
 
# model helper
 
def load_model():
    """Load the trained ML model from disk once and cache it."""
    global _cached_model
    model_path = "model/phishing_model.pkl"
    with _model_lock:
        if _cached_model is None and os.path.exists(model_path):
            with open(model_path, "rb") as f:
                _cached_model = pickle.load(f)
    return _cached_model
 
 
def predict_email(email_text):
    """
    Run the email through the ML model.
    Returns: (label, confidence_percent)
    """
    model_data = load_model()
    if model_data is None:
        return "Model Not Trained", 0.0
 
    vectorizer = model_data["vectorizer"]
    clf        = model_data["model"]
 
    # Transform the raw email text into numbers the model understands
    features  = vectorizer.transform([email_text])
    prediction = clf.predict(features)[0]
    proba      = clf.predict_proba(features)[0]
    confidence = round(max(proba) * 100, 2)
 
    label = "Phishing" if prediction == 1 else "Safe"
    return label, confidence
 
 
# http main endpoints
 
@app.route("/")
def index():
    return render_template("index.html")
 
 
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()
 
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        conn.close()
 
        # Verify the hashed password
        if user and check_password_hash(user["password"], password):
            session["user_id"]  = user["id"]
            session["username"] = user["username"]
            session["role"]     = user["role"]
            flash(f"Welcome back, {user['username']}! 👋", "success")
            return redirect(url_for("admin_dashboard" if user["role"] == "admin" else "user_dashboard"))
        else:
            flash("Invalid username or password. Please try again.", "danger")
 
    return render_template("login.html")
 
 
@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))
 
# admin routes
 
@app.route("/admin")
def admin_dashboard():
    if session.get("role") != "admin":
        flash("Access denied. Admins only.", "danger")
        return redirect(url_for("login"))
 
    conn = get_db()
    total_scans  = conn.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0]
    phishing_cnt = conn.execute("SELECT COUNT(*) FROM scan_history WHERE result LIKE '%Phishing%'").fetchone()[0]
    safe_cnt     = conn.execute("SELECT COUNT(*) FROM scan_history WHERE result LIKE '%Safe%'").fetchone()[0]
    recent_scans = conn.execute(
        "SELECT scan_history.*, users.username FROM scan_history "
        "JOIN users ON scan_history.user_id = users.id "
        "ORDER BY scanned_at DESC LIMIT 10"
    ).fetchall()
    conn.close()
 
    model_trained = os.path.exists("model/phishing_model.pkl")
 
    return render_template("admin_dashboard.html",
                           total_scans=total_scans,
                           phishing_cnt=phishing_cnt,
                           safe_cnt=safe_cnt,
                           recent_scans=recent_scans,
                           model_trained=model_trained)
 
 
@app.route("/admin/train", methods=["POST"])
def train_model_route():
    if session.get("role") != "admin":
        return redirect(url_for("login"))
 
    from model.train_model import train_and_save
    
    global _cached_model
    _cached_model = None # Reset cache so the new model is loaded on next scan
    
    accuracy = train_and_save()
    flash(f"✅ Model trained successfully! Accuracy: {accuracy}%", "success")
    return redirect(url_for("admin_dashboard"))
 
 
@app.route("/admin/users")
def manage_users():
    if session.get("role") != "admin":
        return redirect(url_for("login"))
 
    conn = get_db()
    users = conn.execute("SELECT * FROM users").fetchall()
    conn.close()
    return render_template("manage_users.html", users=users)
 
 
@app.route("/admin/users/add", methods=["POST"])
def add_user():
    if session.get("role") != "admin":
        return redirect(url_for("login"))
 
    username = request.form["username"].strip()
    password = request.form["password"].strip()
    role     = request.form["role"]
 
    try:
        # Hash the password for the new user
        hashed_pw = generate_password_hash(password)
        conn = get_db()
        conn.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                     (username, hashed_pw, role))
        conn.commit()
        conn.close()
        flash(f"User '{username}' added successfully.", "success")
    except sqlite3.IntegrityError:
        flash(f"Username '{username}' already exists.", "danger")
 
    return redirect(url_for("manage_users"))
 
 
@app.route("/admin/users/delete/<int:user_id>")
def delete_user(user_id):
    if session.get("role") != "admin":
        return redirect(url_for("login"))
 
    if user_id == session["user_id"]:
        flash("You cannot delete your own account.", "warning")
        return redirect(url_for("manage_users"))
 
    conn = get_db()
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    flash("User deleted.", "info")
    return redirect(url_for("manage_users"))
 
 
# user routes
 
@app.route("/user")
def user_dashboard():
    if "user_id" not in session:
        flash("Please log in first.", "warning")
        return redirect(url_for("login"))
 
    conn = get_db()
    history = conn.execute(
        "SELECT * FROM scan_history WHERE user_id = ? ORDER BY scanned_at DESC LIMIT 10",
        (session["user_id"],)
    ).fetchall()
    conn.close()
 
    model_trained = os.path.exists("model/phishing_model.pkl")
    return render_template("user_dashboard.html", history=history, model_trained=model_trained)
 
 
@app.route("/user/check", methods=["POST"])
def check_email():
    if "user_id" not in session:
        return redirect(url_for("login"))
 
    email_text = request.form["email_text"].strip()
 
    if not email_text:
        flash("Please paste some email content to analyse.", "warning")
        return redirect(url_for("user_dashboard"))
 
    result, confidence = predict_email(email_text)
 
    # Save to history
    conn = get_db()
    conn.execute(
        "INSERT INTO scan_history (user_id, email_text, result, confidence, scanned_at) VALUES (?,?,?,?,?)",
        (session["user_id"], email_text[:500], result, confidence, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()
 
    return render_template("result.html",
                           email_text=email_text,
                           result=result,
                           confidence=confidence)
 
 
# main entry point
 
if __name__ == "__main__":
    init_db()  # Set up the database on first run
    print("\n Database initialised.")
    print("Starting Phishing Detection System...")
    print("Open your browser and go to: http://127.0.0.1:5000\n")
    app.run(debug=False) # Set to False for production. Use a WSGI server like Gunicorn for deployment.
