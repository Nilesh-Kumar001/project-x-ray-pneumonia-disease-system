import os
import uuid
import sqlite3
import numpy as np
import smtplib

from datetime import datetime, timedelta
from collections import Counter
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, session

import tensorflow as tf
from dotenv import load_dotenv
from google import genai


# =========================================================
# ANALYSIS OF X-RAY IMAGES TO CLASSIFY PNEUMONIA IN CHILDREN
# =========================================================

PROJECT_TITLE = "Analysis of X-Ray Images to Classify Pneumonia in Children"

app = Flask(__name__)
app.secret_key = "pneumonia_children_xray_secret_key_2026"


# =========================================================
# ENVIRONMENT VARIABLES & GEMINI CLIENT
# =========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MAIL_USERNAME = os.getenv("MAIL_USERNAME")
MAIL_PASSWORD = os.getenv("MAIL_PASSWORD")

gemini_client = None

if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print("Gemini AI Client Loaded Successfully!")
    except Exception as e:
        print("Gemini Client Initialization Error:", e)
else:
    print("WARNING: GEMINI_API_KEY not found in .env file.")


# =========================================================
# UPLOAD DIRECTORY CONFIGURATION
# =========================================================

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# =========================================================
# DATABASE CONFIGURATION (ANALYSIS + LOGIN LOGS + ADMIN CREDENTIALS)
# =========================================================

DATABASE = "medvision.db"


def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            image_url TEXT,
            xray_type TEXT,
            prediction TEXT,
            confidence REAL,
            message TEXT,
            gemini_analysis TEXT,
            created_at TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            login_time TEXT,
            logout_time TEXT,
            status TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS admin_credentials (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL
        )
    """)

    existing = conn.execute("SELECT * FROM admin_credentials WHERE username = 'admin'").fetchone()
    if not existing:
        conn.execute("INSERT INTO admin_credentials (username, password) VALUES ('admin', 'admin123')")

    conn.commit()
    conn.close()
    print(f"{PROJECT_TITLE} database & tables initialized successfully!")


init_database()


def get_admin_password():
    conn = get_db_connection()
    row = conn.execute("SELECT password FROM admin_credentials WHERE username = 'admin'").fetchone()
    conn.close()
    return row["password"] if row else "admin123"


# =========================================================
# LOAD TRAINED CNN MODEL
# =========================================================

MODEL_PATH = "medvision_pneumonia.keras"
model = None

try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Pneumonia CNN Model Loaded Successfully!")
    else:
        print(f"WARNING: Model file not found at {MODEL_PATH}. Please train the model first.")
except Exception as e:
    print("WARNING: Pneumonia CNN model could not be loaded:", e)


# =========================================================
# EMAIL ALERT FUNCTION
# =========================================================

def send_login_email_alert(username):
    if not MAIL_USERNAME or not MAIL_PASSWORD:
        print("Email credentials not configured in .env")
        return

    try:
        msg = MIMEMultipart()
        msg["From"] = MAIL_USERNAME
        msg["To"] = MAIL_USERNAME
        msg["Subject"] = f"🚨 {PROJECT_TITLE} Alert: Doctor/User '{username}' logged in!"

        body = f"""
        Hello Admin,
        
        A doctor/user has successfully logged into {PROJECT_TITLE}.
        
- Username: {username}
- Login Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Regards,
        {PROJECT_TITLE} System
        """
        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(MAIL_USERNAME, MAIL_PASSWORD)
        server.sendmail(MAIL_USERNAME, MAIL_USERNAME, msg.as_string())
        server.quit()
        print("Login email alert sent successfully!")
    except Exception as e:
        print("Email Send Error:", str(e))


# =========================================================
# ROUTES: AUTHENTICATION & STATIC PAGES
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if username == "admin" and password != get_admin_password():
            return render_template("login.html", error="Invalid admin password.")

        if username and password:
            session["user"] = username

            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO login_logs (username, login_time, status) VALUES (?, ?, ?)",
                    (username, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Active")
                )
                conn.commit()
                session["log_id"] = cursor.lastrowid
                conn.close()

                send_login_email_alert(username)
            except Exception as e:
                print("Login DB Error:", str(e))

            if username == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Please enter valid credentials.")

    return render_template("login.html")


@app.route("/change-password", methods=["GET", "POST"])
def change_password():
    if session.get("user") != "admin":
        return redirect(url_for("login"))

    if request.method == "POST":
        current_password = request.form.get("current_password") or ""
        new_password = request.form.get("new_password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if current_password != get_admin_password():
            return render_template("change_password.html", error="Current password is incorrect.")

        if len(new_password) < 4:
            return render_template("change_password.html", error="New password must be at least 4 characters.")

        if new_password != confirm_password:
            return render_template("change_password.html", error="New password and confirm password do not match.")

        conn = get_db_connection()
        conn.execute("UPDATE admin_credentials SET password = ? WHERE username = 'admin'", (new_password,))
        conn.commit()
        conn.close()

        return render_template("change_password.html", success="Password changed successfully!")

    return render_template("change_password.html")


@app.route("/logout")
def logout():
    if "log_id" in session:
        try:
            conn = get_db_connection()
            conn.execute(
                "UPDATE login_logs SET logout_time = ?, status = 'Logged Out' WHERE id = ?",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), session["log_id"])
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print("Logout DB Error:", e)

    session.pop("user", None)
    session.pop("log_id", None)
    return redirect(url_for("home"))


@app.route("/help")
def help_page():
    return render_template("help.html")


@app.route("/")
def home():
    sample_xray = None
    if os.path.exists(app.config["UPLOAD_FOLDER"]):
        files = [f for f in os.listdir(app.config["UPLOAD_FOLDER"]) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if files:
            sample_xray = f"/static/uploads/{files[0]}"
    return render_template("index.html", sample_xray=sample_xray)


@app.route("/upload")
def upload():
    return render_template("upload.html")


@app.route("/history")
def history():
    conn = get_db_connection()
    records = conn.execute("SELECT * FROM analysis_history ORDER BY id DESC").fetchall()
    conn.close()

    total_scans = len(records)
    chest_xrays = sum(1 for r in records if r["xray_type"] in ["pneumonia", "tb"])
    bone_xrays = sum(1 for r in records if r["xray_type"] == "bone")

    return render_template(
        "history.html",
        records=records,
        total_scans=total_scans,
        chest_xrays=chest_xrays,
        bone_xrays=bone_xrays
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/admin")
def admin_dashboard():
    if session.get("user") != "admin":
        return redirect(url_for("login"))

    conn = get_db_connection()
    logs = conn.execute("SELECT * FROM login_logs ORDER BY id DESC").fetchall()
    records = conn.execute("SELECT * FROM analysis_history ORDER BY id DESC").fetchall()
    conn.close()

    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    month_str = now.strftime("%Y-%m")

    active_doctors = len({
        log["username"] for log in logs
        if log["status"] == "Active" and log["username"].lower() != "admin"
    })
    total_doctor_logins = sum(1 for log in logs if log["username"].lower() != "admin")

    today_patients = sum(1 for r in records if (r["created_at"] or "").startswith(today_str))
    monthly_patients = sum(1 for r in records if (r["created_at"] or "").startswith(month_str))
    pneumonia_cases = sum(1 for r in records if r["prediction"] == "PNEUMONIA")
    normal_cases = sum(1 for r in records if r["prediction"] == "NORMAL")

    daily_labels = []
    daily_counts = []
    for i in range(6, -1, -1):
        day = (now - timedelta(days=i)).strftime("%Y-%m-%d")
        daily_labels.append((now - timedelta(days=i)).strftime("%d %b"))
        daily_counts.append(sum(1 for r in records if (r["created_at"] or "").startswith(day)))

    month_counter = Counter((r["created_at"] or "")[:7] for r in records if r["created_at"])
    monthly_labels = []
    monthly_counts = []
    for i in range(5, -1, -1):
        m_date = (now.replace(day=1) - timedelta(days=i * 28))
        m_key = m_date.strftime("%Y-%m")
        monthly_labels.append(m_date.strftime("%b %Y"))
        monthly_counts.append(month_counter.get(m_key, 0))

    return render_template(
        "admin_logs.html",
        logs=logs,
        records=records[:15],
        active_doctors=active_doctors,
        total_doctor_logins=total_doctor_logins,
        today_patients=today_patients,
        monthly_patients=monthly_patients,
        pneumonia_cases=pneumonia_cases,
        normal_cases=normal_cases,
        daily_labels=daily_labels,
        daily_counts=daily_counts,
        monthly_labels=monthly_labels,
        monthly_counts=monthly_counts,
        is_dashboard=True
    )


@app.route("/history/<int:record_id>")
def history_result(record_id):
    conn = get_db_connection()
    record = conn.execute("SELECT * FROM analysis_history WHERE id = ?", (record_id,)).fetchone()
    conn.close()

    if record is None:
        return redirect(url_for("history"))

    return render_template(
        "result.html",
        result=record["prediction"],
        confidence=record["confidence"],
        message=record["message"],
        image_url=record["image_url"],
        xray_type=record["xray_type"],
        gemini_analysis=record["gemini_analysis"]
    )


# =========================================================
# GEMINI PROMPT GENERATOR
# =========================================================

def get_gemini_prompt(xray_type, cnn_result="UNKNOWN"):
    if xray_type == "pneumonia":
        return f"""
You are an expert AI Pediatric Radiologist assistant in {PROJECT_TITLE} evaluating a Chest X-ray for Pneumonia in children.
CNN Model Prediction: **{cnn_result}**
Provide a structured report in BOTH English and Hindi languages with these sections:
1. Visual Observations / Visual Avlokan
2. AI Comparison & Assessment / AI Tulna aur Aakalan
3. Recommended Next Steps / Kya Karna Chahiye / Agle Kadam
4. Medical Safety Notice / Medical Suraksha Suchna
"""
    elif xray_type == "tb":
        return """
You are an expert AI Radiologist evaluating a Chest X-ray specifically for Tuberculosis (TB) screening and lung abnormalities.
IMPORTANT: Analyze this image specifically for signs related to Tuberculosis (such as cavitary lesions, infiltrates, or fibrosis in upper lobes).
Provide a structured report in BOTH English and Hindi languages with these sections:
1. Visual Observations / Visual Avlokan
2. Tuberculosis Screening Assessment / TB Aakalan (Clearly state this is a preliminary visual impression, not a confirmed diagnostic score)
3. Recommended Next Steps / Kya Karna Chahiye / Agle Kadam
4. Medical Safety Notice / Medical Suraksha Suchna
"""
    elif xray_type == "bone":
        return """
You are an expert AI Orthopedic analyzer evaluating a Bone X-ray (Musculoskeletal imaging).
IMPORTANT: Analyze this image specifically for bone fractures, alignment issues, joint spacing, or skeletal abnormalities. Do NOT analyze this as a chest or lung scan.
Provide a structured report in BOTH English and Hindi languages with these sections:
1. Visual Observations / Visual Avlokan (Bone structure, fractures, joints)
2. Structural Assessment / Hadhi aur Jod ka Aakalan (Clearly state this is a preliminary visual impression, not a confirmed diagnostic score)
3. Recommended Next Steps / Kya Karna Chahiye / Agle Kadam
4. Medical Safety Notice / Medical Suraksha Suchna
"""
    return "Analyze the X-ray image, describe visible characteristics in English and Hindi, and state limitations."


def analyze_xray_with_gemini(image_path, xray_type, cnn_result="UNKNOWN"):
    if gemini_client is None:
        return "Gemini AI is not configured."
    if not os.path.exists(image_path):
        return "Uploaded X-ray image file was not found."

    try:
        uploaded_file = gemini_client.files.upload(file=image_path)
        prompt = get_gemini_prompt(xray_type, cnn_result)

        models_to_try = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
        last_error = ""

        for model_name in models_to_try:
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=[uploaded_file, prompt],
                    config={"temperature": 0.0}
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as model_err:
                last_error = str(model_err)
                continue

        return f"Gemini analysis temporarily unavailable: {last_error}"
    except Exception as e:
        return f"Gemini analysis error: {str(e)}"


# =========================================================
# CNN PREDICTION FUNCTION (PNEUMONIA)
# =========================================================

def predict_pneumonia_with_cnn(image_path):
    if model is None:
        return ("UNAVAILABLE", 0.0)
    try:
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)
        prediction = float(model.predict(image_array, verbose=0)[0][0])
        print(f"DEBUG - Raw Prediction Score: {prediction:.4f}")

        if prediction >= 0.5:
            result, confidence = "PNEUMONIA", round(prediction * 100, 2)
        else:
            result, confidence = "NORMAL", round((1.0 - prediction) * 100, 2)

        return result, confidence
    except Exception as e:
        print("Pneumonia Prediction Error:", str(e))
        return "ERROR", 0.0


# =========================================================
# MAIN PREDICTION ENDPOINT
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():
    if "xray" not in request.files or request.files["xray"].filename == "":
        return render_template("result.html", result="ERROR", confidence=0, message="No image selected.", image_url=None, xray_type="", gemini_analysis="")

    file = request.files["xray"]

    xray_type = (
        request.form.get("xrayType") or
        request.form.get("xray_type") or
        request.form.get("type") or
        request.form.get("section") or
        "pneumonia"
    ).lower().strip()

    if xray_type not in ["pneumonia", "tb", "bone"]:
        xray_type = "pneumonia"

    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in [".jpg", ".jpeg", ".png"]:
        return render_template("result.html", result="ERROR", confidence=0, message="Unsupported format.", image_url=None, xray_type=xray_type, gemini_analysis="")

    unique_filename = f"{uuid.uuid4()}{extension}"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
    file.save(image_path)
    image_url = f"/static/uploads/{unique_filename}"

    result, confidence, message = "UNKNOWN", 0.0, ""

    if xray_type == "pneumonia":
        result, confidence = predict_pneumonia_with_cnn(image_path)
        if result == "PNEUMONIA":
            message = "Patterns consistent with Pediatric Pneumonia detected with high probability."
        elif result == "NORMAL":
            message = "No significant Pneumonia patterns detected."
        elif result == "UNCERTAIN":
            message = "The CNN model result is borderline. Please rely more on Gemini AI."
        else:
            message = "Pneumonia model was unavailable or encountered an error."

    elif xray_type == "tb":
        result, confidence = "TB SCREENING (Gemini-only)", None
        message = ("Tuberculosis screening selected. This result is based "
                   "on Gemini AI's visual analysis for pulmonary lesions.")

    elif xray_type == "bone":
        result, confidence = "BONE ANALYSIS (Gemini-only)", None
        message = ("Musculoskeletal/Bone analysis selected. This result is based "
                   "on Gemini AI's visual structural analysis.")

    gemini_analysis = analyze_xray_with_gemini(image_path, xray_type, result)

    try:
        conn = get_db_connection()
        conn.execute(
            """
            INSERT INTO analysis_history (filename, image_url, xray_type, prediction, confidence, message, gemini_analysis, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (unique_filename, image_url, xray_type, result, confidence, message, gemini_analysis, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print("Database Save Error:", str(e))

    return render_template("result.html", result=result, confidence=confidence, message=message, image_url=image_url, xray_type=xray_type, gemini_analysis=gemini_analysis)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)