import os
import uuid
import sqlite3
import numpy as np
import smtplib

from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, session

import tensorflow as tf
from dotenv import load_dotenv
from google import genai


# =========================================================
# MEDVISION AI - APPLICATION INITIALIZATION
# =========================================================

app = Flask(__name__)
app.secret_key = "medvision_secure_secret_key_2026"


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
# DATABASE CONFIGURATION (ANALYSIS + LOGIN LOGS)
# =========================================================

DATABASE = "medvision.db"


def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    conn = get_db_connection()

    # X-Ray Analysis History Table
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

    # User Login Logs Table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            login_time TEXT,
            logout_time TEXT,
            status TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("MedVision AI database & tables initialized successfully!")


init_database()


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
        msg["Subject"] = f"🚨 MedVision AI Alert: User '{username}' logged in!"

        body = f"""
        Hello Admin,
        
        A user has successfully logged into MedVision AI.
        
        - Username: {username}
        - Login Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Regards,
        MedVision AI System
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
        username = request.form.get("username")
        password = request.form.get("password")
        
        # Admin password check security
        if username == "admin" and password != "admin123":
            return render_template("login.html", error="Invalid admin password.")
        
        if username and password:
            session["user"] = username
            
            # Database log & Email alert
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
                
                # Send Email
                send_login_email_alert(username)
            except Exception as e:
                print("Login DB Error:", str(e))
            
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Please enter valid credentials.")
            
    return render_template("login.html")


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
    return redirect(url_for("login"))


@app.route("/help")
def help_page():
    return render_template("help.html")


@app.route("/")
def home():
    return render_template("index.html")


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
    conn.close()
    return render_template("admin_logs.html", logs=logs)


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
You are an expert AI Radiologist assistant in MedVision AI.
CNN Model Prediction: **{cnn_result}**
Provide a structured report in BOTH English and Hindi languages with these sections:
1. Visual Observations / Visual Avlokan
2. AI Comparison & Assessment / AI Tulna aur Aakalan
3. Recommended Next Steps / Kya Karna Chahiye / Agle Kadam
4. Medical Safety Notice / Medical Suraksha Suchna
"""
    elif xray_type == "tb":
        return """
You are an AI Radiologist evaluating a chest X-ray for Tuberculosis (TB) screening.
IMPORTANT: There is no dedicated trained CNN model for TB yet in this system —
base your assessment purely on visual analysis of the image itself.
Provide the response in BOTH English and Hindi languages covering Visual Observations,
TB Assessment (clearly state this is a preliminary visual impression, not a confirmed
diagnostic score), Next Steps, and Safety Notice.
"""
    elif xray_type == "bone":
        return """
You are an AI orthopedic analyzer evaluating a bone X-ray.
IMPORTANT: There is no dedicated trained CNN model for bone analysis yet in this system —
base your assessment purely on visual analysis of the image itself.
Provide the response in BOTH English and Hindi languages covering Visual Observations,
Structural Assessment (clearly state this is a preliminary visual impression, not a
confirmed diagnostic score), Next Steps, and Safety Notice.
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

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded_file, prompt],
            config={"temperature": 0.0}
        )
        if response and response.text:
            return response.text.strip()
        return "Gemini returned an empty response."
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

        if prediction >= 0.65:
            result, confidence = "PNEUMONIA", round(prediction * 100, 2)
        elif prediction <= 0.35:
            result, confidence = "NORMAL", round((1.0 - prediction) * 100, 2)
        else:
            result, confidence = "UNCERTAIN", round(max(prediction, 1.0 - prediction) * 100, 2)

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
    xray_type = request.form.get("xrayType", "pneumonia").lower()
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
            message = "Patterns consistent with Pneumonia detected with high probability."
        elif result == "NORMAL":
            message = "No significant Pneumonia patterns detected."
        elif result == "UNCERTAIN":
            message = "The CNN model result is borderline. Please rely more on Gemini AI."
        else:
            message = "Pneumonia model was unavailable or encountered an error."

    elif xray_type == "tb":
        result, confidence = "TB SCREENING (Gemini-only)", None
        message = ("No dedicated TB CNN model is trained yet. This result is based "
                   "on Gemini AI's visual analysis only, not a validated CNN prediction.")

    elif xray_type == "bone":
        result, confidence = "BONE ANALYSIS (Gemini-only)", None
        message = ("No dedicated Bone CNN model is trained yet. This result is based "
                   "on Gemini AI's visual analysis only, not a validated CNN prediction.")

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