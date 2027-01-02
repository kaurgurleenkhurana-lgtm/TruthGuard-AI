
import os
import re
import time
import secrets
import sqlite3
import psycopg
from psycopg.rows import dict_row
import requests
import joblib
import logging

from dotenv import load_dotenv
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, ".env"))


# =====================================
# FLASK APPLICATION
# =====================================

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static"
)

# Send application diagnostics to the terminal running this Flask process.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    force=True
)
app.logger.setLevel(logging.INFO)

app.secret_key = os.environ.get("SECRET_KEY")

if not app.secret_key:
    raise RuntimeError(
        "Please set SECRET_KEY in your .env file."
    )

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get(
        "SESSION_COOKIE_SECURE", "False"
    ).lower() == "true"
)

app.config["PERMANENT_SESSION_LIFETIME"] = 1800


# =====================================
# DATABASE AND EMAIL CONFIGURATION
# =====================================

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
# Render/Neon may provide either postgres:// or postgresql://.
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

BREVO_API_KEY = os.environ.get("BREVO_API_KEY")
BREVO_SENDER_EMAIL = os.environ.get("BREVO_SENDER_EMAIL")

BREVO_SENDER_NAME = os.environ.get(
    "BREVO_SENDER_NAME",
    "TruthGuard AI"
)

OTP_EXPIRY_SECONDS = 300
OTP_RESEND_SECONDS = 60
MAX_OTP_ATTEMPTS = 5


# =====================================
# LOAD MACHINE LEARNING MODEL V2
# =====================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "fake_news_pipeline_v2.pkl"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model V2 not found. Please check models/fake_news_pipeline_v2.pkl"
    )

model = joblib.load(MODEL_PATH)

app.logger.warning(
    "TRUTHGUARD STARTUP: Model loaded from %s | classes=%s",
    MODEL_PATH,
    getattr(model, "classes_", "unknown")
)


# =====================================
# TEXT PREPROCESSING
# SAME AS MODEL TRAINING
# =====================================

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    # Remove HTML tags
    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    # Remove punctuation and special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================
# DATABASE FUNCTIONS
# =====================================

def get_db_connection():
    """Use Neon PostgreSQL when DATABASE_URL is configured; SQLite locally otherwise."""
    if DATABASE_URL:
        return PostgresConnection(
            psycopg.connect(DATABASE_URL, row_factory=dict_row)
        )

    connection = sqlite3.connect(os.path.join(BASE_DIR, "users.db"))
    connection.row_factory = sqlite3.Row
    return SQLiteConnection(connection)


class SQLiteConnection:
    """Small compatibility wrapper so the same routes work locally."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, params=()):
        return self.connection.execute(query, params)

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.close()


class PostgresConnection:
    """Adapt the existing route SQL to psycopg and dictionary-style rows."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, params=()):
        query = query.replace("?", "%s")
        # Translate SQLite's replace syntax to PostgreSQL's upsert syntax.
        query = query.replace(
            "INSERT OR REPLACE INTO password_resets",
            "INSERT INTO password_resets"
        )
        if "INSERT INTO password_resets" in query and "ON CONFLICT" not in query:
            query = query.rstrip().rstrip(";") + " ON CONFLICT (email) DO UPDATE SET " \
                "otp_hash = EXCLUDED.otp_hash, expires_at = EXCLUDED.expires_at, " \
                "attempts = EXCLUDED.attempts, last_sent_at = EXCLUDED.last_sent_at"
        return self.connection.execute(query, params)

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.close()


def init_db():
    connection = get_db_connection()

    if DATABASE_URL:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id BIGSERIAL PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS password_resets (
                email TEXT PRIMARY KEY,
                otp_hash TEXT NOT NULL,
                expires_at DOUBLE PRECISION NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_sent_at DOUBLE PRECISION NOT NULL
            )
        """)
    else:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS password_resets (
                email TEXT PRIMARY KEY,
                otp_hash TEXT NOT NULL,
                expires_at REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_sent_at REAL NOT NULL
            )
        """)

    connection.commit()
    connection.close()

init_db()
app.logger.info(
    "TruthGuard database initialized: %s",
    "Neon PostgreSQL" if DATABASE_URL else "local SQLite"
)


# =====================================
# BREVO EMAIL FUNCTION
# =====================================

def send_otp_email(receiver_email, otp):

    if not BREVO_API_KEY or not BREVO_SENDER_EMAIL:
        app.logger.error("Brevo environment variables are missing.")
        return False

    url = "https://api.brevo.com/v3/smtp/email"
    headers = {
        "accept": "application/json",
        "api-key": BREVO_API_KEY,
        "content-type": "application/json"
    }

    payload = {
        "sender": {
            "name": BREVO_SENDER_NAME,
            "email": BREVO_SENDER_EMAIL
        },
        "to": [{"email": receiver_email}],
        "subject": "TruthGuard AI - Password Reset OTP",
        "htmlContent": f"""
            <div style="font-family:Arial,sans-serif;max-width:550px;
                        margin:auto;padding:25px;background:#f8fafc;
                        border-radius:12px;">
                <h2 style="color:#172554;">TruthGuard AI</h2>
                <p>Hello,</p>
                <p>You requested to reset your TruthGuard AI account password.</p>
                <p>Your verification OTP is:</p>
                <h1 style="letter-spacing:8px;color:#f97316;">{otp}</h1>
                <p>This OTP is valid for 5 minutes.</p>
                <p>If you did not request a password reset, please ignore this email.</p>
                <p>Regards,<br>TruthGuard AI Team</p>
            </div>
        """,
        "textContent": (
            f"Your TruthGuard AI password reset OTP is {otp}. "
            "It is valid for 5 minutes. "
            "If you did not request this, ignore this email."
        )
    }

    # Retry only transient network/server failures. A 2xx response means
    # Brevo accepted the request; it does not guarantee inbox delivery.
    retryable_statuses = {429, 500, 502, 503, 504}
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(10, 20)
            )

            if response.status_code in (200, 201, 202):
                app.logger.info(
                    "Brevo accepted OTP email request (HTTP %s).",
                    response.status_code
                )
                return True

            if response.status_code not in retryable_statuses:
                app.logger.error(
                    "Brevo rejected OTP email request: HTTP %s; response: %s",
                    response.status_code,
                    response.text[:500]
                )
                return False

            app.logger.warning(
                "Temporary Brevo error HTTP %s on attempt %s/%s.",
                response.status_code,
                attempt,
                max_attempts
            )

        except requests.RequestException as exc:
            app.logger.warning(
                "Brevo connection error on attempt %s/%s: %s",
                attempt,
                max_attempts,
                str(exc)[:300]
            )

        if attempt < max_attempts:
            time.sleep(attempt * 2)

    app.logger.error("Brevo OTP email request failed after %s attempts.", max_attempts)
    return False


# =====================================
# LOGIN REQUIRED DECORATOR
# =====================================

def login_required(function):

    @wraps(function)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:

            flash(
                "Please login to use the News Analyzer.",
                "error"
            )

            return redirect(url_for("home"))

        return function(*args, **kwargs)

    return decorated_function


# =====================================
# HOME PAGE
# =====================================

@app.route("/health")
def health():
    """Simple local diagnostic to confirm which Flask app is responding."""
    return jsonify({
        "status": "ok",
        "application": "TruthGuard AI",
        "model_loaded": model is not None,
        "model_file": os.path.basename(MODEL_PATH),
        "model_classes": [int(value) for value in getattr(model, "classes_", [])]
    })


@app.route("/")
def home():

    logged_in = "user_id" in session

    show_auth = (
        not logged_in
        and request.args.get("auth") != "closed"
    )

    return render_template(
        "index.html",
        logged_in=logged_in,
        username=session.get("username"),
        show_auth=show_auth,
        auth_mode=request.args.get("mode", "login")
    )


# =====================================
# SIGNUP
# =====================================

@app.route("/signup", methods=["POST"])
def signup():

    username = request.form.get(
        "username", ""
    ).strip()

    email = request.form.get(
        "email", ""
    ).strip().lower()

    password = request.form.get("password", "")

    if not username or not email or not password:

        return render_template(
            "index.html",
            logged_in=False,
            show_auth=True,
            auth_mode="signup",
            auth_error="Please fill in all the fields."
        )

    if len(password) < 8:

        return render_template(
            "index.html",
            logged_in=False,
            show_auth=True,
            auth_mode="signup",
            auth_error=(
                "Password must contain at least 8 characters."
            )
        )

    hashed_password = generate_password_hash(password)

    connection = get_db_connection()

    try:

        connection.execute(
            """
            INSERT INTO users (username, email, password)
            VALUES (?, ?, ?)
            """,
            (username, email, hashed_password)
        )

        connection.commit()

        user = connection.execute(
            """
            SELECT id, username
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

        session.clear()

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session.permanent = True

        return redirect(url_for("home"))

    except (sqlite3.IntegrityError, psycopg.IntegrityError):

        return render_template(
            "index.html",
            logged_in=False,
            show_auth=True,
            auth_mode="signup",
            auth_error="Username or email already exists."
        )

    finally:

        connection.close()


# =====================================
# LOGIN
# =====================================

@app.route("/login", methods=["POST"])
def login():

    identifier = request.form.get(
        "identifier", ""
    ).strip()

    password = request.form.get("password", "")

    if not identifier or not password:

        return render_template(
            "index.html",
            logged_in=False,
            show_auth=True,
            auth_mode="login",
            auth_error=(
                "Please enter your username/email and password."
            )
        )

    connection = get_db_connection()

    user = connection.execute(
        """
        SELECT *
        FROM users
        WHERE username = ? OR email = ?
        """,
        (identifier, identifier.lower())
    ).fetchone()

    connection.close()

    if user and check_password_hash(
        user["password"],
        password
    ):

        session.clear()

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session.permanent = True

        return redirect(url_for("home"))

    return render_template(
        "index.html",
        logged_in=False,
        show_auth=True,
        auth_mode="login",
        auth_error="Invalid username/email or password."
    )


# =====================================
# LOGOUT
# =====================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash(
        "You have successfully logged out.",
        "success"
    )

    return redirect(url_for("home"))


# =====================================
# FORGOT PASSWORD - REQUEST OTP
# =====================================

@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():

    if request.method == "GET":

        return render_template(
            "forgot_password.html"
        )

    email = request.form.get(
        "email", ""
    ).strip().lower()

    if not email:

        flash(
            "Please enter your registered email.",
            "error"
        )

        return render_template(
            "forgot_password.html"
        )

    connection = get_db_connection()

    user = connection.execute(
        "SELECT id FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    if not user:

        connection.close()

        flash(
            "If an account exists with that email, "
            "a verification code will be sent.",
            "success"
        )

        return render_template(
            "forgot_password.html"
        )

    current_time = time.time()

    previous = connection.execute(
        """
        SELECT last_sent_at
        FROM password_resets
        WHERE email = ?
        """,
        (email,)
    ).fetchone()

    if (
        previous
        and current_time - previous["last_sent_at"]
        < OTP_RESEND_SECONDS
    ):

        connection.close()

        flash(
            "Please wait 60 seconds before requesting another OTP.",
            "error"
        )

        return render_template(
            "forgot_password.html"
        )

    otp = f"{secrets.randbelow(1000000):06d}"

    otp_hash = generate_password_hash(otp)

    sent = send_otp_email(email, otp)

    if not sent:

        connection.close()

        flash(
            "Unable to send the email right now. "
            "Please try again later.",
            "error"
        )

        return render_template(
            "forgot_password.html"
        )

    connection.execute(
        """
        INSERT OR REPLACE INTO password_resets
        (
            email,
            otp_hash,
            expires_at,
            attempts,
            last_sent_at
        )
        VALUES (?, ?, ?, 0, ?)
        """,
        (
            email,
            otp_hash,
            current_time + OTP_EXPIRY_SECONDS,
            current_time
        )
    )

    connection.commit()
    connection.close()

    session.pop("password_reset_verified", None)
    session.pop("reset_verified_at", None)

    session["reset_email"] = email

    flash(
        "OTP sent successfully. Please check your email.",
        "success"
    )

    return redirect(url_for("verify_otp"))


# =====================================
# VERIFY OTP
# =====================================

@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp():

    email = session.get("reset_email")

    if not email:

        flash(
            "Please request a password reset first.",
            "error"
        )

        return redirect(url_for("forgot_password"))

    if request.method == "GET":

        return render_template(
            "verify_otp.html",
            email=email
        )

    otp = request.form.get(
        "otp", ""
    ).strip()

    if not otp.isdigit() or len(otp) != 6:

        flash(
            "Please enter a valid six-digit OTP.",
            "error"
        )

        return render_template(
            "verify_otp.html",
            email=email
        )

    connection = get_db_connection()

    reset = connection.execute(
        """
        SELECT *
        FROM password_resets
        WHERE email = ?
        """,
        (email,)
    ).fetchone()

    if not reset:

        connection.close()

        flash(
            "OTP not found. Please request a new one.",
            "error"
        )

        return redirect(url_for("forgot_password"))

    if time.time() > reset["expires_at"]:

        connection.execute(
            "DELETE FROM password_resets WHERE email = ?",
            (email,)
        )

        connection.commit()
        connection.close()

        flash(
            "OTP has expired. Please request a new one.",
            "error"
        )

        return redirect(url_for("forgot_password"))

    if reset["attempts"] >= MAX_OTP_ATTEMPTS:

        connection.execute(
            "DELETE FROM password_resets WHERE email = ?",
            (email,)
        )

        connection.commit()
        connection.close()

        flash(
            "Too many incorrect attempts. Request a new OTP.",
            "error"
        )

        return redirect(url_for("forgot_password"))

    if not check_password_hash(
        reset["otp_hash"],
        otp
    ):

        connection.execute(
            """
            UPDATE password_resets
            SET attempts = attempts + 1
            WHERE email = ?
            """,
            (email,)
        )

        connection.commit()
        connection.close()

        flash(
            "Incorrect OTP. Please try again.",
            "error"
        )

        return render_template(
            "verify_otp.html",
            email=email
        )

    connection.execute(
        "DELETE FROM password_resets WHERE email = ?",
        (email,)
    )

    connection.commit()
    connection.close()

    session["password_reset_verified"] = True
    session["reset_verified_at"] = time.time()

    return redirect(url_for("reset_password"))


# =====================================
# RESET PASSWORD
# =====================================

@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():

    email = session.get("reset_email")

    verified = session.get(
        "password_reset_verified"
    )

    verified_at = session.get(
        "reset_verified_at", 0
    )

    if (
        not email
        or not verified
        or time.time() - verified_at > 600
    ):

        session.pop(
            "password_reset_verified",
            None
        )

        flash(
            "Please verify your OTP again.",
            "error"
        )

        return redirect(url_for("forgot_password"))

    if request.method == "GET":

        return render_template(
            "reset_password.html"
        )

    password = request.form.get(
        "password", ""
    )

    confirm_password = request.form.get(
        "confirm_password", ""
    )

    if len(password) < 8:

        flash(
            "Password must contain at least 8 characters.",
            "error"
        )

        return render_template(
            "reset_password.html"
        )

    if password != confirm_password:

        flash(
            "Passwords do not match.",
            "error"
        )

        return render_template(
            "reset_password.html"
        )

    hashed_password = generate_password_hash(
        password
    )

    connection = get_db_connection()

    connection.execute(
        """
        UPDATE users
        SET password = ?
        WHERE email = ?
        """,
        (hashed_password, email)
    )

    connection.commit()
    connection.close()

    session.clear()

    flash(
        "Password reset successfully. "
        "Please login with your new password.",
        "success"
    )

    return redirect(
        url_for("home", mode="login")
    )


# =====================================
# FAKE NEWS PREDICTION - MODEL V2
# =====================================


# =====================================
# FAKE NEWS PREDICTION - MODEL V3
# WITH UNCERTAIN / ABSTENTION RESULT
# =====================================

# Starting thresholds. Validate these on independent data
# before treating them as reliable confidence cutoffs.
MIN_CONFIDENCE = 0.95
MIN_PROBABILITY_MARGIN = 0.50


@app.route("/predict", methods=["POST"])
@login_required
def predict():

    app.logger.warning("PREDICT ROUTE HIT: this is the updated TruthGuard app.py")

    news_text = request.form.get("news_text", "").strip()

    if not news_text:
        return render_template(
            "index.html",
            logged_in=True,
            username=session.get("username"),
            error="Please enter some news text.",
            news_text=""
        )

    try:
        cleaned_news = clean_text(news_text)

        if len(cleaned_news.split()) < 5:
            return render_template(
                "index.html",
                logged_in=True,
                username=session.get("username"),
                error="Please enter a longer news passage for analysis.",
                news_text=news_text
            )

        # The saved V2 pipeline contains both TF-IDF feature extraction
        # and the calibrated classifier. Apply the same text cleaning
        # used when training the model.
        probabilities = model.predict_proba([cleaned_news])[0]
        classes = model.classes_

        if len(probabilities) < 2:
            raise ValueError("The loaded model does not expose two class probabilities.")

        sorted_indices = probabilities.argsort()[::-1]
        best_index = int(sorted_indices[0])
        second_index = int(sorted_indices[1])

        predicted_class = int(classes[best_index])
        confidence = float(probabilities[best_index])
        probability_margin = float(
            probabilities[best_index] - probabilities[second_index]
        )
        confidence_percent = round(confidence * 100, 2)

        # Conservative pilot abstention thresholds.
        # These reduce definitive labels for borderline inputs; they do NOT
        # establish factual truth or guarantee calibrated real-world accuracy.
        # Revisit only after evaluation on independently labelled news.
        if (
            confidence < MIN_CONFIDENCE
            or probability_margin < MIN_PROBABILITY_MARGIN
        ):
            prediction = "Needs Verification"
            result_type = "uncertain"
        elif predicted_class == 1:
            prediction = "Real News"
            result_type = "real"
        elif predicted_class == 0:
            prediction = "Fake News"
            result_type = "fake"
        else:
            raise ValueError(f"Unexpected model class: {predicted_class}")

        # Log all useful diagnostics to the terminal. Do not log the article text.
        app.logger.warning(
            "PREDICTION DEBUG | model=%s | class=%s | confidence=%.6f "
            "| margin=%.6f | min_confidence=%.2f | result=%s",
            os.path.basename(MODEL_PATH),
            predicted_class,
            confidence,
            probability_margin,
            MIN_CONFIDENCE,
            prediction
        )

        return render_template(
            "index.html",
            logged_in=True,
            username=session.get("username"),
            result=prediction,
            result_type=result_type,
            confidence=confidence_percent,
            news_text=news_text,
            model_name="Calibrated Linear SVM",
            feature_name="Word + Character TF-IDF"
        )

    except Exception:
        app.logger.exception("TruthGuard prediction failed.")

        return render_template(
            "index.html",
            logged_in=True,
            username=session.get("username"),
            error=(
                "Something went wrong while analyzing the news. "
                "Please check the Flask terminal for the error."
            ),
            news_text=news_text
        )


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":

    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    app.logger.warning(
        "STARTING TRUTHGUARD AI | app_file=%s | model_file=%s | debug=%s",
        os.path.abspath(__file__),
        MODEL_PATH,
        debug_mode
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=debug_mode,
        use_reloader=False
    )
