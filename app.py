import csv
import io
import json
import os
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path
from flask import Flask, Response, flash, g, redirect, render_template, request, send_from_directory, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from ml.predict import predict_groundnut_image

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nutriyield.db"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "nutriyield-ai-capstone-secret")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                batch_name TEXT NOT NULL,
                variety TEXT NOT NULL,
                input_weight REAL NOT NULL,
                moisture REAL NOT NULL,
                shelling_rate REAL NOT NULL,
                broken_share REAL NOT NULL,
                residual_rate REAL NOT NULL,
                whole_kernels REAL NOT NULL,
                broken_kernels REAL NOT NULL,
                shells REAL NOT NULL,
                residual REAL NOT NULL,
                recovery REAL NOT NULL,
                image_filename TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ai_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                sample_label TEXT,
                image_filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)

        user_cols = [row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "is_admin" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")

        # Seed one dedicated admin user without disturbing any existing users
        admin_email = os.environ.get("ADMIN_EMAIL", "admin@nutriyield.ai").strip().lower()
        admin_pass = os.environ.get("ADMIN_PASSWORD", "admin123")
        existing_admin = conn.execute("SELECT id FROM users WHERE email = ?", (admin_email,)).fetchone()
        if not existing_admin:
            conn.execute(
                "INSERT INTO users (full_name, email, password_hash, is_admin, created_at) VALUES (?, ?, ?, 1, ?)",
                (
                    "System Admin",
                    admin_email,
                    generate_password_hash(admin_pass),
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                ),
            )

        batch_cols = [row["name"] for row in conn.execute("PRAGMA table_info(batches)").fetchall()]
        if "user_id" not in batch_cols:
            conn.execute("ALTER TABLE batches ADD COLUMN user_id INTEGER")

        ai_cols = [row["name"] for row in conn.execute("PRAGMA table_info(ai_analyses)").fetchall()]
        if "user_id" not in ai_cols:
            conn.execute("ALTER TABLE ai_analyses ADD COLUMN user_id INTEGER")


@app.before_request
def load_logged_in_user():
    user_id = session.get("user_id")
    if user_id is None:
        g.user = None
    else:
        with get_db() as conn:
            g.user = conn.execute(
                "SELECT id, full_name, email, is_admin FROM users WHERE id = ?", (user_id,)
            ).fetchone()


def login_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if g.user is None:
            flash("Please sign in to access your workspace.", "error")
            return redirect(url_for("login"))
        return view(**kwargs)
    return wrapped_view


def admin_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if g.user is None:
            flash("Please sign in first.", "error")
            return redirect(url_for("login"))
        if not g.user["is_admin"]:
            flash("Admin access is restricted.", "error")
            return redirect(url_for("dashboard"))
        return view(**kwargs)
    return wrapped_view


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user is not None:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("All fields are required.", "error")
            return redirect(url_for("register"))
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return redirect(url_for("register"))
        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        try:
            with get_db() as conn:
                cursor = conn.execute(
                    "INSERT INTO users (full_name, email, password_hash, is_admin, created_at) VALUES (?, ?, ?, 0, ?)",
                    (
                        full_name,
                        email,
                        generate_password_hash(password),
                        datetime.now().strftime("%Y-%m-%d %H:%M"),
                    ),
                )
                session.clear()
                session["user_id"] = cursor.lastrowid
            flash(f"Welcome to NutriYield AI, {full_name}!", "success")
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("An account with that email already exists. Please sign in.", "error")
            return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user is not None:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

        session.clear()
        session["user_id"] = user["id"]
        flash(f"Signed in as {user['full_name']}.", "success")
        if user["is_admin"]:
            return redirect(url_for("admin_panel"))
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    uid = g.user["id"]
    with get_db() as conn:
        batches = conn.execute(
            "SELECT * FROM batches WHERE user_id = ? ORDER BY id DESC LIMIT 8", (uid,)
        ).fetchall()
        stats = conn.execute("""
            SELECT COUNT(*) AS count,
                   COALESCE(SUM(input_weight), 0) AS total_input,
                   COALESCE(AVG(recovery), 0) AS avg_recovery,
                   COALESCE(SUM(whole_kernels + broken_kernels), 0) AS total_kernels
            FROM batches WHERE user_id = ?
        """, (uid,)).fetchone()
        ai_stats = conn.execute("""
            SELECT COUNT(*) AS total_scans,
                   COALESCE(AVG(confidence), 0) AS avg_confidence,
                   COALESCE(SUM(CASE WHEN predicted_class = 'Grade1' THEN 1 ELSE 0 END), 0) AS grade1_count,
                   COALESCE(SUM(CASE WHEN predicted_class = 'Grade2' THEN 1 ELSE 0 END), 0) AS grade2_count,
                   COALESCE(SUM(CASE WHEN predicted_class = 'Grade3' THEN 1 ELSE 0 END), 0) AS grade3_count
            FROM ai_analyses WHERE user_id = ?
        """, (uid,)).fetchone()
        recent_ai = conn.execute(
            "SELECT * FROM ai_analyses WHERE user_id = ? ORDER BY id DESC LIMIT 5", (uid,)
        ).fetchall()
    return render_template("dashboard.html", batches=batches, stats=stats, ai_stats=ai_stats, recent_ai=recent_ai)


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/new-batch", methods=["GET", "POST"])
@login_required
def new_batch():
    if request.method == "POST":
        try:
            uid = g.user["id"]
            batch_name = request.form.get("batch_name", "").strip()
            variety = request.form.get("variety", "Bold").strip() or "Bold"
            input_weight = float(request.form["input_weight"])
            moisture = float(request.form["moisture"])
            shelling_rate = float(request.form["shelling_rate"])
            broken_share = float(request.form["broken_share"])
            residual_rate = float(request.form["residual_rate"])

            if not batch_name:
                raise ValueError("Please enter a batch name.")
            if input_weight <= 0:
                raise ValueError("Input weight must be greater than zero.")
            if not 0 <= moisture <= 100:
                raise ValueError("Moisture must be between 0 and 100.")
            if not 0 <= shelling_rate <= 100 or not 0 <= broken_share <= 100 or not 0 <= residual_rate <= 100:
                raise ValueError("Percentages must be between 0 and 100.")
            if shelling_rate + residual_rate > 100:
                raise ValueError("Kernel recovery assumption plus residual rate cannot exceed 100%.")

            kernel_total = input_weight * shelling_rate / 100
            broken_kernels = kernel_total * broken_share / 100
            whole_kernels = kernel_total - broken_kernels
            residual = input_weight * residual_rate / 100
            shells = input_weight - kernel_total - residual
            recovery = shelling_rate

            image_filename = None
            image = request.files.get("kernel_image")
            if image and image.filename:
                if not allowed_file(image.filename):
                    raise ValueError("Upload a PNG, JPG, JPEG or WEBP image.")
                safe_name = secure_filename(image.filename)
                unique_name = f"u{uid}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{safe_name}"
                image.save(UPLOAD_DIR / unique_name)
                image_filename = unique_name

            with get_db() as conn:
                cursor = conn.execute("""
                    INSERT INTO batches (
                        user_id, batch_name, variety, input_weight, moisture, shelling_rate,
                        broken_share, residual_rate, whole_kernels, broken_kernels,
                        shells, residual, recovery, image_filename, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    uid, batch_name, variety, input_weight, moisture, shelling_rate,
                    broken_share, residual_rate, whole_kernels, broken_kernels,
                    shells, residual, recovery, image_filename,
                    datetime.now().strftime("%Y-%m-%d %H:%M")
                ))

                if image_filename:
                    try:
                        batch_pred = predict_groundnut_image(UPLOAD_DIR / unique_name)
                        conn.execute(
                            """
                            INSERT INTO ai_analyses (
                                user_id, sample_label, image_filename, predicted_class, confidence, probabilities_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                uid,
                                f"Batch: {batch_name}",
                                unique_name,
                                batch_pred["predicted_class"],
                                batch_pred["confidence"],
                                json.dumps(batch_pred["probabilities"]),
                                datetime.now().strftime("%Y-%m-%d %H:%M"),
                            ),
                        )
                    except Exception:
                        pass

                batch_id = cursor.lastrowid

            flash("New batch created successfully.", "success")
            return redirect(url_for("batch_detail", batch_id=batch_id))

        except (ValueError, KeyError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("new_batch"))

    return render_template("new_batch.html")


@app.route("/batches")
@login_required
def batch_history():
    with get_db() as conn:
        batches = conn.execute(
            "SELECT * FROM batches WHERE user_id = ? ORDER BY id DESC", (g.user["id"],)
        ).fetchall()
    return render_template("history.html", batches=batches)


@app.route("/batches/<int:batch_id>")
@login_required
def batch_detail(batch_id):
    uid = g.user["id"]
    with get_db() as conn:
        batch = conn.execute(
            "SELECT * FROM batches WHERE id = ? AND user_id = ?", (batch_id, uid)
        ).fetchone()
        ai_record = None
        if batch and batch["image_filename"]:
            ai_record = conn.execute(
                "SELECT * FROM ai_analyses WHERE image_filename = ? AND user_id = ? ORDER BY id DESC LIMIT 1",
                (batch["image_filename"], uid)
            ).fetchone()
    if not batch:
        flash("Batch not found.", "error")
        return redirect(url_for("batch_history"))
    return render_template("batch_detail.html", batch=batch, ai_record=ai_record)


@app.route("/batches/<int:batch_id>/delete", methods=["POST"])
@login_required
def delete_batch(batch_id):
    uid = g.user["id"]
    with get_db() as conn:
        batch = conn.execute(
            "SELECT * FROM batches WHERE id = ? AND user_id = ?", (batch_id, uid)
        ).fetchone()
        if batch:
            if batch["image_filename"]:
                image_path = UPLOAD_DIR / batch["image_filename"]
                if image_path.exists():
                    image_path.unlink()
            conn.execute("DELETE FROM batches WHERE id = ? AND user_id = ?", (batch_id, uid))
            flash("Batch deleted.", "success")
    return redirect(url_for("batch_history"))


@app.route("/reports")
@login_required
def reports():
    uid = g.user["id"]
    with get_db() as conn:
        batches = conn.execute(
            "SELECT * FROM batches WHERE user_id = ? ORDER BY id DESC", (uid,)
        ).fetchall()
        summary = conn.execute("""
            SELECT COUNT(*) AS count, COALESCE(SUM(input_weight),0) AS input_total,
                   COALESCE(SUM(whole_kernels),0) AS whole_total,
                   COALESCE(SUM(broken_kernels),0) AS broken_total,
                   COALESCE(AVG(recovery),0) AS avg_recovery
            FROM batches WHERE user_id = ?
        """, (uid,)).fetchone()
    return render_template("reports.html", batches=batches, summary=summary)


@app.route("/export-csv")
@login_required
def export_csv():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM batches WHERE user_id = ? ORDER BY id DESC",
            (g.user["id"],)
        ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Batch Code", "Batch Name", "Variety", "Input Weight (kg)",
        "Moisture (%)", "Recovery (%)", "Whole Kernels (kg)",
        "Broken Kernels (kg)", "Shells (kg)", "Residual (kg)",
        "Estimated Value (INR)", "Created At"
    ])

    for b in rows:
        est_value = (b["whole_kernels"] * 110.0) + (b["broken_kernels"] * 65.0)
        writer.writerow([
            f"NY-{b['id']:04d}",
            b["batch_name"],
            b["variety"],
            f"{b['input_weight']:.2f}",
            f"{b['moisture']:.1f}",
            f"{b['recovery']:.1f}",
            f"{b['whole_kernels']:.2f}",
            f"{b['broken_kernels']:.2f}",
            f"{b['shells']:.2f}",
            f"{b['residual']:.2f}",
            f"{est_value:.2f}",
            b["created_at"]
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=nutriyield_batch_report.csv"}
    )


@app.route("/ai-analysis", methods=["GET", "POST"])
@login_required
def ai_analysis():
    uid = g.user["id"]
    result = None
    if request.method == "POST":
        sample_label = request.form.get("sample_label", "").strip()
        image = request.files.get("groundnut_image")

        if not image or not image.filename:
            flash("Please select a groundnut image to analyze.", "error")
            return redirect(url_for("ai_analysis"))

        if not allowed_file(image.filename):
            flash("Invalid file format. Please upload JPG, PNG, or WEBP.", "error")
            return redirect(url_for("ai_analysis"))

        safe_name = secure_filename(image.filename)
        unique_name = f"ai_u{uid}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{safe_name}"
        save_path = UPLOAD_DIR / unique_name
        image.save(save_path)

        try:
            pred = predict_groundnut_image(save_path)
            result = {
                **pred,
                "image_filename": unique_name,
            }
            with get_db() as conn:
                conn.execute(
                    """
                    INSERT INTO ai_analyses (
                        user_id, sample_label, image_filename, predicted_class, confidence, probabilities_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uid,
                        sample_label or safe_name,
                        unique_name,
                        pred["predicted_class"],
                        pred["confidence"],
                        json.dumps(pred["probabilities"]),
                        datetime.now().strftime("%Y-%m-%d %H:%M"),
                    ),
                )
            flash(f"AI Classification Complete: {pred['predicted_class']} ({pred['confidence']}% confidence)", "success")
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "error")

    with get_db() as conn:
        history = conn.execute(
            "SELECT * FROM ai_analyses WHERE user_id = ? ORDER BY id DESC LIMIT 15", (uid,)
        ).fetchall()

    return render_template("ai_analysis.html", result=result, history=history)


@app.route("/admin")
@admin_required
def admin_panel():
    with get_db() as conn:
        system_stats = {
            "total_users": conn.execute("SELECT COUNT(*) AS c FROM users WHERE is_admin = 0").fetchone()["c"],
            "total_batches": conn.execute("SELECT COUNT(*) AS c FROM batches").fetchone()["c"],
            "total_tonnage": conn.execute("SELECT COALESCE(SUM(input_weight), 0) AS s FROM batches").fetchone()["s"],
            "total_scans": conn.execute("SELECT COUNT(*) AS c FROM ai_analyses").fetchone()["c"],
        }
        users = conn.execute("""
            SELECT u.id, u.full_name, u.email, u.is_admin, u.created_at,
                   COUNT(DISTINCT b.id) AS batch_count,
                   COUNT(DISTINCT a.id) AS scan_count
            FROM users u
            LEFT JOIN batches b ON b.user_id = u.id
            LEFT JOIN ai_analyses a ON a.user_id = u.id
            WHERE u.is_admin = 0
            GROUP BY u.id
            ORDER BY u.id ASC
        """).fetchall()
        recent_batches = conn.execute("""
            SELECT b.*, u.full_name AS operator_name
            FROM batches b
            LEFT JOIN users u ON b.user_id = u.id
            ORDER BY b.id DESC LIMIT 10
        """).fetchall()
    return render_template(
        "admin.html",
        system_stats=system_stats,
        users=users,
        recent_batches=recent_batches
    )


@app.errorhandler(413)
def file_too_large(error):
    flash("Image is too large. Maximum upload size is 5 MB.", "error")
    return redirect(url_for("new_batch"))


init_db()

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)