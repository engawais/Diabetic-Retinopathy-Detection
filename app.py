import os
from functools import wraps

from flask import (
    Flask, render_template_string, request,
    redirect, url_for, session, flash,
)
from werkzeug.utils import secure_filename

from model import load_model, predict_image, CLASS_NAMES

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dr-detection-secret-key")

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "models/efficientnet_dr.pth"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Demo users: username -> (password, role)
USERS = {
    "admin": ("admin123", "admin"),
    "patient": ("patient123", "patient"),
    "staff": ("staff123", "staff"),
}

# Load the trained model if the weights file is available
model, device = None, None
if os.path.exists(MODEL_PATH):
    model, device = load_model(MODEL_PATH)
    print("Model loaded successfully.")
else:
    print("Model weights not found. Run train.py first.")

def login_required(role=None):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "username" not in session:
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("You do not have access to this panel.")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)
        return wrapped
    return decorator

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

LOGIN_PAGE = """
<!doctype html>
<html><head><title>Login | DR Detection</title></head>
<body>
  <h2>Diabetic Retinopathy Detection</h2>
  <p>Sign in to continue</p>
  {% with messages = get_flashed_messages() %}
    {% for message in messages %}<p>{{ message }}</p>{% endfor %}
  {% endwith %}
  <form method="post">
    <input name="username" placeholder="Username" required><br>
    <input name="password" type="password" placeholder="Password" required><br>
    <button type="submit">Login</button>
  </form>
</body></html>
"""

DASHBOARD_PAGE = """
<!doctype html>
<html><head><title>{{ role|title }} Dashboard</title></head>
<body>
  <h2>{{ role|title }} Dashboard</h2>
  <p>Welcome, {{ username }}</p>

  {% if role == "admin" %}
    <p>Total patients, staff members and screening reports are managed here.</p>
  {% elif role == "staff" %}
    <p>Upload retinal images and review patient screening results.</p>
  {% else %}
    <p>Upload your retinal fundus image to check your screening result.</p>
  {% endif %}

  <h3>Eye Analysis</h3>
  <form method="post" action="{{ url_for('predict') }}" enctype="multipart/form-data">
    <input type="file" name="image" accept="image/*" required>
    <button type="submit">Analyze Image</button>
  </form>

  {% if result %}
    <h3>Prediction Result</h3>
    <p>Grade {{ result.grade }}: <strong>{{ result.label }}</strong></p>
    <p>Confidence: {{ result.confidence }}%</p>
    <ul>
      {% for name, value in result.probabilities.items() %}
        <li>{{ name }}: {{ value }}%</li>
      {% endfor %}
    </ul>
  {% endif %}

  <p><a href="{{ url_for('logout') }}">Logout</a></p>
</body></html>
"""

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = USERS.get(username)
        if user and user[0] == password:
            session["username"] = username
            session["role"] = user[1]
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.")

    return render_template_string(LOGIN_PAGE)

@app.route("/dashboard")
@login_required()
def dashboard():
    return render_template_string(
        DASHBOARD_PAGE,
        username=session["username"],
        role=session["role"],
        result=None,
    )

@app.route("/predict", methods=["POST"])
@login_required()
def predict():
    if "image" not in request.files:
        flash("No image selected.")
        return redirect(url_for("dashboard"))

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        flash("Please upload a PNG or JPG retinal image.")
        return redirect(url_for("dashboard"))

    filename = secure_filename(file.filename)
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(image_path)

    if model is None:
        flash("Model weights not found. Please train the model first.")
        return redirect(url_for("dashboard"))

    result = predict_image(model, image_path, device)

    return render_template_string(
        DASHBOARD_PAGE,
        username=session["username"],
        role=session["role"],
        result=result,
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
