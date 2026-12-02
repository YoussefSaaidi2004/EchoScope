"""Interface web Flask pour le système BUS-UCLM (ANN + U-Net + DQN-RL)."""
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

from inference import BUSPipeline

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("BUS_MODELS_DIR", BASE_DIR / "models"))
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 Mo

_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline():
    """Charge les modèles au premier appel, puis les garde en mémoire."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = BUSPipeline(MODELS_DIR)
    return _pipeline


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    try:
        return jsonify(status="ok", **get_pipeline().info())
    except Exception as exc:  # noqa: BLE001
        return jsonify(status="error", error=str(exc)), 503


@app.post("/api/predict")
def predict():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="Aucune image reçue. Choisis une échographie à analyser."), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify(error="Format non pris en charge. Utilise PNG, JPG, BMP, TIFF ou WebP."), 400

    data = file.read()
    if not data:
        return jsonify(error="Le fichier est vide."), 400

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 503
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Chargement des modèles impossible")
        return jsonify(error=f"Impossible de charger les modèles : {exc}"), 503

    try:
        return jsonify(pipeline.predict(data))
    except UnidentifiedImageError:
        return jsonify(error="Ce fichier n'est pas une image lisible."), 400
    except Exception:  # noqa: BLE001
        app.logger.exception("Erreur pendant l'inférence")
        return jsonify(error="Erreur pendant l'analyse de l'image."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image trop volumineuse (16 Mo maximum)."), 413


if __name__ == "__main__":
    # debug=False : le rechargeur automatique chargerait les modèles deux fois.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
