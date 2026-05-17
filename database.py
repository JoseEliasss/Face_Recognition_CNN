import sqlite3
import os
import shutil
import uuid
from datetime import datetime
from PIL import Image

DB_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_db")
DB_PATH   = os.path.join(DB_DIR, "predictions.db")
IMGS_DIR  = os.path.join(DB_DIR, "images")


def init_db():
    os.makedirs(IMGS_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            person_name         TEXT    NOT NULL,
            confidence          REAL    NOT NULL,
            detection_confidence REAL   NOT NULL,
            source_type         TEXT    NOT NULL,
            image_path          TEXT    NOT NULL,
            created_at          TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print(f"  DB      : {DB_PATH}")


def save_prediction(face_crop: Image.Image, person_name: str,
                    confidence: float, detection_confidence: float,
                    source_type: str = "image"):
    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in person_name).strip().replace(" ", "_")
    person_dir = os.path.join(IMGS_DIR, safe)
    os.makedirs(person_dir, exist_ok=True)

    filename   = f"{uuid.uuid4().hex}.jpg"
    image_path = os.path.join(person_dir, filename)
    face_crop.save(image_path, "JPEG", quality=90)

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions "
        "(person_name, confidence, detection_confidence, source_type, image_path, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (person_name, confidence, detection_confidence, source_type,
         image_path, datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()


def get_all_persons():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT person_name, COUNT(*) as count "
        "FROM predictions GROUP BY person_name ORDER BY count DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_predictions(person_name=None, limit=60):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    if person_name and person_name != "All":
        rows = conn.execute(
            "SELECT * FROM predictions WHERE person_name = ? ORDER BY created_at DESC LIMIT ?",
            (person_name, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?",
            (limit,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats():
    conn = sqlite3.connect(DB_PATH)
    total   = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    persons = conn.execute("SELECT COUNT(DISTINCT person_name) FROM predictions").fetchone()[0]
    conn.close()
    return {"total_predictions": total, "unique_persons": persons}


def delete_record(record_id: int):
    """Delete a single prediction row and its image file."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT image_path FROM predictions WHERE id = ?", (record_id,)
    ).fetchone()
    conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()

    if row:
        try:
            if os.path.exists(row[0]):
                os.remove(row[0])
        except Exception:
            pass


def delete_person(person_name: str):
    """Delete all predictions and images for a specific person."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT image_path FROM predictions WHERE person_name = ?",
        (person_name,)
    ).fetchall()
    conn.execute("DELETE FROM predictions WHERE person_name = ?", (person_name,))
    conn.commit()
    conn.close()

    for (img_path,) in rows:
        try:
            if os.path.exists(img_path):
                os.remove(img_path)
        except Exception:
            pass

    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in person_name).strip().replace(" ", "_")
    person_dir = os.path.join(IMGS_DIR, safe)
    try:
        if os.path.isdir(person_dir):
            shutil.rmtree(person_dir, ignore_errors=True)
    except Exception:
        pass


def export_dataset_zip() -> str:
    """
    Zip face_db/images/ (already organised as <person>/<image>.jpg)
    and return the path to the temporary zip file.
    """
    import tempfile, zipfile, pathlib

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip", prefix="face_dataset_")
    tmp.close()

    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
        base = pathlib.Path(IMGS_DIR)
        for img_path in base.rglob("*"):
            if img_path.is_file():
                zf.write(img_path, img_path.relative_to(base.parent))

    return tmp.name


def delete_all():
    """Delete every prediction record and all stored face images."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()

    try:
        if os.path.isdir(IMGS_DIR):
            shutil.rmtree(IMGS_DIR, ignore_errors=True)
        os.makedirs(IMGS_DIR, exist_ok=True)
    except Exception:
        pass
