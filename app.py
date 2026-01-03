import os
from io import BytesIO

import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Import modul custom
import inference
import face_db

app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # untuk dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Utils
# =========================
def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)

# =========================
# Startup
# =========================
@app.on_event("startup")
def startup_event():
    try:
        inference.load_model()
        face_db.init_db()
        print("[startup] Model & DB ready")
    except Exception as e:
        print(f"[startup WARNING] {e}")

@app.get("/")
def read_root():
    return {"message": "Face recognition backend is running"}

# =========================
# Enroll
# =========================
@app.post("/enroll-angle")
async def enroll_angle(
    user_id: str = Form(...),
    angle_type: str = Form(...),
    image: UploadFile = File(...)
):
    try:
        image_bytes = await image.read()

        # Temporary debug: persist the uploaded image to disk
        try:
            debug_dir = os.path.join("data", "debug_enroll")
            os.makedirs(debug_dir, exist_ok=True)

            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            debug_filename = f"{user_id}_{angle_type}_{image.filename}"
            debug_path = os.path.join(debug_dir, debug_filename)
            img.save(debug_path)
            print(f"[debug] saved uploaded image to {debug_path}")
        except Exception as debug_err:
            print(f"[debug warning] failed to save debug image: {debug_err}")
        
        embedding = inference.get_embedding(image_bytes)

        face_db.save_user_embedding(user_id, embedding)

        return {
            "status": "ok",
            "message": f"Angle '{angle_type}' untuk user {user_id} enrolled",
            "user_id": user_id,
            "angle_type": angle_type,
            "embedding_dim": len(embedding),
        }
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/verify")
async def verify_user(
    user_id: str = Form(...),
    image: UploadFile = File(...)
):
    try:
        embeddings = face_db.get_user_embeddings(user_id)
        if not embeddings:
            return {
                "status": "error",
                "user_id": user_id,
                "match": False,
                "message": "User not enrolled / embedding not found",
            }

        image_bytes = await image.read()
        query_emb = np.array(
            inference.get_embedding(image_bytes), dtype=np.float32
        )

        # L2 normalize query
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-12)

        best_similarity = -1.0

        for emb in embeddings:
            db_emb = np.array(emb, dtype=np.float32)
            db_emb = db_emb / (np.linalg.norm(db_emb) + 1e-12)

            sim = float(np.dot(query_emb, db_emb))
            if sim > best_similarity:
                best_similarity = sim

        THRESHOLD = 0.7   # naik dari 0.6 (karena multi-embedding)
        match = bool(best_similarity >= THRESHOLD)

        print(
            f"[VERIFY] user={user_id} "
            f"best_similarity={best_similarity:.4f} "
            f"threshold={THRESHOLD} "
            f"match={match}"
        )

        return {
            "status": "ok",
            "user_id": user_id,
            "match": match,
            "similarity": best_similarity,
            "threshold": THRESHOLD,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Debug
# =========================
@app.get("/users")
def list_users():
    users = face_db.get_all_users()
    return {
        "status": "ok",
        "count": len(users),
        "users": users,
    }

@app.post("/identify")
async def identify_user(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()

        # Embedding query
        query_emb = np.array(
            inference.get_embedding(image_bytes),
            dtype=np.float32
        )
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-12)

        # Ambil semua embedding dari DB
        all_embeddings = face_db.get_all_embeddings()
        if not all_embeddings:
            return {
                "status": "error",
                "match": False,
                "message": "No users enrolled",
            }

        best_user = None
        best_similarity = -1.0

        # Loop per user
        for user_id, embeddings in all_embeddings.items():
            user_best = -1.0

            for emb in embeddings:
                db_emb = np.array(emb, dtype=np.float32)
                db_emb = db_emb / (np.linalg.norm(db_emb) + 1e-12)

                sim = float(np.dot(query_emb, db_emb))
                if sim > user_best:
                    user_best = sim

            # Bandingkan antar user
            if user_best > best_similarity:
                best_similarity = user_best
                best_user = user_id

        THRESHOLD = 0.75   # lebih ketat dari verify
        match = bool(best_similarity >= THRESHOLD)

        print(
            f"[IDENTIFY] best_user={best_user} "
            f"similarity={best_similarity:.4f} "
            f"threshold={THRESHOLD} "
            f"match={match}"
        )

        return {
            "status": "ok",
            "match": match,
            "user_id": best_user if match else None,
            "similarity": best_similarity,
            "threshold": THRESHOLD,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# Run directly
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
