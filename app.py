import os
import io
import uuid
import json
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional, List
import torch
import numpy as np
import cv2

from .schemas import PredictResponse, Prediction, FeedbackRequest, ReportResponse, Evidence
from .storage import init_db, SessionLocal, Case, Feedback
from .ml.model import load_model, prepare_image, CLASS_NAMES
from .ml.gradcam import GradCAM

app = FastAPI(title="MedVision")

# ====================== STATIC FILES ======================
STATIC_DIR = "static"
os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Error: index.html not found in root folder</h1>"

# ====================== CORS ======================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# Load model once
model = load_model()
print("MODEL LAYERS:\n", model)

# ====================== PREDICT ENDPOINT ======================
@app.post("/predict", response_model=PredictResponse)
async def predict(images: List[UploadFile] = File(...), modality: Optional[str] = Form(None)):
    try:
        if len(images) != 3:
            raise ValueError("Exactly three images are required.")

        db = SessionLocal()
        case = Case(image_paths=[], modality=modality, ai_predictions=None, ai_heatmap_paths=[])
        db.add(case)
        db.commit()
        case_id = case.id

        contents_list = []
        probs_list = []
        image_paths = []
        heatmap_urls = []

        for idx, image in enumerate(images):
            contents = await image.read()
            filename = f"{case_id}_{idx}_{image.filename or 'image.jpg'}"
            img_path = os.path.join(STATIC_DIR, filename)
            with open(img_path, "wb") as f:
                f.write(contents)
            image_paths.append(img_path)

            input_tensor = prepare_image(contents)
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.softmax(output, dim=1)[0].cpu().numpy()
            probs_list.append(probs)
            contents_list.append(contents)

        # Average predictions
        average_probs = np.mean(probs_list, axis=0)
        overall_preds = sorted(
            [Prediction(label=CLASS_NAMES[i], score=float(p)) for i, p in enumerate(average_probs)],
            key=lambda x: x.score,
            reverse=True
        )[:5]

        target_idx = np.argmax(average_probs)
        target_class = CLASS_NAMES[target_idx]

        # Generate heatmaps + Evidence
        for idx, contents in enumerate(contents_list):
            try:
                input_tensor = prepare_image(contents)
                target_layer = model
                for part in ['layer4']:
                    target_layer = getattr(target_layer, part, target_layer)

                gradcam = GradCAM(model, target_layer=target_layer)
                raw_heatmap = gradcam(input_tensor, class_idx=target_idx)

                if raw_heatmap is None or np.allclose(raw_heatmap, 0):
                    heatmap_urls.append(None)
                    continue

                heatmap_norm = (raw_heatmap - raw_heatmap.min()) / (raw_heatmap.max() - raw_heatmap.min() + 1e-8)
                high_attention_ratio = float((heatmap_norm > 0.6).mean() * 100)

                key_features = ["Consolidation", "Opacity"]
                if high_attention_ratio > 25:
                    key_features.append("Dense opacities")

                evidence = Evidence(
                    heatmap_summary=f"Strong activation in lung fields ({high_attention_ratio:.1f}% high-attention area)",
                    key_features=key_features,
                    per_image_contributions=[round(float(p[target_idx]), 3) for p in probs_list],
                    clinical_note=f"Model focused on regions commonly seen in {target_class.lower()}. Clinical correlation advised.",
                    attention_strength=round(high_attention_ratio, 1)
                )

                # Save heatmap
                original_img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
                if original_img is None:
                    heatmap_urls.append(None)
                    continue
                if len(original_img.shape) == 2:
                    original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

                h, w = original_img.shape[:2]
                heatmap_resized = cv2.resize(heatmap_norm, (w, h))
                heatmap_uint8 = np.uint8(255 * heatmap_resized)
                heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(original_img, 0.65, heatmap_colored, 0.35, 0)

                heatmap_filename = f"{case_id}_{idx}_heatmap.png"
                heatmap_path = os.path.join(STATIC_DIR, heatmap_filename)
                cv2.imwrite(heatmap_path, cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

                heatmap_urls.append(f"/static/{heatmap_filename}")

                # Attach evidence to top 3 predictions
                if idx == 0:
                    for pred in overall_preds[:3]:
                        pred.evidence = evidence

            except Exception as e:
                print(f"Heatmap {idx+1} failed: {str(e)}")
                heatmap_urls.append(None)

        # Save to DB
        case.image_paths = image_paths
        case.ai_predictions = [p.model_dump() for p in overall_preds]
        case.ai_heatmap_paths = [url.replace("/static/", "") for url in heatmap_urls if url]
        db.commit()
        db.close()

        return PredictResponse(
            case_id=case_id,
            modality=modality,
            predictions=overall_preds,
            heatmap_urls=heatmap_urls
        )

    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise


# Feedback and Report endpoints (unchanged)
@app.post("/feedback")
async def feedback(payload: FeedbackRequest):
    db = SessionLocal()
    fb = Feedback(
        case_id=payload.case_id,
        accepted_label=payload.accepted_label,
        severity=payload.severity,
        notes=payload.notes
    )
    db.add(fb)
    db.commit()
    db.close()
    return {"ok": True, "message": "Feedback stored."}


@app.get("/report/{case_id}", response_model=ReportResponse)
async def get_report(case_id: str):
    db = SessionLocal()
    case = db.query(Case).filter(Case.id == case_id).first()
    fb = db.query(Feedback).filter(Feedback.case_id == case_id).order_by(Feedback.id.desc()).first()
    db.close()

    if not case:
        return ReportResponse(case_id=case_id, image_paths=[], ai={}, human=None)

    ai = {
        "predictions": [Prediction(**p) for p in (case.ai_predictions or [])],
        "heatmaps": [f"/static/{os.path.basename(p)}" for p in (case.ai_heatmap_paths or [])]
    }

    human = None
    if fb:
        human = {
            "accepted_label": fb.accepted_label,
            "severity": fb.severity,
            "notes": fb.notes,
            "created_at": fb.created_at
        }

    return ReportResponse(
        case_id=case_id,
        image_paths=[f"/static/{os.path.basename(p)}" for p in (case.image_paths or [])],
        ai=ai,
        human=human
    )