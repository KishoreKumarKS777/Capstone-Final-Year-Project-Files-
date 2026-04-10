# Doctor-in-the-Loop Medical Imaging (Interactive Human–AI System)

This is a **full project scaffold** for an interactive medical image classification system where a radiologist can **review, correct, and improve** the AI’s predictions.

## Features
- FastAPI backend
- `/predict` — returns top-k predictions with confidences + Grad-CAM heatmap
- `/feedback` — stores corrections from radiologists
- `/report/{id}` — returns a combined AI + human decision report JSON
- Lightweight web frontend for upload → view → correct → submit feedback
- SQLite storage for cases, predictions, and feedback
- Pluggable PyTorch model (ResNet/ViT). Ships with a ResNet18 example

> **Note:** Model weights are placeholders. Replace the example checkpoint path with your own trained weights, or run training separately and save a checkpoint.

## Quickstart

### 1) Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

### 2) Frontend
Just open `frontend/index.html` in a browser (or serve it with any static server).  
By default it points to `http://localhost:8000`.

## Project Structure
```
doctor_in_the_loop_ai/
├── backend/
│   ├── app.py
│   ├── schemas.py
│   ├── storage.py
│   ├── requirements.txt
│   └── ml/
│       ├── model.py
│       └── gradcam.py
└── frontend/
    ├── index.html
    ├── app.js
    └── styles.css
```

## Notes
- **Security/PHI**: This scaffold is for research/education. For clinical use, add authentication, audit logging, PHI handling, and regulatory safeguards.
- **DG/Generalization**: You can extend training to multi-domain datasets and evaluate out-of-distribution performance to support domain generalization.
- **Continual Learning**: The `/feedback` endpoint stores corrections which you can use in a periodic fine-tuning job (not included here).
```