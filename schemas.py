from pydantic import BaseModel
from typing import List, Optional, Dict

class Evidence(BaseModel):
    heatmap_summary: str
    key_features: List[str]
    per_image_contributions: List[float]  # scores from the 3 images
    clinical_note: Optional[str] = None
    attention_strength: float  # overall % of high-attention area

class Prediction(BaseModel):
    label: str
    score: float
    evidence: Optional[Evidence] = None   # <-- NEW

class PredictResponse(BaseModel):
    case_id: str
    modality: Optional[str] = None
    predictions: List[Prediction]
    heatmap_urls: List[Optional[str]]

class FeedbackRequest(BaseModel):
    case_id: str
    accepted_label: str
    notes: Optional[str] = None
    severity: Optional[str] = None

class ReportResponse(BaseModel):
    case_id: str
    image_paths: List[str]
    ai: Dict
    human: Optional[Dict]