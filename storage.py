from sqlalchemy import create_engine, Column, String, Float, Integer, JSON, Text
from sqlalchemy.orm import declarative_base, sessionmaker
import os, uuid, json, datetime

Base = declarative_base()
DB_PATH = os.environ.get("DOTL_DB", "sqlite:///data.db")
engine = create_engine(DB_PATH, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Case(Base):
    __tablename__ = "cases"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    image_paths = Column(JSON, nullable=False)  # List of image paths
    modality = Column(String, nullable=True)
    ai_predictions = Column(JSON, nullable=True)  # List of dicts for overall predictions
    ai_heatmap_paths = Column(JSON, nullable=True)  # List of heatmap paths
    created_at = Column(String, default=lambda: datetime.datetime.utcnow().isoformat())

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, autoincrement=True)
    case_id = Column(String, nullable=False)
    accepted_label = Column(String, nullable=False)
    severity = Column(String, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(String, default=lambda: datetime.datetime.utcnow().isoformat())

def init_db():
    Base.metadata.create_all(bind=engine)