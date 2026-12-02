from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String

from app.database import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    weather = Column(String(64), nullable=False)
    hour = Column(Integer, nullable=False)
    weekday = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    lighting = Column(String(32), nullable=False)
    visibility = Column(Float, nullable=False)
    temperature = Column(Float, nullable=False)
    wind_speed = Column(Float, nullable=False)
    junction = Column(Boolean, nullable=False, default=False)
    traffic_signal = Column(Boolean, nullable=False, default=False)
    crossing = Column(Boolean, nullable=False, default=False)
    predicted_severity = Column(String(128), nullable=False)