from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class LogLevel(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogEntry(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    service: str = "unknown"
    level: LogLevel = LogLevel.INFO
    message: str
    metadata: Optional[dict] = None


class LogBatch(BaseModel):
    logs: List[LogEntry]


class AnomalyResult(BaseModel):
    log_id: int
    log_message: str
    anomaly_score: float
    is_anomaly: bool
    cluster_id: int = -1
    nearest_normal: Optional[str] = None


class DetectionResponse(BaseModel):
    total_logs: int
    anomalies_found: int
    threshold: float
    results: List[AnomalyResult]


class AlertSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Alert(BaseModel):
    id: str
    severity: AlertSeverity
    message: str
    anomaly_count: int
    sample_logs: List[str]
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class IncidentSummary(BaseModel):
    incident_id: str
    summary: str
    affected_services: List[str]
    anomaly_count: int
    severity: AlertSeverity
    root_cause_hypothesis: str
    recommended_actions: List[str]
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
