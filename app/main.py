import logging
from typing import Optional

from fastapi import FastAPI, Query
from app.models import LogBatch, LogEntry, DetectionResponse
from app.services.anomaly_detector import AnomalyDetector
from app.services.summarizer import IncidentSummarizer
from app.services.log_store import LogStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Log Anomaly Detection",
    description="Detect anomalous log patterns using embeddings and clustering, with incident summarization",
    version="1.0.0",
)

detector = AnomalyDetector(threshold=0.85)
summarizer = IncidentSummarizer()
store = LogStore()


@app.get("/health")
def health():
    return {
        "service": "ai-log-anomaly-detection",
        "status": "ok",
        **store.stats(),
    }


@app.post("/logs/ingest")
def ingest_logs(batch: LogBatch):
    store.add_logs(batch.logs)
    return {"message": f"Ingested {len(batch.logs)} logs", "total": store.stats()["total_logs"]}


@app.get("/logs")
def get_logs(
    service: Optional[str] = Query(None),
    level: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
):
    logs = store.get_logs(service=service, level=level, limit=limit)
    return {"count": len(logs), "logs": logs}


@app.post("/logs/train-baseline")
def train_baseline(batch: LogBatch):
    count = detector.train_baseline(batch.logs)
    return {"message": f"Baseline trained with {count} log entries"}


@app.post("/detect", response_model=DetectionResponse)
def detect_anomalies(batch: LogBatch):
    store.add_logs(batch.logs)
    results = detector.detect(batch.logs)
    store.add_anomalies(results)

    anomalies = [r for r in results if r.is_anomaly]

    if anomalies:
        alert = summarizer.create_alert(anomalies)
        store.add_alert(alert)
        logger.warning(f"Alert [{alert.severity.value}]: {alert.message}")

    return DetectionResponse(
        total_logs=len(batch.logs),
        anomalies_found=len(anomalies),
        threshold=detector.threshold,
        results=results,
    )


@app.post("/summarize")
def summarize_incident(batch: LogBatch):
    results = detector.detect(batch.logs)
    anomalies = [r for r in results if r.is_anomaly]

    if not anomalies:
        return {"message": "No anomalies detected — nothing to summarize"}

    incident = summarizer.summarize_incident(anomalies, batch.logs)
    store.add_incident(incident)
    return incident


@app.get("/alerts")
def get_alerts():
    alerts = store.get_alerts()
    return {"count": len(alerts), "alerts": alerts}


@app.get("/incidents")
def get_incidents():
    incidents = store.get_incidents()
    return {"count": len(incidents), "incidents": incidents}


@app.get("/anomalies")
def get_anomalies(only_anomalous: bool = Query(True)):
    anomalies = store.get_anomalies(only_anomalous=only_anomalous)
    return {"count": len(anomalies), "anomalies": anomalies}
