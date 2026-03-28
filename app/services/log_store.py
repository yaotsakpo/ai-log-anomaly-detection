import logging
from typing import List, Optional

from app.models import LogEntry, AnomalyResult, Alert, IncidentSummary

logger = logging.getLogger(__name__)


class LogStore:
    """In-memory log storage. Replace with Elasticsearch in production."""

    def __init__(self):
        self._logs: List[LogEntry] = []
        self._anomalies: List[AnomalyResult] = []
        self._alerts: List[Alert] = []
        self._incidents: List[IncidentSummary] = []

    def add_logs(self, logs: List[LogEntry]) -> int:
        self._logs.extend(logs)
        logger.info(f"Stored {len(logs)} logs (total: {len(self._logs)})")
        return len(self._logs)

    def get_logs(
        self, service: Optional[str] = None, level: Optional[str] = None, limit: int = 100
    ) -> List[LogEntry]:
        results = self._logs
        if service:
            results = [l for l in results if l.service == service]
        if level:
            results = [l for l in results if l.level.value == level]
        return results[-limit:]

    def add_anomalies(self, anomalies: List[AnomalyResult]) -> None:
        self._anomalies.extend(anomalies)

    def get_anomalies(self, only_anomalous: bool = True) -> List[AnomalyResult]:
        if only_anomalous:
            return [a for a in self._anomalies if a.is_anomaly]
        return list(self._anomalies)

    def add_alert(self, alert: Alert) -> None:
        self._alerts.append(alert)

    def get_alerts(self) -> List[Alert]:
        return list(self._alerts)

    def add_incident(self, incident: IncidentSummary) -> None:
        self._incidents.append(incident)

    def get_incidents(self) -> List[IncidentSummary]:
        return list(self._incidents)

    def stats(self) -> dict:
        return {
            "total_logs": len(self._logs),
            "total_anomalies": len([a for a in self._anomalies if a.is_anomaly]),
            "total_alerts": len(self._alerts),
            "total_incidents": len(self._incidents),
        }
