import logging
import uuid
from typing import List
from collections import Counter

from app.models import (
    AnomalyResult,
    LogEntry,
    Alert,
    AlertSeverity,
    IncidentSummary,
)

logger = logging.getLogger(__name__)


class IncidentSummarizer:
    """Summarizes detected anomalies into incidents.
    
    Uses heuristic-based summarization by default.
    Can be extended to use LLM-based summarization.
    """

    ERROR_PATTERNS = {
        "connection": "connectivity",
        "timeout": "timeout",
        "memory": "resource_exhaustion",
        "oom": "resource_exhaustion",
        "disk": "storage",
        "permission": "access_control",
        "auth": "authentication",
        "null": "null_reference",
        "undefined": "null_reference",
        "crash": "application_crash",
        "segfault": "application_crash",
        "deadlock": "concurrency",
        "race": "concurrency",
        "ssl": "security",
        "certificate": "security",
        "dns": "network",
        "socket": "network",
        "503": "service_unavailable",
        "502": "bad_gateway",
        "500": "internal_error",
        "429": "rate_limiting",
    }

    def create_alert(self, anomalies: List[AnomalyResult]) -> Alert:
        """Create an alert from a list of anomalies."""
        count = len(anomalies)

        if count >= 10:
            severity = AlertSeverity.CRITICAL
        elif count >= 5:
            severity = AlertSeverity.HIGH
        elif count >= 2:
            severity = AlertSeverity.MEDIUM
        else:
            severity = AlertSeverity.LOW

        sample_logs = [a.log_message[:200] for a in anomalies[:5]]

        return Alert(
            id=str(uuid.uuid4()),
            severity=severity,
            message=f"Detected {count} anomalous log entries",
            anomaly_count=count,
            sample_logs=sample_logs,
        )

    def summarize_incident(
        self,
        anomalies: List[AnomalyResult],
        logs: List[LogEntry],
    ) -> IncidentSummary:
        """Generate an incident summary from anomalies and their source logs."""
        affected_services = list(
            set(log.service for log in logs if log.service != "unknown")
        )
        if not affected_services:
            affected_services = ["unknown"]

        categories = self._categorize_anomalies(anomalies)
        root_cause = self._determine_root_cause(categories)
        actions = self._recommend_actions(categories)
        severity = self._assess_severity(anomalies)

        top_categories = ", ".join(
            f"{cat} ({count})" for cat, count in categories.most_common(3)
        )

        summary = (
            f"Incident involving {len(anomalies)} anomalous events "
            f"across services: {', '.join(affected_services)}. "
            f"Primary patterns: {top_categories}. "
            f"Highest anomaly score: {max(a.anomaly_score for a in anomalies):.2f}."
        )

        return IncidentSummary(
            incident_id=str(uuid.uuid4()),
            summary=summary,
            affected_services=affected_services,
            anomaly_count=len(anomalies),
            severity=severity,
            root_cause_hypothesis=root_cause,
            recommended_actions=actions,
        )

    def _categorize_anomalies(self, anomalies: List[AnomalyResult]) -> Counter:
        categories: Counter = Counter()
        for anomaly in anomalies:
            msg = anomaly.log_message.lower()
            categorized = False
            for keyword, category in self.ERROR_PATTERNS.items():
                if keyword in msg:
                    categories[category] += 1
                    categorized = True
                    break
            if not categorized:
                categories["unknown"] += 1
        return categories

    def _determine_root_cause(self, categories: Counter) -> str:
        if not categories:
            return "Unable to determine root cause — insufficient data"

        top_category, count = categories.most_common(1)[0]

        cause_map = {
            "connectivity": "Network connectivity issues — possible DNS failure, network partition, or upstream service outage",
            "timeout": "Request timeout pattern — likely caused by downstream service degradation or resource contention",
            "resource_exhaustion": "Resource exhaustion detected — memory or CPU limits being hit, possible memory leak",
            "storage": "Storage subsystem failure — disk space, I/O errors, or storage service degradation",
            "access_control": "Permission/access control failure — possible configuration change or credential expiration",
            "authentication": "Authentication failures — expired tokens, misconfigured auth provider, or credential rotation issue",
            "null_reference": "Null reference errors — application bug, likely triggered by unexpected input or missing data",
            "application_crash": "Application crash detected — segfault or unhandled exception in service code",
            "concurrency": "Concurrency issue — deadlock or race condition detected in application logic",
            "security": "Security-related failure — SSL/TLS certificate issue or security policy violation",
            "network": "Network layer failure — DNS resolution, socket errors, or network infrastructure issue",
            "service_unavailable": "Service unavailability — upstream service returning 503, possible scaling or deployment issue",
            "bad_gateway": "Bad gateway errors — reverse proxy or load balancer cannot reach backend services",
            "internal_error": "Internal server errors (500) — unhandled application exceptions",
            "rate_limiting": "Rate limiting triggered — too many requests hitting service quotas",
        }

        return cause_map.get(
            top_category,
            f"Pattern '{top_category}' detected ({count} occurrences) — requires manual investigation",
        )

    def _recommend_actions(self, categories: Counter) -> List[str]:
        actions = []
        seen = set()

        action_map = {
            "connectivity": ["Check network connectivity and DNS resolution", "Verify upstream service health"],
            "timeout": ["Investigate downstream service latency", "Consider increasing timeout thresholds"],
            "resource_exhaustion": ["Check memory/CPU usage on affected nodes", "Review recent deployments for memory leaks"],
            "storage": ["Check disk usage and I/O metrics", "Verify storage service health"],
            "access_control": ["Review IAM policies and permissions", "Check for recent configuration changes"],
            "authentication": ["Verify auth provider status", "Check credential rotation schedules"],
            "null_reference": ["Review recent code deployments", "Add input validation and null checks"],
            "application_crash": ["Collect core dumps and stack traces", "Roll back recent deployment if applicable"],
            "concurrency": ["Review locking patterns in application code", "Check for connection pool exhaustion"],
            "security": ["Verify SSL certificate expiration dates", "Check security group and firewall rules"],
            "network": ["Run network diagnostic tools (traceroute, dig)", "Check for network policy changes"],
            "service_unavailable": ["Check service scaling configuration", "Verify deployment status"],
            "rate_limiting": ["Review API rate limit configuration", "Implement request queuing or backoff"],
        }

        for category, _ in categories.most_common(5):
            if category in action_map and category not in seen:
                actions.extend(action_map[category])
                seen.add(category)

        if not actions:
            actions = [
                "Review application logs for more context",
                "Check monitoring dashboards for correlated metrics",
                "Escalate to on-call engineering team if unresolved",
            ]

        return actions[:6]

    def _assess_severity(self, anomalies: List[AnomalyResult]) -> AlertSeverity:
        max_score = max(a.anomaly_score for a in anomalies)
        count = len(anomalies)

        if max_score > 0.9 or count >= 10:
            return AlertSeverity.CRITICAL
        elif max_score > 0.7 or count >= 5:
            return AlertSeverity.HIGH
        elif max_score > 0.5 or count >= 2:
            return AlertSeverity.MEDIUM
        return AlertSeverity.LOW
