import logging
from typing import List, Tuple

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from app.models import LogEntry, AnomalyResult
from app.services.embedding import EmbeddingService

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Detects anomalous log entries using embedding similarity and clustering."""

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.embedding_service = EmbeddingService(dimension=128)
        self._normal_embeddings: np.ndarray = np.array([])
        self._normal_messages: List[str] = []

    def train_baseline(self, logs: List[LogEntry]) -> int:
        """Train the baseline from normal log entries."""
        messages = [log.message for log in logs]
        self._normal_embeddings = self.embedding_service.embed_batch(messages)
        self._normal_messages = messages
        logger.info(f"Trained baseline with {len(messages)} log entries")
        return len(messages)

    def detect(self, logs: List[LogEntry]) -> List[AnomalyResult]:
        """Detect anomalies in a batch of logs."""
        messages = [log.message for log in logs]
        embeddings = self.embedding_service.embed_batch(messages)

        results: List[AnomalyResult] = []

        # Method 1: Similarity-based detection (compare to baseline)
        similarity_scores = self._compute_similarity_scores(embeddings)

        # Method 2: Clustering-based detection (DBSCAN)
        cluster_labels = self._cluster_logs(embeddings)

        for i, (log, sim_score, cluster_id) in enumerate(
            zip(logs, similarity_scores, cluster_labels)
        ):
            # Anomaly score: lower similarity = higher anomaly score
            anomaly_score = 1.0 - sim_score
            is_anomaly = anomaly_score > (1.0 - self.threshold) or cluster_id == -1

            nearest = None
            if is_anomaly and len(self._normal_messages) > 0:
                nearest = self._find_nearest_normal(embeddings[i])

            results.append(
                AnomalyResult(
                    log_id=i,
                    log_message=log.message,
                    anomaly_score=round(anomaly_score, 4),
                    is_anomaly=is_anomaly,
                    cluster_id=int(cluster_id),
                    nearest_normal=nearest,
                )
            )

        return results

    def _compute_similarity_scores(self, embeddings: np.ndarray) -> List[float]:
        """Compute max similarity of each embedding against the baseline."""
        if len(self._normal_embeddings) == 0:
            # No baseline: use inter-log similarity
            return self._compute_inter_similarity(embeddings)

        scores = []
        for emb in embeddings:
            max_sim = 0.0
            for normal_emb in self._normal_embeddings:
                sim = self.embedding_service.cosine_similarity(emb, normal_emb)
                max_sim = max(max_sim, sim)
            scores.append(max_sim)
        return scores

    def _compute_inter_similarity(self, embeddings: np.ndarray) -> List[float]:
        """Compute each log's average similarity to all others."""
        n = len(embeddings)
        if n <= 1:
            return [1.0] * n

        scores = []
        for i in range(n):
            total_sim = 0.0
            for j in range(n):
                if i != j:
                    total_sim += self.embedding_service.cosine_similarity(
                        embeddings[i], embeddings[j]
                    )
            scores.append(total_sim / (n - 1))
        return scores

    def _cluster_logs(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster log embeddings using DBSCAN. Noise points (label=-1) are anomalies."""
        if len(embeddings) < 3:
            return np.zeros(len(embeddings), dtype=int)

        scaler = StandardScaler()
        scaled = scaler.fit_transform(embeddings)

        clustering = DBSCAN(eps=1.5, min_samples=2, metric="cosine")
        labels = clustering.fit_predict(scaled)
        return labels

    def _find_nearest_normal(self, embedding: np.ndarray) -> str:
        """Find the most similar normal log message."""
        best_sim = -1.0
        best_msg = ""

        for i, normal_emb in enumerate(self._normal_embeddings):
            sim = self.embedding_service.cosine_similarity(embedding, normal_emb)
            if sim > best_sim:
                best_sim = sim
                best_msg = self._normal_messages[i]

        return best_msg
