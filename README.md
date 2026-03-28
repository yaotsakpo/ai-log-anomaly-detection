# ai-log-anomaly-detection

An AI-powered log anomaly detection system built with Python and FastAPI. Ingests log streams, converts them to vector embeddings, detects outliers using similarity analysis and DBSCAN clustering, triggers alerts, and generates incident summaries with root cause hypotheses.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Log Sources  │────▶│  Ingestion   │────▶│  Embedding       │
│  (API/file)   │     │  API         │     │  Service         │
└──────────────┘     └──────────────┘     │  (TF-IDF hash)   │
                                          └────────┬─────────┘
                                                   │
                           ┌───────────────────────┼───────────┐
                           │                       │           │
                    ┌──────▼───────┐      ┌───────▼────────┐  │
                    │  Similarity  │      │    DBSCAN      │  │
                    │  Analysis    │      │    Clustering  │  │
                    │  (vs baseline)│     │    (outlier=-1)│  │
                    └──────┬───────┘      └───────┬────────┘  │
                           │                      │           │
                           └──────────┬───────────┘           │
                                      │                       │
                               ┌──────▼───────┐              │
                               │  Anomaly     │              │
                               │  Results     │              │
                               └──────┬───────┘              │
                                      │                       │
                         ┌────────────┼────────────┐         │
                         │            │            │         │
                  ┌──────▼──┐  ┌─────▼─────┐ ┌───▼────────┐│
                  │  Alert   │  │ Incident  │ │  Log Store ││
                  │  Engine  │  │ Summarizer│ │            ││
                  └─────────┘  └───────────┘ └────────────┘│
                                                            │
```

```
app/
├── main.py                      # FastAPI application
├── models.py                    # Pydantic models
└── services/
    ├── embedding.py             # Vector embedding generation
    ├── anomaly_detector.py      # Anomaly detection (similarity + DBSCAN)
    ├── summarizer.py            # Incident summarization + alerting
    └── log_store.py             # In-memory log storage
```

## Detection Logic

### 1. Embedding Generation
Each log message is converted to a 128-dimensional vector using a hash-based TF approach:
- Tokenize → hash tokens to fixed indices → compute TF scores → L2 normalize

### 2. Similarity-Based Detection
Compare each log embedding against a trained baseline of "normal" logs using cosine similarity. Low similarity = high anomaly score.

### 3. Clustering-Based Detection (DBSCAN)
Logs are clustered using DBSCAN with cosine distance. Points labeled as noise (cluster_id = -1) are flagged as anomalies.

### 4. Combined Scoring
A log is anomalous if:
- Its anomaly score exceeds the threshold (default: 0.85), OR
- DBSCAN labels it as noise

## Tech Stack

- **Framework:** FastAPI
- **ML:** scikit-learn (DBSCAN), NumPy
- **Embeddings:** Local hash-based TF vectors by default (optional: OpenAI via `EMBEDDING_BACKEND=openai`)
- **Models:** Pydantic v2

## How to Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## API Endpoints

| Method | Path                 | Description                              |
|--------|---------------------|------------------------------------------|
| GET    | /health             | Health check + stats                     |
| POST   | /logs/ingest        | Ingest log entries                       |
| GET    | /logs               | Query logs (filter by service, level)    |
| POST   | /logs/train-baseline| Train normal baseline from logs          |
| POST   | /detect             | Detect anomalies in a log batch          |
| POST   | /summarize          | Detect + summarize incident              |
| GET    | /alerts             | View triggered alerts                    |
| GET    | /incidents          | View incident summaries                  |
| GET    | /anomalies          | View detected anomalies                  |

## Example Usage

```bash
# 1. Train baseline with normal logs
curl -X POST http://localhost:8000/logs/train-baseline \
  -H "Content-Type: application/json" \
  -d '{
    "logs": [
      {"service": "api", "level": "info", "message": "Request processed successfully in 45ms"},
      {"service": "api", "level": "info", "message": "User login successful for user_123"},
      {"service": "db", "level": "info", "message": "Query executed in 12ms, 5 rows returned"},
      {"service": "api", "level": "info", "message": "Health check passed"},
      {"service": "worker", "level": "info", "message": "Background job completed successfully"}
    ]
  }'

# 2. Detect anomalies
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{
    "logs": [
      {"service": "api", "level": "info", "message": "Request processed successfully in 50ms"},
      {"service": "api", "level": "error", "message": "FATAL: OOM killer invoked, process terminated"},
      {"service": "db", "level": "error", "message": "Connection timeout after 30s, deadlock detected"},
      {"service": "api", "level": "info", "message": "Health check passed"},
      {"service": "auth", "level": "critical", "message": "SSL certificate expired, all HTTPS connections failing"}
    ]
  }'

# 3. Summarize incident
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "logs": [
      {"service": "api", "level": "error", "message": "Connection refused to database host"},
      {"service": "api", "level": "error", "message": "Timeout waiting for database connection"},
      {"service": "worker", "level": "error", "message": "Memory limit exceeded, OOM kill triggered"}
    ]
  }'

# 4. View alerts and incidents
curl http://localhost:8000/alerts
curl http://localhost:8000/incidents
```

## Real-World Use Cases

- **SRE / On-Call** — Auto-detect unusual error patterns and get instant incident summaries
- **Log Pipeline** — Plug into ELK/Splunk pipelines to flag anomalies before they become outages
- **Post-Mortem** — Feed incident logs to get automated root cause hypotheses
- **Noise Reduction** — Filter routine logs from genuine anomalies to reduce alert fatigue
