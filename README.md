# FraudShield AI
**Project description:** End-to-end synthetic credit card transaction fraud detection, real-time risk monitoring, and explainable risk intelligence with an ML ensemble, neural network, anomaly detection, FastAPI, and an analyst dashboard.

FraudShield AI is a runnable educational portfolio project. It combines supervised machine learning, neural-network AI, unsupervised anomaly detection, cost-sensitive risk policy, a FastAPI scoring service, and a responsive fraud analyst dashboard. It does not require an external AI API or any real cardholder information.

## 1. Quick start (macOS / Linux / Windows)
Tested using Python **3.12.16**. Use Python 3.12 for the included model artifact. Existing Python 3.14 environments may require different compatible dependency versions and retraining.

Extract this project folder and open a terminal in it.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
```

Windows activation: `.venv\Scripts\activate`; use `py -3.12 -m venv .venv` if available.

Open:
- **Dashboard:** http://127.0.0.1:8000
- **Interactive API documentation:** http://127.0.0.1:8000/docs
- **Health:** http://127.0.0.1:8000/api/health

The archive includes a trained model, generated data, test metrics and a ready-made holdout batch. The case journal starts empty. To populate it, select **Batch & drift → Score demo sample**; alternatively, score a single transaction or upload your own schema-compatible CSV.

### Docker alternative
If Docker is installed, run `docker compose up --build` from the project directory. Open the same local URL. A named volume persists the case journal. The Docker configuration is included but the container build was not tested in the creation environment.

## 2. Problem statement
Fraud labels are uncommon; high raw accuracy can hide missed fraud. The project estimates the probability a transaction is fraudulent, then creates an actionable review queue subject to review capacity and illustrative cost trade-offs. It never automatically blocks funds or declares a customer guilty.

## 3. Architecture
```
Synthetic transaction CSV / validated custom labelled CSV
        |
Data quality checks + chronological splitting
        |
Feature engineering ──> supervised models (logistic regression,
                         random forest, gradient boosting, MLP neural net)
        |                            |
        └────────────> Isolation Forest (trained on legitimate training rows)
                                     |
                    Stacking logistic meta-model (later calibration split)
                                     |
                      Cost & capacity tuning (policy split)
                                     |
                    Evaluation (untouched chronological holdout)
                                     |
                      Versioned joblib artifact + JSON report
                                     |
                  FastAPI scoring / sensitivity explanation / drift
                                     |
                      Dashboard + SQLite case audit journal
```

### Machine learning and AI
- **Logistic regression:** class-weighted, scaled interpretable baseline.
- **Random forest:** class-balanced bagging.
- **Histogram gradient boosting:** nonlinear supervised classification.
- **MLP neural network:** scaled dense network with hidden layers (48, 24); supervised AI classifier.
- **Isolation Forest:** unsupervised anomaly evidence from legitimate training rows only.
- **Stacked ensemble:** logistic meta-model on component outputs from a later, unseen partition; produces probability estimates. Stacking is not a guarantee of superior performance.
- **Explainable AI:** replace-one-feature local sensitivity using typical training values and a grounded, deterministic natural-language case summary. These are not SHAP values or causal explanations, and the summary is not an LLM.
- **Drift monitoring:** finite-bin Population Stability Index against the training distribution. PSI is descriptive, not a proof of model deterioration.
- **Human-in-the-loop:** analyst decisions recorded in the audit journal; feedback does not automatically retrain the model.

## 4. Reproduce training and evaluation
Generate the original dataset:
```bash
python -m fraudshield.data --rows 40000 --seed 73 --output data/transactions.csv
```
Train on the generated source or use the included dataset:
```bash
python -m fraudshield.train --rows 40000 --seed 73 --max-review-rate 0.15
# Equivalent training from a compatible local CSV:
python -m fraudshield.train --csv data/transactions.csv --max-review-rate 0.15
```
Restart the server after training: the model is cached in memory. Training writes `artifacts/model.joblib`, `artifacts/report.json`, and `artifacts/holdout_sample.csv`. Use trusted model artifacts only; joblib can execute code during loading.

Features must be known at transaction time. The input CSV schema is explained in [data dictionary](docs/DATA_DICTIONARY.md). This project does not accept the common anonymized PCA-feature credit card dataset without adapting the feature contract; the schema is designed for behavioral transaction signals. For real authorized datasets, compute rolling history strictly as-of the scored event.

### Evaluation design
| Partition | Rows | Role |
|---|---:|---|
| Train | 24,000 | Fit feature transformations, base classifiers and anomaly model |
| Stack calibration | 6,000 | Fit the meta-model |
| Policy tuning | 4,000 | Choose review threshold and high-priority boundary |
| Final holdout | 6,000 | Report untouched chronological performance |

The model's review threshold is selected by minimizing FP × 8 + FN × 300 **illustrative cost units** with a maximum review fraction of 15% on the policy-validation split. The high-priority boundary is at least the review threshold and the 99th percentile of validation risk. Such a constraint applies only to the validation sample, not future traffic; operational capacity must be enforced separately.

### Actual included run
- 40,000 synthetic transactions; 1,913 fraud labels (4.7825%).
- Final holdout: 6,000 transactions, including 337 fraud labels.
- Average precision (reported as PR-AUC/AP): **0.382**; ROC-AUC **0.832**.
- Accuracy **86.78%**; precision **23.43%**; recall **59.64%**; F1 **0.336**; Brier score **0.04247**. Accuracy is misleading on imbalanced data, so prioritize AP, precision, recall and the review-capacity tradeoff.
- True positives 201; false positives 657; false negatives 136; true negatives 5,006.
- 858 of 6,000 transactions reviewed (14.3%).
- Illustrative test policy cost 46,056 units vs no-review baseline 101,100 units. These are assumed penalties, not actual currency savings.
- Logistic regression narrowly exceeds the ensemble on AP; report both rather than claiming the ensemble is universally better.

See `artifacts/report.json` for the full model comparison, curve points, confusion matrix, calibration bins, importance, and split dates.

## 5. Dashboard workflow
1. **Overview:** case count, open cases, risk distribution, model performance, recent records.
2. **Live fraud monitor:** score a continuous stream of synthetic or authorized test events, watch risk alerts and scoring latency, and open automatically created review cases.
3. **Score transaction:** supply numeric behavioral features; receive estimated probability, risk band, local sensitivities, and a natural-language summary.
4. **Case queue:** open recorded cases, review features, capture dispositions, and inspect status history.
5. **Batch & drift:** score up to 1,000 rows (2 MB maximum); generate distribution shift diagnostics for batches of at least 100 transactions.
6. **Model laboratory:** compare classifiers, PR and ROC curves, reliability curve, confusion matrix, feature importance, and cost policy.

## 6. API interface
Routes are exposed by the application and available in its interactive API documentation. External live ingestion is opt-in and local/private only. Example:
```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"transaction":{"amount":85,"hour":14,"txn_count_1h":1,"txn_count_24h":5,"avg_amount_30d":75,"distance_from_home_km":12,"account_age_days":730,"merchant_risk_score":0.15,"new_device":0,"card_present":1,"international":0,"failed_attempts_24h":0},"save_case":true}'
```

| Method | Route | Function |
|---|---|---|
| GET | /api/health | Model artifact availability |
| GET | /api/schema | Input field contract |
| GET | /api/report | Model evaluation |
| POST | /api/predict | Score and explain one transaction |
| POST | /api/batch | CSV batch scoring and PSI |
| GET | /api/cases | Filtered case list and journal counts |
| GET | /api/cases/{id} | Case, explanation and audit events |
| POST | /api/cases/{id}/review | Update disposition |
| GET | /api/sample | Sample CSV |
| POST | /api/live/demo | Score one server-generated synthetic event |
| POST | /api/live/ingest | Authenticated private event ingestion (disabled by default/public mode) |
| GET | /api/live/events | Cursor-paginated real-time risk feed and operational metrics |

SQLite is created on first use at `data/cases.sqlite3`. Explore its data with the queries in `docs/analytics.sql`. The service reads the `FRAUDSHIELD_DB` and `FRAUDSHIELD_ARTIFACTS` environment variables when provided.

## 7. Project structure
```
CreditCardFraudAI/
  fraudshield/       Data generation, validation, training, inference, API, case store
  web/               Responsive dashboard (HTML/CSS/JS)
  data/              Synthetic training CSV and runtime journal
  artifacts/         Trained model, holdout sample, machine-readable evaluation
  notebooks/         Guided exploratory analysis
  tests/             Unit and API integration tests
  docs/              Data dictionary, model card, SQL analytics
  requirements.txt   Reproducible dependencies
  Dockerfile         Optional container deployment
  compose.yaml       Local Docker Compose configuration
```

## 8. Verification
```bash
python -m unittest discover -s tests -v
```
Tests include live ingestion authentication, strict feature validation, atomic idempotent retries, review queue creation, incremental pagination, public-session isolation, and UI serving. Tests also cover deterministic data generation, input ranges, duplicate IDs, feature leakage, threshold capacity, live-style API scoring, case audit events, batch drift, model-version consistency, and dashboard serving.

## 9. Responsible use
This is an educational, local-only prototype trained on synthetic data. Synthetic patterns and prevalence are not representative of real production fraud. Probabilities and thresholds are not validated on real payment traffic. Local sensitivities are model behaviors, not reasons a person committed fraud. Real deployment requires authorization and data protection, secure authentication/role controls, privacy and payment-data review, real temporal validation, fairness evaluation, robust monitoring, capacity enforcement, independent model governance and formal approval. Do not use the demo to approve, decline or otherwise affect actual payments.

## 10. Deploy the public portfolio demo

The repository includes a Render Blueprint (`render.yaml`) using the Dockerfile and a Free web service plan. Connect this repository to Render and deploy the Blueprint. The container binds to the provider's `PORT` and serves the trained model and UI over HTTP behind the hosting platform's HTTPS endpoint.

Public demo mode (`FRAUDSHIELD_PUBLIC_DEMO=1`) isolates anonymous visitors' temporary case journals and live event feeds using signed, secure browser session cookies. The service limits session journal size, and expires older sessions; the free host's ephemeral filesystem means case records can also disappear on restarts or redeploys. Use synthetic inputs only. This is an educational public demo, not a secure production collection system or a confidential persistent case-management system. The local configuration remains available for single-user localhost use.

## 11. Real-time transaction detection (v1.1)

Open **Live fraud monitor → Start demo traffic**. The browser requests synthetic events at the selected interval (1, 2 or 5 seconds); the server scores each event synchronously using the existing model. The dashboard refreshes the latest event feed incrementally each second while the live page is open. Stop pauses the simulation; leaving the live page also stops synthetic traffic. The mixed demo deliberately injects elevated-risk stress patterns; it is **not** representative of a real fraud rate.

```text
Authorized test event / synthetic simulator
    │  POST event_id + occurred_at + validated numeric features
    ▼
FastAPI → trained ML ensemble, anomaly model and risk policy
    │  score + model version + scoring latency
    ▼
SQLite transaction → idempotent live event journal
    └─ MEDIUM/HIGH → open investigation case + audit entry (atomic)
    │
    └─ GET live feed (sequence cursor) → monitoring dashboard, risk alerts
```

- Each event is scored at arrival; score latency is measured around model evaluation only, not end-to-end network or payment authorization latency.
- The feed tracks total events, review candidates, high-priority alerts, rolling one-minute arrival count and average scoring latency. Live scores are estimates; accuracy/F1 and actual fraud outcomes require observed labels. Existing holdout evaluation remains unchanged.
- Event UUIDs provide retry idempotency. Replaying the identical event returns the original result (HTTP 200); conflicting content on the same UUID returns 409. New events return 201. Medium/high predictions create one review case and audit entry atomically with ingestion; low predictions stay in the feed.
- The feed initially returns the most recent 50 events. Subsequent calls use `after=<cursor>` and page through at most 100 events; `has_more` signals backlog. The public workspace limits live events and cases to 2,000 each and permits at most two synthetic events/second per workspace. Existing local SQLite persists automatically; there is no autonomous background simulator.

### Authenticated local ingestion (optional)

For a private local event producer, generate a random key and start the API from the same shell. **Do not commit the key** or use a shared public demo service.

```bash
export FRAUDSHIELD_INGEST_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
```

To send synthetic traffic, open another terminal in the project, activate its virtual environment, set the same key (using your approved secret-storage method), and run:

```bash
python -m fraudshield.publisher --count 20 --interval 1 --scenario stress
```

The producer sends actual HTTP events to the ingestion endpoint, not fabricated dashboard values. The API's `external` source label means delivered through the private API, **not** verified real banking traffic. `POST /api/live/ingest` requires `Authorization: Bearer <key>` and is disabled when `FRAUDSHIELD_PUBLIC_DEMO=1` or when the key is shorter than 32 characters. Event contract:

- `event_id`: unique opaque UUID generated by the source (never a card/account identifier).
- `occurred_at`: timezone-aware ISO-8601 event timestamp.
- `transaction`: exactly the 12 numeric fields from `/api/schema`, computed as of the event time. Extra fields are rejected. Never send PAN, CVV, names, or other sensitive information.

This is synchronous, local, single-service scoring with a SQLite journal and near-real-time dashboard polling—not Kafka streaming infrastructure or a production payment-network integration. Real payment feeds require an explicitly authorized provider, secure ingress and authenticated read/review APIs, durable queue/stream processing, monitoring, rate limiting, retention policy, payment data and privacy protections, independently validated real-world model, and approved controls. The local inspection endpoints are unauthenticated and must stay on a trusted isolated host; public demo external ingestion remains disabled. The demo never automatically approves, declines, blocks, or holds payments.
