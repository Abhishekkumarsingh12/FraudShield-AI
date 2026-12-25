# Transaction data contract

Every feature is numeric. Historical aggregates must be calculated using events known before or at scoring time; do not use future records or chargeback information. Synthetic history features are independently generated approximations, not reconstructed customer histories.

| Field | Definition | Valid range |
|---|---|---|
| transaction_id | Nonempty, unique training-only identifier | String |
| timestamp | UTC-compatible event timestamp, training only | ISO-8601 |
| amount | Amount in a consistent illustrative unit | 0.01–100,000 |
| hour | Local transaction hour | Integer 0–23 |
| txn_count_1h | Recent transactions in preceding hour | Integer 0–200 |
| txn_count_24h | Recent transactions in preceding 24 hours | Integer 0–1,000; ≥ 1h count |
| avg_amount_30d | Historical mean amount | 0.01–100,000 |
| distance_from_home_km | Distance from customary location | 0–20,000 |
| account_age_days | Age of account | Integer 0–30,000 |
| merchant_risk_score | Historical risk indicator (as-of event) | 0–1 |
| new_device | Device not previously observed | 0/1 |
| card_present | Physical card presented | 0/1 |
| international | Cross-border indicator | 0/1 |
| failed_attempts_24h | Prior failed attempts | Integer 0–100 |
| is_fraud | Confirmed outcome, training only | 0/1 |

Derived model features: log amount, log amount ratio, cyclic sine/cosine of local hour. IDs, timestamps and outcome are not model inputs.

No PAN/card number, CVV, cardholder identity, address, IP, or other sensitive payment information is required. Only the documented scoring features are stored; batch IDs, labels and other extra columns are ignored.
