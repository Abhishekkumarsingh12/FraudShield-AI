# Data
The project uses generated synthetic transactions, not actual payment data. Generate a reproducible full CSV:
```bash
python -m fraudshield.data --rows 40000 --output data/transactions.csv
```
The included `artifacts/holdout_sample.csv` contains 500 randomly selected final-holdout transactions. It is useful for batch-scoring demonstrations, not independent model validation or training. The live scoring API ignores labels and IDs from batch files.
