# Verification record
- Python 3.12.16, scikit-learn 1.8.0 and dependency versions listed in requirements.txt.
- Full 40,000-row training pipeline executed successfully, including holdout evaluation and artifact serialization.
- Ten unit/API integration tests passed using the trained artifact.
- Exploratory notebook code cells executed successfully with the locally available matplotlib package.
- JavaScript syntax checked with Node.js.
- Browser interaction/visual rendering not verified: the installed Chromium executable could not launch because the browser binary was missing.
- Docker build and other operating systems were not tested in this environment.
- Model uses synthetic data only; no production validation or real-world fraud performance claims.
- Deployment update: all 11 unit/API integration tests passed, including public visitor session isolation. Docker image build and hosted runtime are pending deployment verification.

- Repository review: explicit accuracy added for all models from verified confusion counts; the dashboard model laboratory now shows accuracy and F1 together. Unit/API regression tests rerun after change.
