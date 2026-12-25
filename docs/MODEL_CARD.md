# Model card · FraudShield AI

**Purpose:** transaction-level risk estimation for an educational analyst-review demonstration. Not production payment decisioning.

**Training data:** 40,000 reproducibly generated synthetic records with probabilistic labels, class imbalance, feature overlap and a mild simulated temporal shift. The synthetic generator is not an empirical model of criminal behavior. A custom CSV can substitute compatible authorized data.

**Algorithms:** scaled logistic regression, random forest, histogram gradient boosting, scaled MLP neural network, Isolation Forest, logistic stacking meta-model. The stack is selected as the demonstration architecture rather than asserted to outperform every baseline.

**Separation:** base models trained on earliest 60%; meta-model fitted on next 15%; review threshold tuned on next 10%; final 15% held out for evaluation. Isolation Forest sees only legitimate training examples. No random oversampling or SMOTE before partitioning. The MLP uses internal early stopping from the training partition only.

**Evaluation:** 6,000 final synthetic holdout transactions. AP 0.38195, ROC-AUC 0.83248, 201 TP, 657 FP, 136 FN, 5,006 TN at the capacity-constrained review threshold; 59.64% recall and 23.43% precision. Logistic baseline has AP 0.38197. AP is average precision, not trapezoidal PR integral. A constant-score baseline has AP equal to holdout prevalence (5.62%).

**Probability:** stack uses a separate calibration split, but no guarantee of calibration under shift. Brier score and quantile reliability plots are included.

**Policy:** minimize assumed cost of false positives and missed fraud under a review-capacity constraint on policy-validation observations. Review recommendations are advisory; priority band is not a claim of confirmed fraud. Changing costs or capacity changes the chosen threshold.

**Explanation:** individual raw-feature reference substitution, including recomputation of derived features, gives local non-additive sensitivity in percentage points. Replacing one feature can generate atypical combinations; interpretation should be cautious. Global importance is single holdout-subset permutation; correlated variables and conditional count corrections affect estimates.

**Limitations:** no real data, authentic customer event histories, device networks, delayed label modeling, protected-class data, fairness testing, adversarial stress testing, uncertainty intervals, external model validation, or production security. No third-party LLM; case summaries are deterministic and bounded by model outputs. Drift comparisons require adequate representative samples. Analyst feedback may be biased or incomplete and is not fed directly into retraining.

**Operational controls needed:** real authorized and de-identified data; temporal backtesting including delayed labels; calibrated thresholds and review-capacity controls; independent validation, role-based access, secure persistence, monitoring, versioned deployment, audit and rollback; human appeals/review; documented data retention and model governance.
