# Engineering guide

## Problem and boundaries

An analyst needs to decide which payment authorizations deserve review, retain the decision context and examine the evidence after an outcome is known. The project supports interactive scoring, a work queue, back-office CSV analysis and repeatable model experiments. PaySim simulates mobile money transactions. The local fixture is a separate generator intended for software testing. A real payment processor would require consent, privacy controls, operational controls, ground truth and validation on its own traffic.

## Architecture and data flow

The active Colab export uses simulation hour, payment type and requested amount. It removes the balance feature family before fitting the selector, scaler or model. The original research release uses opening balances. PaySim's publisher flags the provenance of all balance columns because of fraud cancellation. [Measured comparison](BALANCE_FREE_RESULTS.md) · [Original audit](MODEL_AUDIT.md)

```mermaid
flowchart TD
  P[Public PaySim on Kaggle] --> C[Hosted notebook on CPU]
  C --> D[Sample and validate]
  D --> F[Chronological folds and held-out splits]
  F --> M[Select threshold and export models]
  M --> Z[Trusted model ZIP]
  Z --> I[Local CLI verifies artifact and reference scores]
  I --> A[Versioned local model directory]
  U[Single input / CSV / simulated stream] --> V[Input validation and feature engineering]
  A --> S[Lazy inference engine]
  V --> S
  S --> L[(SQLite ledger)]
  L --> R[Investigation notes and outcomes]
  R --> L
  L --> H[Streamlit dashboards]
  S --> T[Timings and structured logs]
  T --> H
```

Streamlit reruns a view after widget interaction. Forms group edits into one submission. Session state holds temporary results and live controls. An active version pointer selects a model directory, and the database stores decisions with their version and threshold. Read-only reference files and model pairs are cached. Dynamic queries read current records.

## Dataset dictionary

| PaySim field | Type | Role and interpretation |
|---|---|---|
| step | integer | Simulation hour starting at one. Defines chronological splits and feeds cyclical hour features. |
| type | categorical string | PAYMENT, TRANSFER, CASH_OUT, CASH_IN or DEBIT. Converted to five fixed indicator columns. |
| amount | numeric | Requested value in simulator units. Both releases can use the log amount. The original release also computes an origin fraction. |
| nameOrig | string ID | Origin account identifier. Excluded to reduce identity memorization. |
| oldbalanceOrg | numeric | Origin opening balance. Used only in the original research release, including for its amount ratio and full-balance indicator. |
| newbalanceOrig | numeric | Origin balance after execution. Excluded because authorization precedes settlement. |
| nameDest | string ID | Destination account identifier. Excluded. |
| oldbalanceDest | numeric | Destination opening balance. Used only in the original research release. A zero can reflect simulator bookkeeping, particularly for merchants. |
| newbalanceDest | numeric | Destination closing balance. Excluded as post-event information. |
| isFraud | binary integer | Simulator's fraud outcome. Provides supervised labels and evaluation targets. |
| isFlaggedFraud | binary integer | Existing simulator control flag. Excluded to prevent dependence on a prior rule and its availability. |

Inputs are finite, nonnegative and bounded at one trillion currency units. Step accepts integers 1 through 1,000,000. Type is normalized to uppercase. The notebook counts missing values, exact sampled duplicates, discarded rows, quantiles and IQR outliers. It samples before deduplication and drops invalid or unlabelled sampled rows. An extreme but valid payment remains eligible. A large amount alone cannot establish fraud.

## Sampling, preprocessing and fitting

A fixed random generator makes an independent 8% inclusion decision across the full source in 100,000-row chunks. This bounds cloud memory and preserves prevalence in expectation. Dates for the 65/17/18 split are whole simulation hours, so records from a boundary hour stay together. The reported split sizes may deviate from these percentages because hours have different transaction volumes. Account identifiers may recur across time. Generalization to wholly unseen account populations needs a separate grouped experiment.

Both experiments can use log(1 + amount), sine and cosine of hour, and fixed type indicators. Only the original experiment used log opening balances, capped origin fraction, origin depletion and empty destination. The fraction uses amount/(opening balance + 1) capped at ten. Full depletion requires a positive opening balance and a difference within 0.01.

Within each training fold, SelectPercentile uses the F statistic to retain 85% of engineered features. StandardScaler learns training means and standard deviations. These transforms repeat on the final training partition, then remain fixed for validation, testing and local inference. Clipping, a log transform and bounded trees reduce sensitivity to extreme scale. The report lists retained feature names for each model.

The notebook compares two chronological CV folds per setting, then refits the winning setting on training data. Logistic C is 0.2 or 1.0. Forest depth is 6 or 10. Boosted tree depth is 3 or 5. Inverse-frequency weights or the training negative/positive ratio emphasize rare fraud. Synthetic oversampling is omitted because fractional one-hot categories and interpolated balance indicators need a domain-specific sampler. Validation and test prevalence remain observational.

## Models and decision economics

**Prior baseline.** DummyClassifier assigns the positive training prevalence to every request. Its ranking has no discrimination. Threshold tuning on a constant score can select every request for review. A second useful mental baseline is always predicting genuine, whose accuracy equals the genuine fraction.

**Logistic Regression.** The score is sigmoid(b + Σ wⱼzⱼ), where sigmoid(a) = 1/(1 + exp(−a)). Weighted log loss penalizes a confident wrong answer, and L2 regularization shrinks coefficients. C is inverse regularization strength. Signed contributions wⱼzⱼ sum with the intercept to the log-odds. The resulting score can require calibration on deployment data.

**Random Forest.** Each tree trains on a bootstrap sample and a random subset of split candidates. Impurity reduction chooses splits. Each leaf estimates a weighted class proportion. The forest averages those estimates across 64 trees. Depth and minimum leaf size bound memory and reduce variance. For one decision, sum parent-to-child changes in positive probability along each path and average across trees. This telescopes from the mean root to the predicted probability.

**XGBoost.** The ensemble adds shallow trees to a margin F. At boosting round t, Fₜ = Fₜ₋₁ + ηfₜ. Gradient and curvature of logistic loss guide split gains and regularized leaf weights. A positive-class multiplier adjusts the training objective. The score is the sigmoid of the final margin. Native TreeSHAP decomposes this margin into a bias term and per-feature contributions. TreeSHAP is computed through the CPU booster, which avoids a separate local SHAP runtime.

**Threshold policy.** Validation maximizes F2 = 5PR/(4P+R), which gives recall more weight. The original model recommendation compared validation AP, validation F1 and then latency. The revised protocol prefers XGBoost on an AP and F1 tie within 1e-12. Balance-free XGBoost won on validation AP alone. The lab displays each saved operating point and a separate exploratory threshold sweep. A score at or above the classification cutoff produces a Flag. Below it the elevated risk cutoff separates Review from Allow.

**Evaluation.** TP means caught fraud, FP means a genuine payment flagged, FN means missed fraud and TN means a genuine payment passed. Precision = TP/(TP+FP), recall = TP/(TP+FN), specificity = TN/(TN+FP), accuracy = (TP+TN)/N, and F1 is the harmonic mean of precision and recall. ROC compares recall with false-positive rate across cutoffs. PR compares precision with recall. Average precision and trapezoidal PR area use different integration rules, and both are recorded. Frauds can be scarce enough for a classifier with near-perfect accuracy to miss all of them.

**Cost assumptions.** Missed exposure sums the simulated amounts of false negatives. The scenario also assigns five currency units of review expense per referred transaction. Actual chargeback loss, recovery, customer attrition and analyst staffing need business evidence. Training duration includes search plus final fit. Single-row median latency includes feature computation, preprocessing and scoring over 32 calls in the hosted runtime. Model size includes its fitted preprocessor.

## Database and consistency

```mermaid
erDiagram
    TRANSACTIONS ||--o| ALERTS : generates
    TRANSACTIONS ||--o{ NOTES : records
    TRANSACTIONS {
      integer id PK
      text version
      text model
      text time
      real score
      real threshold
      integer predicted
      integer known
      integer outcome
      integer revision
    }
    ALERTS {
      integer tx_id PK
      text severity
      text status
      text created
    }
    NOTES {
      integer id PK
      integer tx_id FK
      text time
      text status
      text body
    }
    SETTINGS {
      text version PK
      text value
    }
    SEEDS {
      text version PK
    }
```

The executable DDL is `src/schema.sql`. Each transaction retains source, raw request inputs, risk tier, recommended action and review status. Missing opening balances are recorded as SQL NULL. Initialization migrates older ledgers in a transaction. Known source labels and investigator-confirmed outcomes have separate columns. Analytics gives confirmed outcomes precedence. Alerts use a unique transaction key. Scoring and alert insertion commit together. Investigation writes check the revision, update the alert, and append a note in one transaction. Concurrent stale edits receive an explicit retry message. The seed marker and its records also commit together.

The composite index on (version,time) supports the default ledger and time range queries. Another index supports category filtering. Alert status and note history are indexed. SQLite binds user inputs as parameters. Dynamic predicates come from fixed application choices. Short-lived connections close after use. WAL supports concurrent reads with one writer. A sync-managed project directory is convenient for delivery. A production database needs coordinated storage and backups.

## Dashboard behavior

| Page | Input and observable effect |
|---|---|
| Executive overview | Filters by period and type. Aggregates volume, value, known outcomes, predicted flags, risk tiers and unresolved alerts. |
| Real-time prediction | Submitting the form records the selected model, threshold and score. The explanation uses the same version. |
| Batch detection | CSV validation preserves row numbers and per-row errors. Only an explicit save persists valid rows. |
| Live monitoring | A timed fragment runs only while the session is active on the page. Each start cycle is bounded at 250 records. |
| Transaction ledger | Numeric ID, type and status filters drive bounded queries, detail inspection and CSV export. |
| Fraud analytics | Uses up to 5,000 current rows, known outcomes, category comparisons, correlations and missed value. Imported cloud aggregates cover the sampled historical population. |
| Model laboratory | Loads evaluation JSON, curves, operating points and feature importance from the imported bundle. |
| Decision explanations | Shows individual contributions and the baseline in their native units. Different model importance scales require separate interpretation. |
| Investigations | Triage, flag, close, record confirmed outcomes and retain the audit history. |
| Application performance | Tracks process lifetime, host resources, server render durations, database read timings, model loading and inference. |
| Drift monitoring | Compares a fixed reference with up to 1,000 recent decisions for the same version and model. |
| Settings | Persists the active scorer, alert policy, tier cutoffs, simulation interval, density and export limit by model version. |

## Monitoring and performance limits

A monotonic performance counter wraps SQL reads, model loads, predictions and page renders. Rows per second uses successful rows divided by process uptime, including idle time. The lifetime counters and the latest 2,000 call timings serve different windows. P50 appears at five samples, P95 at twenty and P99 at one hundred. Percentiles of mixed batch sizes should be interpreted alongside counts and row sizes. Real resource observations come from psutil. Process RSS includes native allocations. System RAM and CPU include other workloads on the machine.

Rotating structured logs retain severity-relevant events without copying uploaded CSV data. Only recent errors are shown in the UI. The resource ring holds 240 observations. The model cache holds two (version,model) pairs. Scoring uses vectorized operations and limits local inference threads. The local app performs no model fit. Pages stream summaries through SQLite and limit wide result sets. Batch output is held in memory for at most 10,000 rows after chunked inference.

PSI uses reference quantile bins for numeric features and category counts for type. A half-observation smoothing constant avoids log(0). Each bin contributes (recent share − reference share) × log(recent share/reference share). Collection starts at 30 observations per cohort. Large PSI prompts a source and schema investigation. Confirm concept drift using meaningful labels. The fixed reference and simulated traffic can differ by construction.

## Security, deployment and future work

The local launcher binds to 127.0.0.1. Perimeter security depends on the user's machine. There is no credential store or multi-tenant access policy. Only trusted notebook exports may be imported through the CLI. SHA-256 checks catch corruption, and a fixed archive member list and size limit constrain extraction. A matching digest cannot authenticate an untrusted publisher. The importer verifies numerical parity on reference rows before atomically switching the pointer. CSV exports neutralize spreadsheet-formula prefixes in text cells.

For higher volume, move the ledger and audit history to PostgreSQL, place model workers behind an authenticated service, use request IDs and transaction idempotency keys, and feed a bounded queue with backpressure. Evaluate end-to-end latency under representative concurrency. A future streaming design needs deduplication, delayed label reconciliation, trace propagation and queue-age monitoring. Current local actions are explicit submissions. Retrying an externally submitted batch across browser sessions can produce duplicate business events.

Before production use, validate authorization-time availability, calibrate scores, evaluate by subgroup and time, estimate operating costs, monitor alert capacity, define model rollback and establish secure retention. PaySim and generated fixtures cannot establish accuracy on a real gateway. Document any later model result with its source population, sample size, decision threshold and evaluation date.

