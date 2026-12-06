# Original balance-inclusive PaySim release audit

This report records the decision made for the first Colab export. The second experiment is complete. The workspace now serves balance-free XGBoost and retains the original release for research. [Current results and deployment decision](BALANCE_FREE_RESULTS.md)

## Decision

Use the imported release for a **simulation demonstration**. Keep its recorded default, Logistic Regression. All three trained models and the constant prior remain selectable. XGBoost has the strongest test F1 at its saved operating point. The validation set contains only 51 frauds, all three learned models separate it perfectly, and XGBoost relies heavily on a balance-derived simulator signal. Choosing XGBoost from the test results now would reuse the test set for selection.

The dataset publisher explicitly cautions against using **all four** balance columns because detected fraudulent transactions are cancelled. Both opening balances entered this training run. Excluding the closing balances and target alone therefore leaves a material feature-provenance problem. The evidence establishes a strong simulator shortcut. It does not establish precisely when each opening balance was captured in the release, or how the model would perform in production. [PaySim publisher's data card](https://www.kaggle.com/ealaxi/paysim1/metadata)

## Evidence and reproducibility

The supplied ZIP is 170,775 bytes, SHA-256 `e0945800cac1a09bf43dc9fc8205b5c4489ac3b06c01ce07710e0ad21802645c`. Its release is `1cac37918c8c41ea815b5f730a9d045d`. The importer checked the 13 declared members, their hashes, Python and package compatibility, the feature-source digest, and numerical parity. The installed release preserves the exported files. The source package excludes model binaries and uploaded data.

The [pre-audit workspace notebook](../notebooks/archive/PaySim_Original_Balance_Experiment.ipynb) was recovered byte-for-byte from the previous project package for comparison. The ZIP authenticates its embedded feature source against this workspace. It does not contain a hash of the entire notebook executed in Colab.

The local audit reconciles split sizes and fraud counts with both inspection and historical aggregates. It reconstructs metrics from every saved validation and test confusion matrix and from all 404 test-sweep matrices. It also independently replays the 1,200 exported test examples with all four estimators. Maximum absolute score differences were 0 for the prior, 5.56 × 10⁻¹⁷ or less for Logistic Regression, 0 for the forest and 3.31 × 10⁻⁹ or less for XGBoost using round-trip CSV float parsing. All three learned models flagged the two labelled frauds and passed the 1,198 genuine examples in this subset. The subset came from the test set and contains too few positives to independently validate recall.

Run the checks from the project root. The audit command reads an installed release and its original ZIP. It performs inference only.

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_bundle data\paysim-models.zip
```

## Test results at the saved validation cutoffs

| Model | Cutoff (approx.) | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 | Test AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9999999974355911 | 305 | 0 | 17 | 91,920 | 99.9816% | 100% | 94.7205% | 97.2887% | 0.990706 |
| Random Forest | 0.9530552715572227 | 299 | 0 | 23 | 91,920 | 99.9751% | 100% | 92.8571% | 96.2963% | 0.997518 |
| XGBoost | 0.9996341466903687 | 311 | 0 | 11 | 91,920 | 99.9881% | 100% | 96.5839% | 98.2622% | 0.990717 |

The denominator is **92,242 simulated transactions, including 322 frauds**. Passing every request would already achieve 99.6509% accuracy with zero recall. The forest has the best test AP across cutoffs. XGBoost caught six more frauds than Logistic Regression at the recorded cutoffs, yet its eleven missed payments totalled **80,000,000 simulator currency units**. Monetary exposure and case counts answer different questions. Scores trained with class weights have no demonstrated probability calibration.

As an indication of finite sample size, 311/322 gives a 95% Wilson recall interval of about 94.0–98.1% under independent sampling. Zero observed false alarms in 91,920 negatives gives a one-sided 95% binomial upper bound of approximately 3.26 false alarms per 100,000 genuine transactions. Correlation between linked simulator events limits both calculations. Neither interval describes a live payment network.

## Why the depletion feature is so strong

`empties_origin` equals one when the recorded opening origin balance is positive and the requested amount is within 0.01 currency units of it. The simulator's published fraud-agent code uses the victim's balance to determine transfer amounts, splits large transfers at a limit, and requests cash-out of the mule's balance. This supplies a mechanism for the observed association, including exceptions. The published source illustrates the mechanism; the ZIP does not identify the exact simulator commit that produced the dataset. [PaySim fraud-agent source](https://raw.githubusercontent.com/EdgarLopezPhD/PaySim/master/src/main/java/org/paysim/paysim/actors/Fraudster.java)

- XGBoost reports mean absolute TreeSHAP of **6.9712** for depletion, **83.79%** of the sum across selected features. The next largest value is 0.7163 for log amount. These are margin contributions averaged over the **first 512 time-ordered validation rows** in this release. The share describes this SHAP summary and cannot be interpreted as a percentage of fraud explained.
- The forest assigns 38.61% of impurity importance to depletion and 30.82% to the origin fraction. Logistic coefficient magnitudes use a different scale. The amount, origin balance and amount-to-balance ratio can encode the same relationship after the indicator is removed.
- The fitted scaler saw exactly 328,065 rows. Its mean for the binary indicator implies 262 positive indicator rows in training. The selector's F statistic is about 12.27 million. In the actual replay sample the standalone indicator marked 2/2 frauds and 0/1,198 genuine payments. The full test contingency for this rule is absent from the original ZIP. The cloud replay computes it directly.
- The training aggregates give a further cross-check. With 269 training frauds, 262 indicator hits all falling in the fraud class would give an F statistic of 12,268,861; one genuine hit would lower it to 9,473,705. The stored value is 12,268,848, consistent with all 262 hits being fraud under the fitted implementation's numerical precision. This is an inference from fitted statistics, separate from a direct count of training rows. Direct per-split counts are part of the cloud replay.
- Historical aggregates contain 321 sampled frauds each in TRANSFER and CASH_OUT and zero in PAYMENT, DEBIT and CASH_IN. Linked transfers and cash-outs can reflect one fraud episode. These patterns can transfer poorly to other fraud mechanisms.

## Prediction-time availability

| Field or derived family | Availability and audit decision |
|---|---|
| Requested amount and type | Plausible request-time inputs. Confirm the amount is the requested amount before any reversal and the type is assigned by that point. Retained for the new experiment. |
| Step and cyclic hour | Simulation hour only. Sine and cosine reuse time-of-day patterns. A real service needs a trusted request timestamp and consistent time-zone semantics. The absolute simulation step is excluded from model features. |
| Opening origin and destination balances | A live bank may have point-in-time snapshots, with different latency and destination visibility. The PaySim release's cancellation warning applies to both opening fields. The current exported models use them. The revised model pipeline drops both balances and every derived feature before selection, scaling and fitting. |
| Empty destination, depletion, ratio and log balances | Derive from the same suspect inputs. Destination zero can also represent missing merchant bookkeeping. Removing depletion alone leaves proxy variables. |
| Closing balances | Follow execution and may reflect cancellation. Both are excluded in both experiments. |
| Identifiers, fraud label and rule flag | No identifiers, labels or prior fraud flags enter the fitted input matrix. Labels are used for supervision and evaluation. Identifiers can support an aggregate account-overlap check in Colab. |

The original release uses a five-field CSV contract. The active balance-free release takes amount, type and hour for both single and batch requests. The ledger permits null opening balances. The importer checks the serialized selector and invariance to changes in opening balances. A real authorization service would also need timestamped feature lineage and a request contract validated against its own payment flow.

## Chronology, leakage paths and representativeness

| Partition | Simulation hours | Rows | Frauds | Fraud prevalence |
|---|---:|---:|---:|---:|
| Train | 1–301 | 328,065 | 269 | 0.0820% |
| Validation | 302–369 | 87,902 | 51 | 0.0580% |
| Test | 370–741 | 92,242 | 322 | 0.3491% |

The cohort consists of 508,209 retained rows from a seeded, label-independent 8% draw across 6,362,620 source transactions. The inspection report records zero missing values, rejected rows and exact sampled-row duplicates. Whole hours are disjoint. The notebook groups unique training hours into two forward CV folds, fits the supervised selector and scaler inside each fold, and estimates weights from the training portion. Each final saved scaler's sample count equals the training count. Inspection and historical aggregate tables describe all splits but do not enter model fitting.

The exported split boundaries and pipeline objects support this account. The ZIP lacks the full transaction rows, account IDs, per-fold assignments and the executed notebook itself. It cannot independently prove row-level identity separation, absence of cross-boundary linked events or full-test score parity. Exact sampled-row deduplication does not remove repeated accounts or similar events. A credible follow-up compares unseen accounts or distinct episodes with a later time holdout. The revised notebook records origin/destination account intersections and fold hour bounds and supports full cloud replay.

Test prevalence is about six times validation prevalence. The last simulated day in the sampled history has 18 rows, all labelled fraud. A score that works on that traffic mix needs evaluation on other time periods and independent simulator seeds. The hour cutoffs were derived from unlabeled time quantiles on this retrospective dataset. For a prospective benchmark, freeze dates and the scoring policy before inspecting subsequent outcomes.

## Threshold choice and model preference

The notebook chooses hyperparameters by training-only forward-fold AP. It then maximizes validation F2 over actual unique score thresholds with predictions defined by score ≥ cutoff. The terminal synthetic PR point is excluded from that search. The same 51 positive validation cases are used to tune thresholds and rank models, so the perfect validation classification is optimistic evidence. The original report lacks per-row validation scores; the exact F2 argmax can be independently replayed in Colab.

All three models caught 51/51 validation frauds with 0/87,851 false alarms. Validation AP was 1.0 for Logistic Regression and XGBoost and 0.9999999999999999 for the forest. The original selection rule compared AP, then validation F1, then single-row latency. Logistic Regression measured 12.25 ms, XGBoost 24.06 ms. The forest's AP differs at floating-point precision. None of these differences establishes a meaningful fraud-detection advantage on validation.

The saved XGBoost sweep illustrates cutoff sensitivity: at 0.50 it records 319 TP and 2 FP, at 0.99 it records 319 TP and 0 FP, and at 1.00 it records 0 TP and 0 FP. These are retrospective test observations. The model lab opens on the exact stored operating point, and the exploratory grid is opt-in. The original selected thresholds and reported results are unchanged. For a future **balance-free** release the revised protocol prefers XGBoost only on a validation AP and F1 tie within 1e-12, before inspecting the new test results.

## Why baseline PR area is about 0.50

The constant classifier outputs the training prevalence (0.0008199594592535016). Its ranking contains one tie. On this test set the attainable all-flag point has recall 1 and precision 322/92,242 = **0.0034908176**. Scikit-learn also emits an endpoint at recall 0, precision 1 with no corresponding threshold. Linear interpolation between these points yields **(1 + 0.0034908176)/2 = 0.5017454088**. The exported trapezoidal area is arithmetically correct. The **non-interpolated average precision is 0.0034908176**, the appropriate no-skill reference here. ROC-AUC is 0.5. Validation F2 selected the constant score itself, so this fitted baseline flags every test payment. The always-genuine accuracy comparator is a different operating policy. [Precision–recall curve endpoints](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html) · [Average precision definition](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.average_precision_score.html)

## Follow-up cloud experiment

The revised notebook trains all three candidates and the baseline with a positive allowlist for amount, type and cyclic hour. It also compares three XGBoost feature sets on identical training/validation rows with the same depth, weights and tree count: original features, removal of depletion alone, and removal of the entire balance family. Only the last family is eligible for deployment from the new notebook. A seeded SHAP sample replaces the original first-512 slice. Original-release replay, matched validation ablations and a new export are distinct experiments. The executable steps are in [the cloud guide](CLOUD.md).

A result on the same previously inspected test interval is a retrospective comparison. For a fresh performance claim, freeze the model, threshold and inputs, then evaluate on another simulation run or later independent, point-in-time labelled data. Production recall, false-positive load, calibration and financial savings remain unmeasured.

