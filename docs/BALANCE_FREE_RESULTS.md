# Balance-free release and evaluation audit

## Decision

Ledgerline uses balance-free XGBoost for pre-transaction scoring in the PaySim demonstration. It had the highest validation average precision (AP) of the three eligible models. Its saved cutoff is **0.9573392868041992**. A score equal to the cutoff is flagged. The application also serves Logistic Regression, Random Forest and the constant prior. The original balance-inclusive release is installed for research comparison. Open **Model laboratory → Compare research releases** to inspect both cohorts and their operating points without changing the active model.

## Measured results

Both exports report the same 92,242 later transactions, including 322 simulated frauds. Each row below uses that model's validation-selected cutoff. AP measures ranking across cutoffs. Accuracy, precision, recall and F1 describe that particular cutoff.

| Feature set | Model | Validation AP | Test AP | Accuracy | Precision | Recall | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Logistic Regression | 1.000000 | 0.990706 | 99.9816% | 100.00% | 94.72% | 97.29% | 305 | 0 | 17 |
| Original | Random Forest | 1.000000 | 0.997518 | 99.9751% | 100.00% | 92.86% | 96.30% | 299 | 0 | 23 |
| Original | XGBoost | 1.000000 | 0.990717 | 99.9881% | 100.00% | 96.58% | 98.26% | 311 | 0 | 11 |
| Balance-free | Logistic Regression | 0.033690 | 0.112732 | 99.5349% | 23.12% | 14.29% | 17.66% | 46 | 153 | 276 |
| Balance-free | Random Forest | 0.196743 | 0.206611 | 99.6563% | 52.48% | 16.46% | 25.06% | 53 | 48 | 269 |
| Balance-free | XGBoost | 0.251777 | 0.274330 | 99.6412% | 47.72% | 29.19% | 36.22% | 94 | 103 | 228 |

At the active cutoff, XGBoost flagged 197 payments and passed 91,817 genuine payments. Missed frauds totalled 250,911,200.16 in simulated transaction value. Predicting genuine for every payment would achieve 99.6509% accuracy and catch zero frauds. The 47.72% precision and 29.19% recall describe the review tradeoff more directly.

## Leakage, chronology and thresholds

- **Prediction-time inputs.** The active request supplies simulation hour, payment type and requested amount. The fitted XGBoost uses log amount, cyclical hour and the PAYMENT, TRANSFER and CASH_IN indicators. Closing balances, opening balances, account IDs, fraud labels and existing control flags do not enter the fitted estimator. Missing optional balances remain null in the ledger. Tests varied both balances and omitted them entirely while replaying the same requests.
- **Balance shortcut.** The original model's dominant depletion feature, `empties_origin`, detects when the requested amount exhausts a positive opening balance. In the new export, a standalone depletion rule produced the same test counts as the original XGBoost, with 311 true positives and zero false positives. Matching totals alone cannot identify each individual decision. On identical validation data, matched XGBoost runs achieved AP of 1.000000 with the original features, 0.903623 after removing depletion alone and 0.251777 after removing the entire balance family. The remaining balance features retained substantial information about the simulator's fraud mechanism. [Original evidence and publisher warning](MODEL_AUDIT.md)
- **Chronology.** Training used hours 1–301 (328,065 rows, 269 frauds), validation 302–369 (87,902 rows, 51 frauds) and test 370–741 (92,242 rows, 322 frauds). The two forward folds inside training ended their training periods at hours 106 and 211 and validated on hours 110–211 and 212–301 respectively. Selectors, scaling and model fitting used training rows. Sixteen origin IDs and 15,702 destination IDs occurred in both training and test. This split measures later activity within the simulation and can include returning accounts.
- **Selection.** Hyperparameters were selected by forward-fold AP. The recall-weighted F2 score on validation set each model's threshold. Validation AP ranked the candidates and XGBoost won outright. Only 51 positive cases informed both threshold selection and ranking. Both experiments used the same previously inspected test period. A subsequent untouched time window and independent traffic are still needed for prospective validation.
- **Baseline PR area.** The constant prior ties every test row. Its non-interpolated AP equals the fraud prevalence, 322 / 92,242 = 0.003491. Drawing a straight line to the precision–recall endpoint gives trapezoidal area 0.501745. The apparent half-area comes from interpolation. The dashboard labels both quantities.

## Bundle and database verification

| Trusted archive in `data` | Release | SHA-256 |
|---|---|---|
| `paysim-models.zip` | `1cac37918c8c41ea815b5f730a9d045d` | `e0945800cac1a09bf43dc9fc8205b5c4489ac3b06c01ce07710e0ad21802645c` |
| `paysim-models-no-balances.zip` | `995e8f7bef4b4107bc176bb6e24a0dda` | `630bf6617e2d0007bb4432538db9f032ea875dd4c6cf053c1eef91032ee3bfd0` |

The audits checked archive contents and hashes, runtime compatibility, feature policy, chronological splits, threshold selection and evaluation arithmetic. Both releases share the same historical aggregates and ordered 1,200-row reference sample. Across all four balance-free scorers, local reference scores matched the export within 2.23 × 10⁻¹⁶. XGBoost matched exactly. Full-cohort results above come from the Colab exports. Local replay covered the reference sample and independently checked arithmetic from exported counts.

SQLite initialization preserved the original ledger and investigation history. Integrity and foreign-key checks passed after migration. On initialization the new release had 1,200 reference rows, two labelled frauds and three flags. The database stores the model version and exact threshold alongside each prediction.

## Dashboard and reproducibility checks

Single and batch inference agreed on a CASH_OUT for 1,235,544.92 at hour 555. Both returned **0.9903956055641174**, above the saved threshold. Applying the sigmoid to the TreeSHAP bias and summed contributions reproduced the score within 1.4 × 10⁻⁸. Tests also cover exact cutoff equality, adjacent floating-point scores and additive explanations for the other learned models.

All twelve registered views passed Streamlit's in-process tests. The 56-test suite covered model import and comparison, missing balances, single and batch prediction, stream controls, investigations, explanations, monitoring, database migration and notebook acquisition order. One upstream Altair deprecation warning was recorded. After a visual review of the source, three targeted tests passed for application startup, the overview and explanations. The overview header label now has a calculated 5.31:1 contrast at the lightest end of its background. The full-precision threshold appears on its own line in decision explanations. Browser rendering and process memory require a permitted live launch. The dated status is in the [execution log](../PROGRESS.md).

The revised cloud notebook resolves the PaySim CSV with KaggleHub before launching preparation. A local regression test substitutes a small generated CSV for the download and exercises the actual notebook handoff and preparation script. Both trained exports are already installed. The corrected notebook is available for future cloud reproduction. [Hosted instructions](CLOUD.md)

## Scope of the result

These measurements describe sampled, simulated PaySim payments. Score calibration, realized fraud losses, analyst workload and accuracy on real payments are unmeasured. A real deployment would need representative timestamped requests and outcomes, a prospective evaluation period and a cutoff justified against review capacity and the cost of missed fraud.
