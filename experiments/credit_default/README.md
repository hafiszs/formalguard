# UCI Credit Card Default — Dataset & Domain Card

Complete data dictionary, financial domain semantics, and verification rationale for the benchmark dataset used in FormalGuard-XAI's empirical case study.

---

## 1. Dataset Overview & Provenance

- **Name:** Default of Credit Card Clients (Taiwan)
- **Original Source:** UCI Machine Learning Repository (Dataset ID 350, donated by I-Cheng Yeh) via OpenML ID `42477`
- **Observation Window:** Six monthly billing/repayment statements from **April to September**, predicting credit default risk in **October**
- **Dimensions & Split:**
  - Full cleaned dataset ([`data/credit_default.csv`](data/credit_default.csv)): **30,000 clients**, **23 integer input features** (`int64`), and **1 binary target (`DEFAULT`)**
  - Holdout test split ([`data/credit_default_test.csv`](data/credit_default_test.csv)): **6,000 clients** (`20%` stratified holdout from [`01_prepare_and_train.py`](01_prepare_and_train.py), leaving `24,000` rows for training)
  - Empirical base rate: **22.12%** `DEFAULT (1)` / **77.88%** `PAID (0)`

---

## 2. Target Variable Semantics (`DEFAULT`)

> [!NOTE]
> In credit risk and banking terminology, **`DEFAULT`** means **failure to pay a required debt obligation** (*loan default* / delinquency), not a software "default value".

| Value | Class Name | Financial Meaning |
|---:|---|---|
| `0` | `PAID` | Client pays on time / does not default in the following month (low risk). |
| `1` | `DEFAULT` | Client defaults on payment in the following month (high-risk / adverse outcome). |

---

## 3. Complete 23-Feature Data Dictionary

All 23 features are `int64` in [`data/credit_default.csv`](data/credit_default.csv). Empirical bounds below are inferred across all 30,000 rows via `Domain.from_dataframe(...)` in [`assets.py`](assets.py).

### A. Client Profile & Credit Limit (5 Features)

| Feature | Type | Empirical Range | Business Meaning & Codes |
|---|---|---:|---|
| `LIMIT_BAL` | `int` | `10,000 .. 1,000,000` | Approved credit limit (New Taiwan Dollars, NT$). |
| `SEX` | `int` | `1 .. 2` | Client gender (`1` = male, `2` = female). Audited as protected attribute. |
| `EDUCATION` | `int` | `0 .. 6` | Highest education (`1` = graduate school, `2` = university, `3` = high school, `4` = others, `0 / 5 / 6` = unknown/other in original UCI records). |
| `MARRIAGE` | `int` | `0 .. 3` | Marital status (`1` = married, `2` = single, `3` = others, `0` = unknown in original UCI records). |
| `AGE` | `int` | `21 .. 79` | Client age in years. |

### B. Repayment Status History (6 Features, Sep $\rightarrow$ Apr)

Monthly repayment behavior from September (most recent) back to April. *(Note: the original UCI schema jumps directly from `PAY_0` to `PAY_2`; there is no `PAY_1` column.)*

| Feature | Month | Empirical Range | Code Legend |
|---|---|---:|---|
| `PAY_0` | September (most recent) | `-2 .. 8` | `-2` = no consumption / inactive card |
| `PAY_2` | August | `-2 .. 8` | `-1` = paid duly (in full on time) |
| `PAY_3` | July | `-2 .. 8` | `0` = revolving credit (paid minimum / carried balance) |
| `PAY_4` | June | `-2 .. 8` | `1 .. 8` = **payment delayed by 1 .. 8 months** |
| `PAY_5` | May | `-2 .. 8` | |
| `PAY_6` | April | `-2 .. 8` | |

### C. Monthly Bill Statements (6 Features, Sep $\rightarrow$ Apr)

Nominal bill statement balance (NT$) issued for each billing cycle.

| Feature | Month | Empirical Range (NT$) | Interpretation of Sign (`+` / `0` / `-`) |
|---|---|---:|---|
| `BILL_AMT1` | September | `-165,580 .. 964,511` | **`BILL_AMT > 0`:** Normal statement balance owed for that cycle (does **not** by itself mean late payment; lateness is recorded in `PAY_0..PAY_6`). |
| `BILL_AMT2` | August | `-69,777 .. 983,931` | |
| `BILL_AMT3` | July | `-157,264 .. 1,664,089` | **`BILL_AMT == 0`:** Zero bill balance for that billing period. |
| `BILL_AMT4` | June | `-170,000 .. 891,586` | |
| `BILL_AMT5` | May | `-81,334 .. 927,171` | **`BILL_AMT < 0`:** Overpayment or merchant refund exceeding prior charges (positive credit surplus held on the account). |
| `BILL_AMT6` | April | `-339,603 .. 961,664` | |

### D. Previous Payment Amounts (6 Features, Sep $\rightarrow$ Apr)

Actual monetary amount paid by the client (NT$) toward the preceding statement.

| Feature | Month | Empirical Range (NT$) | Meaning |
|---|---|---:|---|
| `PAY_AMT1` | September | `0 .. 873,552` | Payment submitted in September. |
| `PAY_AMT2` | August | `0 .. 1,684,259` | Payment submitted in August. |
| `PAY_AMT3` | July | `0 .. 896,040` | Payment submitted in July. |
| `PAY_AMT4` | June | `0 .. 621,000` | Payment submitted in June. |
| `PAY_AMT5` | May | `0 .. 426,529` | Payment submitted in May. |
| `PAY_AMT6` | April | `0 .. 528,666` | Payment submitted in April. |

---

## 4. Why This Dataset Fits FormalGuard-XAI & Mapping to Audit Tasks

### Suitability for Box-Domain SMT Verification
- **Logically Independent Numerical Attributes:** Unlike geometric datasets (such as Breast Cancer Wisconsin, where `area ≈ pi * radius^2` and `worst >= mean`), monthly bills, revolving credit, interest/fees, refunds, and limits do not satisfy rigid deterministic algebraic identities across columns. As a result, a hyper-rectangular box `Domain` avoids geometrically impossible counterexamples.
- **Exact Integer Arithmetic (`int64`):** All 23 features map cleanly to Z3 `Int` variables without floating-point unit mismatches inside feature domains.

### Mapping Domain Semantics to Formal Verification Tasks
| Audit Script / Tab | Features Audited | Formal Property Checked |
|---|---|---|
| Risk Compliance ([`02_cross_model_audit.py`](02_cross_model_audit.py)) | `PAY_0`, `PAY_2`, `PAY_AMT1` | Severe consecutive delinquency (`PAY_0 >= 3 & PAY_2 >= 3` or `>= 4 & PAY_AMT1 == 0`) must always predict `DEFAULT (1)`. |
| Counterfactual Fairness ([`02_cross_model_audit.py`](02_cross_model_audit.py)) | `SEX` (`1 <-> 2`) vs. other 22 | Two clients identical on all 22 financial/personal attributes must receive identical predictions regardless of `SEX`. |
| Anti-Gaming Robustness ([`02_cross_model_audit.py`](02_cross_model_audit.py)) | `PAY_AMT1` (`+-5,000` NT$) | Small payment reporting shifts around a predicted `DEFAULT` profile must not evade detection into `PAID (0)`. |
| Formal XAI vs. SHAP ([`03_shap_vs_formal.py`](03_shap_vs_formal.py)) | All 23 features | Compare Top-$k$ `shap.TreeExplainer` subsets against certified minimal abductive explanations (`abductive_explanation`). |

---

## 5. Scripts, Execution Order & Generated Artifacts

Cleaned datasets (`data/`) and pretrained classifiers (`models/`) are already checked in, so you can run the audit scripts immediately or regenerate everything from scratch:

| Step | Script / Module | Purpose | Primary Output(s) |
|---:|---|---|---|
| 1 *(optional)* | [`01_prepare_and_train.py`](01_prepare_and_train.py) | Fetch OpenML ID `42477`, rename columns, split 80/20, and train all 4 classifiers | `data/credit_default*.csv`, `models/*.joblib`, `models/metrics.csv` |
| — | [`assets.py`](assets.py) | Shared loader for dataset splits, 23-feature `Domain`, and pretrained models | Imported by audit scripts and [`app.py`](../../app.py) |
| 2 | [`02_cross_model_audit.py`](02_cross_model_audit.py) | Run compliance, `SEX` fairness, robustness, and AXp audits across all 4 models | [`results/cross_model_audit.csv`](results/cross_model_audit.csv) |
| 3 | [`03_shap_vs_formal.py`](03_shap_vs_formal.py) | Test Top-$k$ SHAP sufficiency vs. `abductive_explanation` on 100 holdout clients | [`results/shap_vs_formal_summary.csv`](results/shap_vs_formal_summary.csv), [`results/shap_vs_formal_cases.csv`](results/shap_vs_formal_cases.csv), [`results/shap_vs_formal.png`](results/shap_vs_formal.png) |
| — | [`case_study.ipynb`](case_study.ipynb) | Pre-executed interactive walkthrough with tables, counterexamples, and plots | Executed Jupyter Notebook |

Run from the repository root:

```bash
# Re-run the formal audits using included data & pretrained models
python experiments/credit_default/02_cross_model_audit.py
python experiments/credit_default/03_shap_vs_formal.py

# (Optional) Re-download OpenML dataset and retrain all 4 models from scratch
python experiments/credit_default/01_prepare_and_train.py
```

---

**Navigation:** [Experiments Hub](../README.md) · [Repository Overview (Root)](../../README.md) · [Core Library](../../src/formalguard/README.md) · [API Reference](../../docs/API_REFERENCE.md)
