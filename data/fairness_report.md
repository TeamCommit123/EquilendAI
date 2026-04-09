# EquiLend AI - Fairness & Compliance Report

**Generated:** 2026-04-09 15:37:58

---

## 1. EXECUTIVE SUMMARY

| Metric | Value |
|--------|-------|
| **Model F1 Score** | 0.6307 |
| **Model Accuracy** | 0.8495 |
| **AUC-ROC** | 0.8407 |
| **Test Samples** | 2000 |
| **Default Rate** | 21.95% |

---

## 2. MODEL PERFORMANCE

| Metric | Value |
|--------|-------|
| Accuracy | 0.8495 |
| Precision | 0.6835 |
| Recall | 0.5854 |
| F1 Score | 0.6307 |
| AUC-ROC | 0.8407 |

### Confusion Matrix

| | Predicted: GOOD | Predicted: DEFAULT |
|---|---|---|
| **Actual: GOOD** | 1442 | 119 |
| **Actual: DEFAULT** | 182 | 257 |

---

## 3. DISPARATE IMPACT ANALYSIS

**Formula:** Approval Rate(Unprivileged) / Approval Rate(Privileged)  
**Fair Range:** 0.8 - 1.25


### GENDER: ✅ FAIR

| Metric | Value |
|--------|-------|
| Privileged (Male) | 0.180 (18.0%) |
| Unprivileged (Female) | 0.200 (20.0%) |
| **Disparate Impact Ratio** | **1.108** |


### AGE_GROUP: ✅ FAIR

| Metric | Value |
|--------|-------|
| Privileged (Senior) | 0.183 (18.3%) |
| Unprivileged (Young) | 0.201 (20.1%) |
| **Disparate Impact Ratio** | **1.101** |


### INCOME_LEVEL: ✅ FAIR

| Metric | Value |
|--------|-------|
| Privileged (High) | 0.191 (19.1%) |
| Unprivileged (Low) | 0.182 (18.2%) |
| **Disparate Impact Ratio** | **0.954** |


---

## 4. EQUAL OPPORTUNITY ANALYSIS

**Formula:** |TPR(Privileged) - TPR(Unprivileged)|  
**Fair Threshold:** < 0.10


### GENDER: ✅ FAIR

| Metric | Value |
|--------|-------|
| Privileged TPR | 0.565 |
| Unprivileged TPR | 0.618 |
| **Difference** | **0.053** |


### AGE_GROUP: ⚠️ BIAS DETECTED

| Metric | Value |
|--------|-------|
| Privileged TPR | 0.551 |
| Unprivileged TPR | 0.662 |
| **Difference** | **0.111** |


### INCOME_LEVEL: ✅ FAIR

| Metric | Value |
|--------|-------|
| Privileged TPR | 0.594 |
| Unprivileged TPR | 0.571 |
| **Difference** | **0.024** |


---

## 5. TOP 10 FEATURES

| Rank | Feature | Importance |
|------|---------|------------|
| 3 | repayment_history_pct | 0.5136 |
| 1 | monthly_income | 0.2337 |
| 2 | utility_bill_average | 0.2120 |
| 4 | gender_Male | 0.0088 |
| 5 | gender_Non-Binary | 0.0088 |
| 7 | employment_length_8+ years | 0.0082 |
| 8 | employment_length_< 1 year | 0.0077 |
| 6 | employment_length_4-7 years | 0.0073 |

---

## 6. COMPLIANCE CHECKLIST

| Requirement | Status |
|-------------|--------|
| Model Performance | ✅ Complete |
| Disparate Impact | ✅ Complete |
| Equal Opportunity | ✅ Complete |
| Feature Importance | ✅ Complete |

---

## 7. RECOMMENDATIONS

⚠️ **BIAS DETECTED - Action Required**

**Recommendations:**
1. Review and collect more diverse training data
2. Implement fairness constraints during training
3. Use different thresholds for different groups
4. Schedule regular fairness audits (quarterly)
5. Document all mitigation efforts


---

## 8. SIGN-OFF

| Role | Name | Date | Signature |
|------|------|------|-----------|
| Data Science Lead | | | |
| Compliance Officer | | | |
| Business Owner | | | |

---

*Report generated automatically by EquiLend AI Fairness Reporter*
