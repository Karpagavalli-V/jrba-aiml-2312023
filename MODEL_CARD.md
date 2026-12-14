## 1. What the model does

Malligai Fibernet can use next-month churn estimates to prioritise voluntary retention calls for staff review. The model estimates who might leave. It cannot tell which customers would stay because of a call.

## 2. Data

The stratified split placed 450 cleaned records in training and 150 in testing, including 40 test churners. The model uses tenure, fees, speed, outages, support calls, late payments, plan and payment mode. Each training fold supplies its own median speeds, scaling parameters and categories. Customer identifiers and geography are excluded.

## 3. Results

| Run | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 | 110 | 0 | 40 | 0 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | 105 | 5 | 25 | 15 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 | 78 | 32 | 16 | 24 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 | 104 | 6 | 32 | 8 |
| leakage | 0.993 | 1.000 | 0.975 | 0.987 | 110 | 0 | 1 | 39 |

Balanced logistic regression gives more weight to churners during training. It identified 24 churners against ordinary logistic regression’s 15, while false alarms rose from 5 to 32. Its five-fold training F1 was 0.527 ± 0.055. A ₹50 call costs little compared with ₹8,388 in annual revenue at risk, so the higher recall warrants a supervised pilot. Measure retention and offer costs before estimating savings.

The leakage experiment uses `final_bill_raised`, which can reveal a departure after the outreach decision. Its score is invalid for forecasting.

## 4. Fairness check

Among 68 rural customers, 26.5% left and 36.8% were flagged. Among 82 urban customers, 26.8% left and 37.8% were flagged. Despite similar churn rates, recall was 0.500 for rural customers and 0.682 for urban customers. Differences in support access or missing speed readings could contribute. Check both by group and monitor missed churners over several months before expanding the pilot.

## 5. Limitations and safe use

One small test sample cannot establish future performance. Staff should review recommendations and respect contact preferences. Never automate customer decisions, deny service, raise prices or restrict offers based on these scores or a customer’s location.
