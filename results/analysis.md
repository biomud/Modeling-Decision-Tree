# Clinic no-show analysis

Source: course-provided clinic_appointments.csv, 400 past appointments. No calendar
period is given. Outcome: no_show (1 = no-show, 0 = checked-in). There are 91 no-shows.
Random seed 42; stratified 70/30 split gives 280 training rows (64 no-shows)
and 120 test rows (27 no-shows). No missing values.

## Model and interpretation

One decision tree with all seven available predictors, max_depth=3 and
min_samples_leaf=15. These limits are chosen up front to keep the rules readable
and prevent very small leaves. No scaling is necessary for threshold-based trees.
No feature or hyperparameter was selected using test performance.

The root splits on prior_no_shows at 2.5: three or more prior missed appointments
lead to an overbook prediction. For fewer prior misses, the tree splits on
sms_reminder, then prior_no_shows. The other five candidate predictors do not earn
a split in this tree. These are predictive associations, not causal effects of reminders.

```text
|--- prior_no_shows <= 2.50
|   |--- sms_reminder <= 0.50
|   |   |--- prior_no_shows <= 0.50
|   |   |   |--- class: 0
|   |   |--- prior_no_shows >  0.50
|   |   |   |--- class: 1
|   |--- sms_reminder >  0.50
|   |   |--- prior_no_shows <= 1.50
|   |   |   |--- class: 0
|   |   |--- prior_no_shows >  1.50
|   |   |   |--- class: 0
|--- prior_no_shows >  2.50
|   |--- class: 1
```

![Training tree](tree.png)

## Held-out evaluation

Positive class = no-show. Matrix layout: actual show/no-show rows and predicted
show/no-show columns, giving [[TN, FP], [FN, TP]].

| Plan | TN | FP | FN | TP | Accuracy | Precision | Recall | Total value | Per appointment |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 93 | 0 | 27 | 0 | 77.50% | 0.00% | 0.00% | $-3,240 | $-27.00 |
| v1 | 86 | 7 | 7 | 20 | 88.33% | 74.07% | 74.07% | $-1,260 | $-10.50 |

Baseline precision is mathematically undefined because it predicts no positives;
the reported 0 follows the explicit zero_division=0 convention.
v1 training accuracy is 83.93%, versus 88.33% on test.
This split shows no training-over-test accuracy gap indicative of memorization;
one split does not prove future generalization.

## Decisions and value

Use the tree's class prediction: predicted no-show = overbook; predicted show = hold.
The code follows the assigned class rule, without changing it to a cost-tuned probability threshold.

D: **overbook**, leaf 4; path: prior_no_shows <= 2.5; sms_reminder <= 0.5; prior_no_shows > 0.5.
E: **hold**, leaf 6; path: prior_no_shows <= 2.5; sms_reminder > 0.5; prior_no_shows <= 1.5.

Value = -60 × FP - 120 × FN. Baseline = 0 × -60 + 27 × -120
= $-3,240; v1 = 7 × -60 + 7 × -120 = $-1,260.
Improvement is $1,980 across 120 appointments,
or $16.50 per appointment.

**Assume 10,000 appointments/year** (not an observed clinic volume). Applying the
test-average values gives baseline $-270,000/year and
v1 $-105,000/year, an improvement of $165,000/year.
This projection assumes the same appointment mix and the supplied payoff table.
It excludes implementation costs and is not a measured yearly result.

All quoted metrics refer to held-out test appointments except the explicitly
labeled training accuracy. The row-level CSV permits an independent cost audit.
