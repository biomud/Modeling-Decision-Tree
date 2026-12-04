"""Reproduce the clinic classification analysis without fitting on test rows."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent
FEATURES = ['lead_time_days', 'prior_no_shows', 'age', 'distance_miles',
            'sms_reminder', 'new_patient', 'appointment_hour']
SEED = 42
ANNUAL_VOLUME = 10000  # Explicit scenario assumption, not a supplied clinic fact.
UPCOMING = {
    'D': dict(zip(FEATURES, [21, 1, 27, 9.5, 0, 1, 15])),
    'E': dict(zip(FEATURES, [3, 0, 61, 2.0, 1, 0, 9])),
}


def decide_appointment(appointment, model):
    """Return overbook for predicted no-show, otherwise hold; never refit."""
    row = pd.DataFrame([{f: appointment[f] for f in FEATURES}])
    return 'overbook' if model.predict(row)[0] == 1 else 'hold'


def evaluate(y, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    value = -60 * int(fp) - 120 * int(fn)
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                accuracy=float(accuracy_score(y, prediction)),
                precision=float(precision_score(y, prediction, zero_division=0)),
                recall=float(recall_score(y, prediction, zero_division=0)),
                total_value=value, per_appointment_value=value / len(y))


def fit_model(data):
    if data.shape != (400, 8) or data.isna().any().any():
        raise ValueError('Expected 400 complete appointments and eight columns.')
    if not set(data.no_show).issubset({'no-show', 'checked-in'}):
        raise ValueError('Unexpected outcome label.')
    x, y = data[FEATURES], data.no_show.eq('no-show').astype(int)
    train, test = train_test_split(np.arange(len(data)), test_size=.30,
                                   stratify=y, random_state=SEED)
    # Choose one small tree up front; do not tune depth/features against the test set.
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, random_state=SEED)
    model.fit(x.iloc[train], y.iloc[train])
    return model, train, test


def main():
    source = ROOT / 'clinic_appointments.csv'
    data = pd.read_csv(source)
    model, train, test = fit_model(data)
    x, y = data[FEATURES], data.no_show.eq('no-show').astype(int)
    test_prediction = model.predict(x.iloc[test])
    baseline = evaluate(y.iloc[test], np.zeros(len(test), dtype=int))
    v1 = evaluate(y.iloc[test], test_prediction)
    train_accuracy = float(accuracy_score(y.iloc[train], model.predict(x.iloc[train])))
    tree = export_text(model, feature_names=FEATURES, decimals=2)
    upcoming = {}
    for name, values in UPCOMING.items():
        row = pd.DataFrame([values])[FEATURES]
        path = []
        leaf = int(model.apply(row)[0])
        for node in model.decision_path(row).indices:
            if node != leaf:
                feature = FEATURES[model.tree_.feature[node]]
                threshold = float(model.tree_.threshold[node])
                operator = '<=' if values[feature] <= threshold else '>'
                path.append(f'{feature} {operator} {threshold:g}')
        upcoming[name] = dict(features=values, decision=decide_appointment(values, model),
                              leaf=leaf, path=path)
    nodes = []
    for node in range(model.tree_.node_count):
        feature_index = model.tree_.feature[node]
        nodes.append(dict(node=node, feature=FEATURES[feature_index] if feature_index >= 0 else 'leaf',
                          threshold=float(model.tree_.threshold[node]) if feature_index >= 0 else None,
                          left=int(model.tree_.children_left[node]), right=int(model.tree_.children_right[node]),
                          train_count=int(model.tree_.n_node_samples[node]),
                          predicted_class=int(model.classes_[model.tree_.value[node][0].argmax()])))
    results = dict(rows=len(data), train_rows=len(train), test_rows=len(test),
                   total_no_shows=int(y.sum()), train_no_shows=int(y.iloc[train].sum()),
                   test_no_shows=int(y.iloc[test].sum()), features=FEATURES,
                   max_depth=3, min_samples_leaf=15, seed=SEED,
                   training_accuracy=train_accuracy, baseline=baseline, v1=v1,
                   annual_volume_assumption=ANNUAL_VOLUME,
                   annual_baseline_value=baseline['per_appointment_value'] * ANNUAL_VOLUME,
                   annual_v1_value=v1['per_appointment_value'] * ANNUAL_VOLUME,
                   annual_improvement=(v1['per_appointment_value']-baseline['per_appointment_value'])*ANNUAL_VOLUME,
                   upcoming=upcoming, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    (out/'tree_rules.txt').write_text(tree)
    pd.DataFrame(nodes).to_csv(out/'tree_nodes.csv', index=False)
    pd.DataFrame([dict(plan='baseline', **baseline), dict(plan='v1', **v1)]).to_csv(out/'test_metrics.csv', index=False)
    predictions = data.copy()
    predictions.insert(0, 'source_row', np.arange(len(data))+2)
    predictions['split'] = np.where(predictions.index.isin(train), 'train', 'test')
    predictions['actual_no_show'] = y
    predictions['v1_no_show'] = model.predict(x)
    predictions['leaf'] = model.apply(x)
    predictions['decision'] = np.where(predictions.v1_no_show == 1, 'overbook', 'hold')
    predictions['baseline_value'] = np.where(y == 1, -120, 0)
    predictions['v1_value'] = np.where((y == 0)&(predictions.v1_no_show == 1), -60,
                             np.where((y == 1)&(predictions.v1_no_show == 0), -120, 0))
    predictions.to_csv(out/'appointment_predictions.csv', index=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    plot_tree(model, feature_names=FEATURES, class_names=['show', 'no-show'],
              filled=True, impurity=False, node_ids=True, precision=1, fontsize=10, ax=ax)
    fig.tight_layout()
    fig.savefig(out/'tree.png', dpi=180)
    plt.close(fig)
    report = f'''# Clinic no-show analysis

Source: course-provided clinic_appointments.csv, 400 past appointments. No calendar
period is given. Outcome: no_show (1 = no-show, 0 = checked-in). There are 91 no-shows.
Random seed 42; stratified 70/30 split gives 280 training rows ({results['train_no_shows']} no-shows)
and 120 test rows ({results['test_no_shows']} no-shows). No missing values.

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
{tree}```

![Training tree](tree.png)

## Held-out evaluation

Positive class = no-show. Matrix layout: actual show/no-show rows and predicted
show/no-show columns, giving [[TN, FP], [FN, TP]].

| Plan | TN | FP | FN | TP | Accuracy | Precision | Recall | Total value | Per appointment |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | {baseline['TN']} | {baseline['FP']} | {baseline['FN']} | {baseline['TP']} | {baseline['accuracy']:.2%} | {baseline['precision']:.2%} | {baseline['recall']:.2%} | ${baseline['total_value']:,} | ${baseline['per_appointment_value']:.2f} |
| v1 | {v1['TN']} | {v1['FP']} | {v1['FN']} | {v1['TP']} | {v1['accuracy']:.2%} | {v1['precision']:.2%} | {v1['recall']:.2%} | ${v1['total_value']:,} | ${v1['per_appointment_value']:.2f} |

Baseline precision is mathematically undefined because it predicts no positives;
the reported 0 follows the explicit zero_division=0 convention.
v1 training accuracy is {train_accuracy:.2%}, versus {v1['accuracy']:.2%} on test.
This split shows no training-over-test accuracy gap indicative of memorization;
one split does not prove future generalization.

## Decisions and value

Use the tree's class prediction: predicted no-show = overbook; predicted show = hold.
The code follows the assigned class rule, without changing it to a cost-tuned probability threshold.

D: **{upcoming['D']['decision']}**, leaf {upcoming['D']['leaf']}; path: {'; '.join(upcoming['D']['path'])}.
E: **{upcoming['E']['decision']}**, leaf {upcoming['E']['leaf']}; path: {'; '.join(upcoming['E']['path'])}.

Value = -60 × FP - 120 × FN. Baseline = {baseline['FP']} × -60 + {baseline['FN']} × -120
= ${baseline['total_value']:,}; v1 = {v1['FP']} × -60 + {v1['FN']} × -120 = ${v1['total_value']:,}.
Improvement is ${v1['total_value']-baseline['total_value']:,} across 120 appointments,
or ${v1['per_appointment_value']-baseline['per_appointment_value']:.2f} per appointment.

**Assume 10,000 appointments/year** (not an observed clinic volume). Applying the
test-average values gives baseline ${results['annual_baseline_value']:,.0f}/year and
v1 ${results['annual_v1_value']:,.0f}/year, an improvement of ${results['annual_improvement']:,.0f}/year.
This projection assumes the same appointment mix and the supplied payoff table.
It excludes implementation costs and is not a measured yearly result.

All quoted metrics refer to held-out test appointments except the explicitly
labeled training accuracy. The row-level CSV permits an independent cost audit.
'''
    (out/'analysis.md').write_text(report)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
