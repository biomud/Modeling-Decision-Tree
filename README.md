# Clinic no-show decision tree

Repository: https://github.com/biomud/Modeling-Decision-Tree

The model uses one stratified 70/30 split, a depth-3 classification tree and the specified class-based overbooking rule. Read results/analysis.md for the root-first tree rules, confusion matrices, upcoming appointment leaves and annual value scenario.

## Reproduce

Python 3.12 was used. Install the versions in requirements.txt in your Python environment, then:

```bash
python -m pip install -r requirements.txt
python analysis.py
```

On the author's computer, the existing environment is /opt/anaconda3/bin/python.
No data or output is downloaded by the script. The original source is `clinic_appointments.csv`.

## Outputs

[Technical analysis](results/analysis.md) explains the model, assumptions and results.
[Machine-readable results](results/results.json) contains all headline numbers and input checksums.
The results folder also contains row-level predictions, metrics and Python-generated charts.
Running analysis.py regenerates its outputs in results/ and preserves the input dataset.

## Submission

The assignment asks for one PDF: a title page with the student name and repository
link, followed by two content slides. The assignment requires student-authored
slides; any accompanying AI-prepared deck is a review draft, not a claim of compliance
with that authorship requirement. Code and generated chart assistance is allowed.
