# Customer Churn Classifier

[![checks](https://github.com/N4D3RI/customer-churn-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/N4D3RI/customer-churn-classifier/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Flags the bank customers who are about to leave, so there is still time to do something about it.

![Overview](docs/overview.png)

## Results

On 2,000 customers it had never seen, it caught 68 percent of the ones who left. When it raised a flag, it was right 57 percent of the time.

| | Value |
| --- | --- |
| F1 | 0.62 |
| ROC AUC | 0.86 |
| Recall | 0.68 |
| Precision | 0.57 |

## The real problem

Four out of five customers stay. A model that says "nobody is leaving" is 79.6 percent accurate and completely useless.

Untouched, logistic regression fell into that trap. It flagged 138 people when 408 left. It could rank customers by risk just fine; it was simply too cautious to speak up. I tried three ways of correcting that, and all three landed close together. Correcting the imbalance mattered a lot. Which method I used barely did.

## What stood out

* Customers with two products are the safest, with 8 percent leaving.
* All 60 customers with four products left.
* Having a credit card tells you nothing.

## Run it

```bash
git clone https://github.com/N4D3RI/customer-churn-classifier.git
cd customer-churn-classifier
pip install -r requirements.txt

pytest                    # 28 tests, no dataset needed
python run_analysis.py    # needs data/Churn.csv, see Data below
```

[Full writeup](docs/WRITEUP.md) covers the search, the threshold test and how stable the score is.

**Stack:** scikit-learn, pandas, pytest, GitHub Actions

**Data:** 10,000 bank customers, not included here. It is the public bank churn dataset usually shared as Churn_Modelling.csv ([one copy](https://huggingface.co/datasets/An24/Churn_Modelling)). Save it as data/Churn.csv or pass --data. My copy had Tenure missing for 909 rows, which the pipeline fills, so public copies can score slightly differently. Code is [MIT](LICENSE).
