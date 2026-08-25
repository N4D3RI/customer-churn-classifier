# Customer Churn Classifier

Beta Bank is losing customers a few at a time, and the marketing arithmetic is simple: keeping an existing customer costs less than winning a new one. So the useful question is not how many will leave, it is *which ones*. This project builds a classifier that reads a customer's profile and flags the ones about to walk.

The brief asked for an F1 of at least 0.59 on data the model had never seen. The final random forest gets 0.6211, with a ROC AUC of 0.8591.

The interesting part is not that number, it is what stood between the first model and it. About 80% of customers stay, and under that 4:1 imbalance an untouched logistic regression scored F1 0.31 while flagging 138 customers out of 408 who actually churned. The model was not bad at understanding risk. It was refusing to speak.

Completed as the Sprint 9 project in the TripleTen Data Science and ML program, and approved on the first submission with no required revisions.

## The data

10,000 rows, one per customer, from `Churn.csv`.

| Column | What it is |
|---|---|
| CreditScore | Credit score |
| Geography | France, Germany or Spain |
| Gender | Male or Female |
| Age | Years |
| Tenure | Years with the bank |
| Balance | Account balance |
| NumOfProducts | Bank products held |
| HasCrCard | Holds a credit card |
| IsActiveMember | Active in the last period |
| EstimatedSalary | Estimated salary |
| Exited | Target. Left is 1, stayed is 0 |

`RowNumber`, `CustomerId` and `Surname` are identifiers and get dropped. They carry no information about behaviour, and a surname column left in a tree model is an invitation to memorise individuals.

One column has gaps: `Tenure` is missing for 909 rows, or 9.1%. Before filling anything I checked whether the absence itself was a signal, because if churners are systematically the ones with missing tenure then imputing the median quietly erases evidence:

| | Churn rate |
|---|---|
| Tenure present | 0.2039 |
| Tenure missing | 0.2013 |

Two tenths of a percentage point apart, and just as flat across the three countries. The gap is noise, so the median fill is safe.

The raw file is TripleTen course material so it is not redistributed here. The scripts read it from `/datasets/Churn.csv` by default.

Churn rate by category, before any modelling:

| NumOfProducts | Churn rate | Customers |
|---|---|---|
| 1 | 0.2771 | 5,084 |
| 2 | 0.0758 | 4,590 |
| 3 | 0.8271 | 266 |
| 4 | 1.0000 | 60 |

That is not a trend, it is a cliff. Customers with two products are the bank's safest group at 7.6%, and every single one of the 60 customers holding four products left. Any linear model is going to struggle to say something that shaped, which turns out to matter later.

Germany churns at 0.3244 against 0.1633 elsewhere. Inactive members churn at 0.2685 against 0.1427. Card holders churn at 0.2081 and non holders at 0.2018, which is a difference of six tenths of a percentage point and a good early hint that `HasCrCard` is dead weight.

## The imbalance

7,963 customers stayed and 2,037 left, a ratio just under 4:1.

A model that predicts "nobody churns" for every single customer scores **79.6% accuracy and an F1 of exactly zero**. That one line is the whole reason this project is scored on F1: accuracy here rewards silence.

## How I approached it

Split 60/20/20 into training, validation and test with two calls to `train_test_split`, stratified on both, so the 4:1 ratio survives into all three subsets. The test set is touched exactly once, at the end.

| Subset | Rows | Churn share | Used for |
|---|---|---|---|
| Train | 6,000 | 0.2037 | Fitting |
| Validation | 2,000 | 0.2040 | Comparing and tuning |
| Test | 2,000 | 0.2035 | One final unbiased estimate |

The six continuous columns are standardised with a scaler fitted on the training rows only, so no information about validation or test distributions leaks backwards into the fit.

Then three passes. First, the three algorithms untouched, to see exactly what the imbalance does. Second, three corrections for it: class weighting, upsampling the minority four times, and downsampling the majority to 25%. Third, a 90 point grid over forest hyperparameters crossed with all three corrections, so the choice of correction is *part of* the search rather than something decided in advance.

`random_state=12345` throughout.

## What happened

Untouched, on the validation set. There are 408 real churners in it:

| Model | F1 | ROC AUC | Customers flagged |
|---|---|---|---|
| Logistic regression | 0.3077 | 0.7875 | 138 |
| Decision tree | 0.5036 | 0.6895 | 426 |
| Random forest | 0.6127 | 0.8624 | 271 |

Nothing clears 0.59, and logistic regression is the clearest picture of why. It flags 138 customers when 408 left. Under a 4:1 prior it has learned that predicting the majority is the safe bet, so it stays quiet unless the evidence is overwhelming, recall collapses, and F1 lands at 0.31.

Look at the forest's two numbers together though: F1 of 0.6127 with a ROC AUC of 0.8624. That gap is the key diagnostic of the whole project. ROC AUC measures how well the model *ranks* customers by risk across every possible threshold, which makes it largely blind to class imbalance. F1 measures the quality of the decisions at one fixed cut off of 0.5. The model already knows who is risky. It is the 0.5 line, dragged sideways by the class ratio, that is throwing the performance away.

After correcting the imbalance:

| Model | F1 | ROC AUC | Customers flagged |
|---|---|---|---|
| Logistic regression (weighted) | 0.5290 | 0.7937 | 730 |
| Decision tree (weighted) | 0.5211 | 0.7003 | 421 |
| Random forest (weighted) | 0.5861 | 0.8634 | 254 |
| Logistic regression (upsampled) | 0.5247 | 0.7938 | 747 |
| Decision tree (upsampled) | 0.5252 | 0.7016 | 407 |
| Random forest (upsampled) | 0.6359 | 0.8663 | 350 |
| Logistic regression (downsampled) | 0.5276 | 0.7926 | 752 |
| Decision tree (downsampled) | 0.4916 | 0.7049 | 784 |
| Random forest (downsampled) | 0.5985 | 0.8598 | 648 |

Logistic regression jumps from 0.31 to 0.53 while its ROC AUC moves by six thousandths, from 0.7875 to 0.7937. Nothing was learned. The model ranks customers exactly as well as it did before; rebalancing just moved the line it draws through that ranking. Weighting, upsampling and downsampling all land within half a point of each other, which says the three corrections are three spellings of the same idea.

Best validation F1 from the 90 point grid, by correction:

| Strategy | Best F1 |
|---|---|
| class_weight | 0.6548 |
| upsampled | 0.6463 |
| downsampled | 0.6309 |

Within 0.024 of each other. The correction matters enormously and the choice among them barely at all.

The selected model is a random forest with 200 trees, `max_depth=10`, `min_samples_leaf=8` and `class_weight='balanced'`: validation F1 0.6541, ROC AUC 0.8713. Depth is doing the real work. The unrestricted forest scored 0.6127; capping depth and requiring eight samples per leaf lifts it to 0.6541, because a shallower forest produces smoother probabilities instead of confidently memorised ones.

Sweeping the decision threshold from 0.20 to 0.80 finds its optimum at exactly **0.50**, which is the expected result rather than a lucky one. `class_weight='balanced'` has already rescaled the loss so the natural decision point sits at the default. There is no leftover skew for a threshold to absorb. Trained without any correction, the best threshold would have sat far below 0.5.

On the test set:

| | Value |
|---|---|
| F1 | 0.6211 |
| Required | 0.59, cleared |
| ROC AUC | 0.8591 |
| Precision | 0.5711 |
| Recall | 0.6806 |
| Accuracy | 0.8310 |

| | Predicted stay | Predicted leave |
|---|---|---|
| Actually stayed | 1,385 | 208 |
| Actually left | 130 | 277 |

And the comparison that gives the headline its meaning, both models scored on the same test set:

| Model | F1 | ROC AUC |
|---|---|---|
| Random forest, imbalance ignored | 0.5441 | 0.8468 |
| Random forest, balanced and tuned | 0.6211 | 0.8591 |

Handling the imbalance is worth 0.077 of F1 while moving ROC AUC by 0.012. Almost the entire gain came from where the decision line sits, not from a better understanding of the customers.

## What I took from it

**The accuracy number is a trap and it is worth saying out loud.** 83.1% sounds respectable until you remember that predicting "nobody leaves" scores 79.6%. Three points of accuracy for a model that finds 68% of the churners, at the price of being wrong about 208 loyal customers. Whether that trade is good depends on what a retention offer costs, which is a business question, not a modelling one.

**Recall and precision pull in opposite directions here, and the bank should choose.** At the default threshold the model catches 277 of 407 churners and wrongly flags 208 stayers. If a retention offer is cheap, push the threshold down and catch more. If it is expensive, push it up. F1 as a target quietly assumes those two errors cost the same, and in a real retention programme they almost never do.

**Ranking and deciding are separate skills.** The single most useful habit this project taught me is to read F1 and ROC AUC side by side. A weak F1 with a strong ROC AUC means the threshold is wrong. A weak F1 with a weak ROC AUC means the model is wrong. Those two diagnoses have nothing in common, and reporting only F1 hides which one you are looking at.

**The plain decision tree ranks worst by a distance,** ROC AUC 0.6895 against the forest's 0.8624, because one unpruned tree outputs near binary probabilities. It is confident and it is often confidently wrong, and averaging 200 of them is what turns those hard votes into a usable risk score.

## Going further than the brief required

`churn.py` and `run_analysis.py` add the checks the brief did not ask for.

| Added | Why |
|---|---|
| Precision, recall and a labelled confusion matrix | F1 alone does not say which of the two errors the model is making |
| Permutation importance on held out rows | The forest's own importances are biased toward high cardinality columns |
| 5 fold stratified cross validation | 2,000 validation rows cannot separate models a point apart |
| Seed stability across 7 seeds | Turns a single F1 into a mean and a spread |
| The full 90 point grid, saved to CSV | Keeping only the winner leaves nothing to say about how the search behaved |
| A pinned final configuration | So the reported model does not silently change when the grid reshuffles |

Three things came out of that.

**Permutation importance corrects the impurity ranking on exactly the column I suspected.** `EstimatedSalary` looks like the fourth most important feature by impurity at 0.0743, but shuffling it on held out rows costs 0.0009 of F1. It is a continuous, high cardinality column, so tree splitting finds plenty of places to cut it; almost none of those cuts generalise. `Age` and `NumOfProducts` survive the same test at 0.192 and 0.155, which is what a real signal looks like.

| Feature | Impurity | Permutation |
|---|---|---|
| Age | 0.3314 | 0.1921 |
| NumOfProducts | 0.2049 | 0.1548 |
| Balance | 0.1233 | 0.0327 |
| IsActiveMember | 0.0655 | 0.0502 |
| EstimatedSalary | 0.0743 | 0.0009 |
| HasCrCard | 0.0108 | 0.0031 |

**One F1 is not a result.** Rerunning the whole pipeline across seven different split seeds gives a mean test F1 of 0.6143 with a standard deviation of 0.0238, ranging from 0.5668 to 0.6366. One of the seven lands *below* the 0.59 the brief demands. Cross validation on train plus validation agrees: 0.6223 plus or minus 0.0134. So the honest claim is not "this model scores 0.6211". It is "this model scores about 0.61, and on an unlucky split it can miss the bar".

**Selecting on a 2,000 row validation set is noisier than it looks.** The top of the grid was 0.6548 and the pinned configuration was 0.6541, a gap of seven ten thousandths. Taking the top row instead would have carried a test F1 of 0.5990 rather than 0.6211. The validation set could not tell those two models apart, and picking the higher number would have cost two full points of real performance. That is the argument for the cross validation and the seed sweep in one line.

To regenerate everything:

```
pip install -r requirements.txt
python run_analysis.py --data /datasets/Churn.csv
```

That writes `results/RESULTS.md`, `results/grid_search.csv`, `results/seed_stability.csv` and seven figures into `figures/`. Every number in this README comes out of that script. None of it is typed in by hand. Add `--skip-slow` to skip the grid, the seed sweep and permutation importance.

## Tests

```
pytest test_churn.py -v
```

28 tests, running against a synthetic frame built to match the real data's schema, its 4:1 class balance and its gaps in `Tenure`, so the suite works without the course dataset. They check the claims this README makes rather than just exercising the code:

- `load_data` refuses a file with a column missing, a gap outside `Tenure`, or a target that is not 0/1
- the median fill lands only on rows that were missing, and nothing else changes
- `drop_first` leaves Germany and Spain but not France, so no redundant dummy survives
- splits come out 60/20/20 and stratification holds in every subset
- the three subsets are disjoint, which is the leakage check the headline number depends on
- a fixed seed reproduces exactly, and a different seed genuinely changes the split
- the scaler is fitted on training rows only, and the binary columns pass through untouched
- upsampling keeps every majority row and repeats the minority exactly `repeat` times
- downsampling keeps every minority row, and both keep features aligned with their target
- metrics match values worked out by hand from a known confusion matrix
- `evaluate` returns NaN rather than a wrong AUC when a model has no `predict_proba`
- the confusion matrix rows are labelled the right way round
- the majority baseline is accurate and useless, at once
- class weighting makes logistic regression flag more customers and recover recall
- parallelism is a speed setting only, and does not shift results

## Stack

Python 3, pandas, NumPy, scikit-learn, Matplotlib. CI runs the suite on Python 3.10, 3.11 and 3.12.

## Files

| File | Contents |
|---|---|
| `churn.py` | The pipeline as reusable functions |
| `run_analysis.py` | Regenerates every table and figure from the raw data |
| `test_churn.py` | Test suite |
| `results/RESULTS.md` | Generated report, the source of every number above |
| `results/grid_search.csv` | All 90 hyperparameter combinations |
| `results/seed_stability.csv` | Test scores under 7 split seeds |
| `figures/` | Generated plots |
| `requirements.txt` | Dependencies |

## Reproducibility

Every model uses `random_state=12345`, both splits are stratified, the scaler sees training rows only, and `load_data` raises immediately if the schema or completeness assumptions break rather than letting bad numbers flow downstream unnoticed. The final configuration is pinned in `churn.SUBMITTED_CONFIG` instead of being recomputed from the grid on every run, because the top of that grid is a coin flip and the reported model should not change when the coin lands differently.
