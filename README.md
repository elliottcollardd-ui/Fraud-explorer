# Fraud Explorer

A fraud-detection baseline on 284,807 card transactions, plus an interactive 3D view for inspecting the fraud the model misses.

## Results at a glance

- **PR-AUC 0.751**, tested on the most recent 30% of transactions. The data is split by time, so no future transactions are used in training.
- At a 0.95 threshold, the model **catches 82% of fraud with 36% precision** (250 flags, 19 frauds missed).
- **The fraud it misses is scattered among normal transactions** in the 3D view, so changing the threshold alone won't catch it.

![Fraud Explorer showing caught and missed fraud](screenshot.png)

## The problem

A fraud model's headline metrics don't tell you *which* fraud it misses or why. This project trains a classifier, then plots every test transaction in 3D so that transactions which behave alike sit together. Missed fraud can then be inspected directly: is it near other fraud, or hidden among normal spending?

## Data

[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions, 492 fraudulent (0.17%). Features `V1`–`V28` are anonymised PCA components; `Time` and `Amount` are raw. The CSV is not included in this repo.

## Results

Logistic regression, trained on the earliest 70% of transactions (199,364 rows, 384 fraud) and tested on the latest 30% (85,443 rows, 108 fraud).

- **PR-AUC: 0.751**
- ROC-AUC: 0.979

| Threshold | Recall | Precision | Flagged | Fraud missed |
|-----------|--------|-----------|---------|--------------|
| 0.50      | 88%    | 5.4%      | 1,768   | 13           |
| 0.80      | 86%    | 17.3%     | 539     | 15           |
| 0.90      | 84%    | 27.2%     | 335     | 17           |
| 0.95      | 82%    | 35.6%     | 250     | 19           |
| 0.99      | 81%    | 49.7%     | 175     | 21           |

## What I found

- **ROC-AUC is misleading here.** It reads 0.979 while only 5.4% of flags at the default threshold are real fraud. With 0.17% fraud, PR-AUC and the precision/recall table are the honest measures.
- **Caught fraud clusters; missed fraud doesn't.** At a 0.95 threshold, the 89 frauds the model catches appear in the 3D view as one tight group. The 19 it misses appear scattered individually among normal transactions, so they look legitimate on these features and a threshold change alone won't recover them.

## Why I made these choices

**Why split by time instead of randomly?**
A real fraud model is trained on past transactions and used on future ones, so I trained on the earliest 70% and tested on the latest 30%. A random split mixes future transactions into the training data, which lets the model preview the test period and makes the results look better than they would be in real use.

**Why `class_weight="balanced"`?**
Fraud is only 0.17% of rows, so an unweighted model can reach 99.8% accuracy by calling everything normal. Balanced weighting makes each fraud example count about 500 times more than a normal one during training, so missing fraud becomes expensive. The cost is more false alarms, which is why precision is only 5.4% at the default 0.5 threshold.

**Why log-transform `Amount`?**
Most transactions are small and a few are very large. Logistic regression treats each feature linearly, so a handful of huge amounts would dominate. Taking log(1 + amount) compresses the range: £10 becomes 2.4, £1,000 becomes 6.9 and £10,000 becomes 9.2. The "+1" keeps £0 transactions valid.

**Why PR-AUC over accuracy or ROC-AUC?**
Accuracy is useless here because predicting "normal" every time scores 99.8%. ROC-AUC measures false alarms as a share of all normal transactions, and with 85,335 of those, 1,673 false alarms is only 2%, so it looks excellent (0.979). Precision asks what share of flags are real fraud, which was 5.4%. PR-AUC (0.751) summarises precision and recall across all thresholds, so it reflects what a fraud team would experience.

**Why keep all fraud but only sample 5,000 normal transactions for the 3D view?**
The test set has 85,443 transactions, which is slow to embed and too many points to read in a browser, and the 108 frauds would be lost among them. The frauds are what I'm studying, so I kept all of them and sampled the normal ones as background. The cost is that the view shows fewer false alarms than really exist, so I report metrics from the full test set, not from the view.

**What does UMAP preserve, and what does it distort?**
UMAP reduces the 30 features to 3 coordinates. It mostly preserves neighbourhoods: transactions that are similar across all 30 features stay close together. It distorts the distances between clusters and their size and density, and the layout changes with its settings. So I use it to decide what to inspect, not as proof.

## Run it

```
pip install pandas scikit-learn umap-learn
python3 train_model.py creditcard.csv          # trains, prints the table, writes scored_test.csv
python3 embed_transactions.py scored_test.csv  # writes transactions_points.json
```

Open `fraud-explorer.html` in a browser and drop `transactions_points.json` onto it.

## Limitations

- **The 3D view overstates precision.** It shows all test fraud but only 5,000 of the 85,335 normal test transactions, so false alarms are under-represented. The table above is measured on the full test set.
- **UMAP distorts distances.** Clusters are a guide to what to inspect, not proof.
- **One model, one split.** Logistic regression is a baseline; there is no cross-validation or comparison with tree-based models yet.
- **Anonymised features.** `V1`–`V28` can't be interpreted, so the view shows *where* missed fraud sits but not *why* in business terms.

## Built with

Python, pandas, scikit-learn, UMAP. The code was written with AI assistance (Claude); I ran the experiments and wrote the analysis.
