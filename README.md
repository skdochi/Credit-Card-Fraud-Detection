# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions, built for [CLUB NAME].

## Problem

Given the details of a card transaction, predict whether it is fraudulent (1) or normal (0). Fraud is rare, so the project also looks at why accuracy is a misleading metric here.

## Dataset

[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions, 31 columns
- `Time`: seconds since the first transaction
- `V1` to `V28`: anonymised features (PCA) to protect cardholder privacy
- `Amount`: transaction amount
- `Class`: the label (0 = normal, 1 = fraud)

The CSV is not included in this repository because of its size. Download it from the link above.

## Method

1. **Exploration:** only about 0.17% of transactions are fraud, so the data is heavily imbalanced.
2. **Cleaning:** no missing values. Removed 1,081 duplicate rows, leaving 283,726 rows (473 frauds).
3. **Train/test split:** 80% train, 20% test, using `stratify=y` so both sets keep the same fraud share (378 frauds in train, 95 in test).
4. **Models:**
   - Logistic Regression (with `StandardScaler` and `class_weight="balanced"`)
   - Random Forest (100 trees, `class_weight="balanced"`)
5. **Evaluation:** precision, recall and F1 for the fraud class, instead of accuracy.

## Results (test set, fraud class)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.06 | 0.87 | 0.11 |
| Random Forest | 0.97 | 0.71 | 0.82 |
| Random Forest (max_depth=8) | 0.81 | 0.76 | 0.78 |

- **Logistic Regression** catches most frauds but raises many false alarms (only 6% of its fraud flags are correct).
- **Random Forest** is very precise but misses more frauds.
- Accuracy was 0.98 to 1.00 for every model, so it hides these differences. This is why precision and recall are used instead.

## Overfitting check

For each model, I compared its recall on the training data with its recall on the test data. A large gap means the model memorised the training rows.

| Model | Train recall | Test recall | Gap |
|---|---|---|---|
| Logistic Regression | 0.93 | 0.87 | 0.06 |
| Random Forest (unlimited depth) | 1.00 | 0.71 | 0.29 |
| Random Forest (max_depth=8) | 0.96 | 0.76 | 0.20 |

The unrestricted Random Forest overfits. To reduce this, I trained the forest with different tree depths:

| max_depth | Train recall | Test recall | Gap |
|---|---|---|---|
| 4 | 0.89 | 0.82 | 0.07 |
| 6 | 0.92 | 0.80 | 0.12 |
| 8 | 0.96 | 0.76 | 0.20 |
| 12 | 1.00 | 0.73 | 0.27 |

Deeper trees memorise more: train recall rises while test recall falls. Shallower trees generalise better. Logistic Regression showed no significant overfitting.

## Limitations

- The test set has only 95 frauds, so each missed fraud changes recall by about 1%. Small differences between models are not reliable.
- Models and depths were compared on the same test set, so the test scores are slightly optimistic. Cross-validation or a separate validation set would be a cleaner approach.
- The depth experiment compared recall only. Precision at depths 4 and 6 was not checked.

## How to run

1. Download `creditcard.csv` from the Kaggle link above.
2. Open `[NOTEBOOK FILE NAME].ipynb` in Google Colab.
3. Upload `creditcard.csv` and run all cells.

Libraries: pandas, scikit-learn.

## Author

@skdochi 

## License

MIT License. See the `LICENSE` file.