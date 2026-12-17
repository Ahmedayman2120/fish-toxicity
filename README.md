# Fish Toxicity Prediction with a Neural Network

Predicting the acute toxicity of chemical compounds on fish (LC50) from molecular descriptors, using a simple feed-forward neural network built with TensorFlow/Keras.

## Problem

Testing chemicals on live fish is slow, expensive and ethically costly. This project is an example of **QSAR** (Quantitative Structure-Activity Relationship) modelling: learning the relationship between a molecule's structure and its biological effect, so toxicity can be estimated from structure alone.

This is a **regression** task: the model predicts a continuous value (LC50).

## Dataset

- **Source:** [QSAR Fish Toxicity](https://archive.ics.uci.edu/dataset/504/qsar+fish+toxicity), UCI Machine Learning Repository (ID 504)
- **Size:** 908 compounds, 6 input features, 1 target
- **Missing values:** none
- **File:** `qsar_fish_toxicity.csv` (semicolon-separated, no header row)

| Column | Description |
|---|---|
| CIC0 | Complementary Information Content index |
| SM1_Dz(Z) | Spectral moment weighted by atomic number |
| GATS1i | Geary autocorrelation weighted by ionization potential |
| NdsCH | Number of atoms of type dsCH |
| NdssC | Number of atoms of type dssC |
| MLOGP | Moriguchi octanol-water partition coefficient |
| **LC50** | **Target.** Concentration that kills 50% of fish in 96 h, as -log(mol/L). Higher means more toxic |

## Approach

1. Load the CSV and name the columns manually (the file has no header).
2. Inspect the data: shape, head, missing values, summary statistics.
3. Split into features `X` and target `y`.
4. Train/test split: 80% / 20% (`random_state=42`).
5. Standardize the features with `StandardScaler` (fit on the training set only, to avoid data leakage).
6. Build the network:
   - Input: 6 features
   - Dense(32, ReLU)
   - Dense(16, ReLU)
   - Dense(1), linear output for regression
7. Compile with the Adam optimizer and MSE loss.
8. Train for up to 200 epochs with a 20% validation split, batch size 32, and early stopping (patience 20).
9. Evaluate on the held-out test set and plot the training curves.

The model has 769 trainable parameters.

## Results

Typical results on the test set (they vary slightly between runs because the network weights are initialized randomly):

| Metric | Value |
|---|---|
| MSE | ~0.88 - 1.05 |
| RMSE | ~0.94 - 1.02 |
| MAE | ~0.68 - 0.73 |
| R² | ~0.57 - 0.64 |

The training and validation loss curves stay close together, which indicates no serious overfitting.

## Getting Started

```bash
git clone https://github.com/Ahmedayman2120/fish-toxicity.git
cd fish-toxicity
pip install -r requirements.txt
python main.py
```

Keep `qsar_fish_toxicity.csv` in the same folder as `main.py`. A plot window opens at the end; close it to finish the run.

For reproducible results, set the seeds at the top of the script:

```python
import tensorflow as tf
tf.random.set_seed(42)
np.random.seed(42)
```

## Project Structure

```
.
├── main.py
├── qsar_fish_toxicity.csv
├── requirements.txt
└── README.md
```

## Possible Improvements

- Tune the architecture and learning rate.
- Add Dropout or L2 regularization.
- Use k-fold cross-validation for more stable estimates.
- Compare against Random Forest or Gradient Boosting baselines.

## Acknowledgements

Dataset: M. Cassotti, D. Ballabio, R. Todeschini, V. Consonni. *A similarity-based QSAR model for predicting acute toxicity towards the fathead minnow (Pimephales promelas).* SAR and QSAR in Environmental Research, 2015. Provided by the UCI Machine Learning Repository.
