# kaggle-podcast-listening-time

Exploration and preprocessing for the Kaggle competition [Predict Podcast Listening Time](https://www.kaggle.com/competitions/playground-series-s5e4) (Playground Series, Season 5, Episode 4). The task is a regression: predict how many minutes a listener spends on an episode from metadata such as episode length, genre, host and guest popularity, number of ads and publication slot.

This repo stops at the preprocessing stage. The neural network in `src/models.py` is an unfinished sketch, and no submission was made.

## Preprocessing

`notebooks/data-exploration.ipynb` looks at the 750,000 training rows (missing values, correlations, pair plots) and builds the pipeline below. `src/preprocessing.py` is a first draft of the same steps as a script.

1. Episode titles ("Episode 98") become the episode number.
2. Genre, publication day, publication time and episode sentiment are one-hot encoded.
3. The podcast name is replaced by the mean listening time of that podcast (target encoding).
4. Missing values (mostly episode length and guest popularity) are filled with scikit-learn's `IterativeImputer`, which predicts each column from the others with a Bayesian ridge regression.

## Data

The competition data is not included. Download it from the [competition page](https://www.kaggle.com/competitions/playground-series-s5e4/data) and put `train.csv`, `test.csv` and `sample_submission.csv` in `data/raw/`. Run the notebook from `notebooks/`: it reads `../data/raw/train.csv` and writes `../data/train/train_preprocessed.csv`.
