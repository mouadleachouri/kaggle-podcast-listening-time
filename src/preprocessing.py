from utils import *
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

    
train_raw = load_data('data/raw/train.csv')

## 1. Copy data
train = train_raw.copy()

## 2. Label encode Episode_Title
train.Episode_Title = train.Episode_Title.apply(lambda title: float(title[8:]))

## 3. One Hot encode columns ['Genre', 'Publication_Day', 'Publication_Time', 'Episode_Sentiment']
train = pd.get_dummies(train, columns=['Genre', 'Publication_Day', 'Publication_Time', 'Episode_Sentiment'], dtype=float)

## 4. Target encode 'Podcast_Name'
mean_per_podcast = train.groupby(by='Podcast_Name').agg({'Listening_Time_minutes': 'mean'})
def target_encode(podcast_name):
    return mean_per_podcast.loc[podcast_name]
train.Podcast_Name = train.Podcast_Name.apply(target_encode)

## 5. Impute missing values
imputer = IterativeImputer(verbose=2)  # Linear Regression with Ridge regularization
imputer.fit(train)
train_imputed = pd.DataFrame(imputer.transform(train), columns=train.columns)

## 6. Reordering columns
columns = train_imputed.columns.tolist()
columns = columns[:6] + columns[7:] + columns[6:7]
train_imputed = train_imputed[columns]

## 7. Save results
train_imputed.to_csv('../data/train/train_preprocessed.csv', index_label='id')
