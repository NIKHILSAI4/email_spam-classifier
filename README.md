# SMS Spam Classifier

A machine-learning project that classifies a text message as **Spam** or **Not Spam**. It includes a Jupyter notebook for exploring the data and training models, and a Streamlit app for trying the saved classifier.

## Features

- Cleans and explores a labeled SMS dataset.
- Preprocesses messages using lowercasing, tokenization, stop-word and punctuation removal, and Porter stemming.
- Converts text into TF-IDF features.
- Trains and evaluates spam-classification models.
- Provides a simple web interface for classifying a message.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit user interface and message preprocessing/prediction |
| `sms-spam-detection.ipynb` | Data cleaning, exploratory analysis, preprocessing, model comparison, and artifact export |
| `spam.csv` | Labeled SMS messages used to train and evaluate the models |
| `vectorizer.pkl` | Fitted TF-IDF vectorizer used by the app |
| `model.pkl` | Fitted Multinomial Naive Bayes classifier used by the app |
| `requirements.txt` | Python dependencies for running the app |
| `nltk.txt` | NLTK data resources used by deployment builds |
| `Procfile`, `setup.sh` | Process and Streamlit configuration for Procfile-based deployment |

## Run the app locally

Use Python 3.9 or later. Run these commands from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>). Enter a message and click **Predict**.

For example:

- `Congratulations! You won a free cash prize. Call now to claim your reward.`
- `Hi, I am outside. I will reach home in 10 minutes.`

The app shows **Spam** or **Not Spam**. Predictions are model estimates, not guarantees.

## How the project works

### 1. Prepare and explore the data

The notebook loads `spam.csv`, removes the extra unnamed columns, renames the label and message columns, maps `ham` to `0` and `spam` to `1`, and removes duplicate rows. It then examines class balance and message lengths and visualizes common words.

After cleaning, the dataset contains 5,169 messages: 4,516 ham and 653 spam. This imbalance is important when interpreting model results.

### 2. Preprocess each message

The app and notebook use the same text-processing sequence:

1. Convert to lowercase and tokenize.
2. Keep alphanumeric tokens.
3. Remove English stop words and punctuation.
4. Apply Porter stemming.

### 3. Train and evaluate

The notebook converts the processed messages into TF-IDF features, keeping up to 3,000 features. It uses an 80/20 train/test split (`random_state=2`) and compares multiple classifiers using accuracy, precision, and a confusion matrix.

The app uses a fitted `TfidfVectorizer` and a fitted `MultinomialNB` classifier. In the current saved-model evaluation, this setup achieved approximately **97.1% accuracy** and **100% precision** on the held-out split. These figures describe that particular split; they do not guarantee performance on future messages.

### 4. Use the saved artifacts

The notebook exports the fitted vectorizer to `vectorizer.pkl` and classifier to `model.pkl`. At prediction time, `app.py` preprocesses the entered message, transforms it with the saved vectorizer, and passes those features to the saved classifier.

Keep the vectorizer and model together: the model expects features produced by its matching vectorizer. If you retrain either artifact, regenerate and save both from the same training run.

## Run the notebook

The notebook includes visualization and model-comparison steps beyond the app's runtime requirements. Install its additional packages in the active environment:

```bash
python -m pip install numpy pandas matplotlib seaborn wordcloud xgboost
```

Then open `sms-spam-detection.ipynb` in Jupyter and run the cells in order. The notebook reads and writes files relative to the project directory. If `spam.csv` cannot be decoded by your Python/pandas environment, load it with `encoding="latin-1"`.

To export the final app artifacts after fitting the vectorizer and classifier:

```python
import pickle

with open("vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

with open("model.pkl", "wb") as file:
    pickle.dump(mnb, file)
```

The objects saved here must already be fitted, and `mnb` must be trained using features from this `tfidf` vectorizer. Pickle files are Python-version/library-sensitive; if loading reports compatibility or fitted-state errors, install a compatible scikit-learn version or retrain and export both artifacts in the target environment.

## Deployment

The repository includes a `Procfile` that starts Streamlit and a `setup.sh` that configures it to listen on the platform-provided `PORT`. Use a deployment platform that supports Procfile-based Python applications, and ensure the build installs `requirements.txt` and the NLTK resources listed in `nltk.txt`.

## Limitations

- The dataset is imbalanced, and real-world spam changes over time.
- Accuracy and precision are not a substitute for testing on new, representative messages.
- Do not use the classifier as the sole basis for important security, financial, or account decisions.
