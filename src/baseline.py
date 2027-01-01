"""TF-IDF + Logistic Regression baseline for comparison with BERT.

This is a small classical model trained on a built-in labelled sample set.
It exists only so the app can compare a simple baseline with BERT side by
side. It is NOT BERT and its accuracy is much lower.
"""

from __future__ import annotations

# Small built-in sample set (clearly a sample, not a full training dataset).
# Label: 0 = REAL style, 1 = FAKE style.
SAMPLE_DATA = [
    ("The government announced a new policy on Tuesday after a cabinet meeting, officials said.", 0),
    ("Scientists published a peer reviewed study on climate patterns in a leading journal.", 0),
    ("The central bank kept interest rates unchanged citing stable inflation, the statement said.", 0),
    ("Local schools will remain closed on Friday due to heavy rainfall, the district announced.", 0),
    ("The company reported quarterly revenue growth in its official earnings release.", 0),
    ("Police said the investigation is ongoing and more details will be shared after verification.", 0),
    ("The university opened admissions for the new academic session on its official website.", 0),
    ("Weather department issued a heatwave warning for the coming weekend in northern states.", 0),
    ("The court scheduled the next hearing for Monday and asked both sides to submit documents.", 0),
    ("Railways announced extra trains for the festival season according to the official timetable.", 0),
    ("Health ministry released vaccination data and advised people to follow official guidelines.", 0),
    ("The city council approved the annual budget after a public discussion and voting.", 0),
    ("Researchers found that regular exercise improves memory in a controlled clinical trial.", 0),
    ("The finance minister presented economic survey data in parliament on Thursday.", 0),
    ("Airport authorities said flights may be delayed due to fog and low visibility.", 0),
    ("The education board declared examination results on its official portal today.", 0),
    ("SHOCKING secret cure doctors do not want you to know will change your life overnight!!!", 1),
    ("Aliens landed in the city last night and the government is hiding everything from you!!!", 1),
    ("This one weird trick makes you rich in seven days guaranteed without any work!!!", 1),
    ("Celebrity secretly replaced by a robot according to anonymous internet sources!!!", 1),
    ("Miracle drink melts belly fat in three days, share before this message is deleted!!!", 1),
    ("You will not believe what happened next, the truth they never want you to see!!!", 1),
    ("Free money for everyone who forwards this message to ten people right now!!!", 1),
    ("Secret society controls the whole world and every news channel is lying to you!!!", 1),
    ("This home remedy cures cancer in one week, hospitals are scared of this secret!!!", 1),
    ("The moon landing was filmed in a studio and NASA finally admitted everything!!!", 1),
    ("Eating this fruit every morning makes you live for two hundred years guaranteed!!!", 1),
    ("Government will give free laptops to every student who shares this post today!!!", 1),
    ("A famous actor died last night, click this unknown link to see the shocking video!!!", 1),
    ("Your phone battery will charge in ten seconds with this secret hidden setting!!!", 1),
    ("Banks will close forever tomorrow, withdraw all your money before it is too late!!!", 1),
    ("This astrology trick predicts your exact future and lottery numbers with full guarantee!!!", 1),
]

_model = None


def _train():
    global _model
    if _model is not None:
        return _model
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts = [row[0] for row in SAMPLE_DATA]
    labels = [row[1] for row in SAMPLE_DATA]
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(texts, labels)
    _model = pipeline
    return _model


def baseline_predict(text: str) -> dict:
    """Return {"label": "REAL"/"FAKE", "confidence": float, "probabilities": {...}}."""
    model = _train()
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    probabilities = {
        "REAL": float(probs[classes.index(0)]) if 0 in classes else 0.0,
        "FAKE": float(probs[classes.index(1)]) if 1 in classes else 0.0,
    }
    label = "FAKE" if probabilities["FAKE"] > probabilities["REAL"] else "REAL"
    return {"label": label, "confidence": probabilities[label], "probabilities": probabilities}
