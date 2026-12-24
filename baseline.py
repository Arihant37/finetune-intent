"""TF-IDF + logistic regression. C is chosen on validation, never on test."""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from data import ROOT, load, metrics


def build(c):
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=c, max_iter=2000))


def main():
    _, (x_train, y_train), (x_val, y_val), _ = load()
    best = None
    for c in (1, 3, 10, 30, 100):
        model = build(c).fit(x_train, y_train)
        score = metrics(y_val, model.predict(x_val))
        print(f"C={c}: val accuracy {score['accuracy']:.4f}, macro F1 {score['macro_f1']:.4f}")
        if best is None or score["macro_f1"] > best[0]:
            best = (score["macro_f1"], c, model)
    print(f"chosen C={best[1]}")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(best[2], ROOT / "models" / "baseline.joblib")


if __name__ == "__main__":
    main()
