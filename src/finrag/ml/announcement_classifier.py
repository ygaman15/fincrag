"""
Corporate-announcement event classifier (the trained-ML component).

    # classical models: TF-IDF + LogReg / LinearSVC / XGBoost, picked by cross-validated macro-F1
    python -m finrag.ml.announcement_classifier train --data data/samples/announcements_sample.csv

    # transformer: fine-tune FinBERT (needs a GPU for reasonable speed; Colab works)
    python -m finrag.ml.announcement_classifier finetune --data path/to/labelled.csv

Input CSV: columns `text,label`. A practical labelled set: BSE corporate
announcements, where each filing already carries a category/subject chosen by
the company (Financial Results, Dividend, Acquisition, Change in Directors...).
Use those as weak labels, then hand-check a sample. The bundled sample file is
synthetic and only exists to smoke-test the code; do not report its scores.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MODELS_DIR

log = logging.getLogger("finrag.ml")
DEFAULT_OUT = MODELS_DIR / "announcement_clf"


# ---------------------------------------------------------------------------- inference
class AnnouncementClassifier:
    """Loads whichever artefact was saved: a sklearn pipeline or a fine-tuned transformer."""

    def __init__(self, kind: str, model, labels: list[str], tokenizer=None):
        self.kind, self.model, self.labels, self.tokenizer = kind, model, labels, tokenizer

    @classmethod
    def load(cls, path: Path = DEFAULT_OUT) -> "AnnouncementClassifier":
        path = Path(path)
        if (path / "model.joblib").exists():
            import joblib

            bundle = joblib.load(path / "model.joblib")
            return cls("sklearn", bundle["pipeline"], list(bundle["labels"]))
        if (path / "hf" / "config.json").exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            labels = json.loads((path / "labels.json").read_text())
            return cls(
                "hf",
                AutoModelForSequenceClassification.from_pretrained(path / "hf").eval(),
                labels,
                AutoTokenizer.from_pretrained(path / "hf"),
            )
        raise FileNotFoundError(f"No trained classifier in {path}. Run the train command first.")

    def predict(self, texts: list[str]) -> list[str]:
        if self.kind == "sklearn":
            return [self.labels[i] for i in self.model.predict(texts)]
        import torch

        with torch.no_grad():
            enc = self.tokenizer(texts, truncation=True, max_length=256, padding=True, return_tensors="pt")
            idx = self.model(**enc).logits.argmax(-1).tolist()
        return [self.labels[i] for i in idx]


# ---------------------------------------------------------------------------- data
def load_dataset(path: Path, min_per_class: int = 4):
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    counts = df["label"].value_counts()
    rare = counts[counts < min_per_class].index.tolist()
    if rare:
        log.warning("dropping classes with < %d examples: %s", min_per_class, rare)
        df = df[~df["label"].isin(rare)]
    labels = sorted(df["label"].unique())
    y = df["label"].map({l: i for i, l in enumerate(labels)}).to_numpy()
    return df["text"].tolist(), y, labels


# ---------------------------------------------------------------------------- classical
def candidate_models() -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=50_000)  # noqa: E731
    models = {
        "tfidf_logreg": Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0))]),
        "tfidf_linearsvc": Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced", C=1.0))]),
    }
    try:
        from xgboost import XGBClassifier

        models["tfidf_xgboost"] = Pipeline(
            [
                ("tfidf", tfidf()),
                ("clf", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, tree_method="hist", eval_metric="mlogloss")),
            ]
        )
    except ImportError:
        log.info("xgboost not installed; skipping that candidate")
    return models


def train_classical(data: Path, out: Path = DEFAULT_OUT, test_size: float = 0.25, seed: int = 42) -> dict:
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    texts, y, labels = load_dataset(data)
    X_tr, X_te, y_tr, y_te = train_test_split(texts, y, test_size=test_size, stratify=y, random_state=seed)
    folds = max(2, min(5, int(np.bincount(y_tr).min())))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    cv_scores = {}
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1_macro")
        cv_scores[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
        log.info("%-16s CV macro-F1 %.3f ± %.3f", name, scores.mean(), scores.std())

    best_name = max(cv_scores, key=lambda n: cv_scores[n]["mean"])
    best = candidate_models()[best_name].fit(X_tr, y_tr)
    pred = best.predict(X_te)
    report = classification_report(y_te, pred, labels=range(len(labels)), target_names=labels, output_dict=True, zero_division=0)
    metrics = {
        "selected_model": best_name,
        "cv_folds": folds,
        "cv_macro_f1": cv_scores,
        "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
        "test_accuracy": float(report["accuracy"]),
        "per_class": {l: report[l] for l in labels},
        "confusion_matrix": confusion_matrix(y_te, pred, labels=range(len(labels))).tolist(),
        "labels": labels,
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best, "labels": labels}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("selected %s: test macro-F1 %.3f -> saved to %s", best_name, metrics["test_macro_f1"], out)
    return metrics


# ---------------------------------------------------------------------------- transformer
def finetune_finbert(
    data: Path, out: Path = DEFAULT_OUT, base: str = "ProsusAI/finbert", epochs: int = 4, seed: int = 42
) -> dict:
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    texts, y, labels = load_dataset(data)
    X_tr, X_te, y_tr, y_te = train_test_split(texts, y, test_size=0.25, stratify=y, random_state=seed)
    tok = AutoTokenizer.from_pretrained(base)
    # FinBERT ships a 3-class sentiment head; replace it with one sized for our labels.
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={l: i for i, l in enumerate(labels)},
        ignore_mismatched_sizes=True,
    )

    class DS(torch.utils.data.Dataset):
        def __init__(self, X, Y):
            self.enc = tok(X, truncation=True, max_length=256, padding=True)
            self.y = list(Y)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(int(self.y[i]))
            return item

    def compute_metrics(p):
        return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        seed=seed,
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=DS(X_tr, y_tr), eval_dataset=DS(X_te, y_te), compute_metrics=compute_metrics)
    trainer.train()
    result = trainer.evaluate()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out / "hf"))
    tok.save_pretrained(str(out / "hf"))
    (out / "labels.json").write_text(json.dumps(labels))
    metrics = {"selected_model": f"finetuned:{base}", "test_macro_f1": float(result["eval_macro_f1"]), "labels": labels}
    (out / "metrics_finbert.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "finetune"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    metrics = train_classical(a.data, a.out) if a.command == "train" else finetune_finbert(a.data, a.out, epochs=a.epochs)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix")}, indent=2))


if __name__ == "__main__":
    main()
