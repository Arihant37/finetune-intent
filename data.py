"""Banking77 (PolyAI, CC BY 4.0): download, verify, split."""
import csv
import hashlib
import urllib.request
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
URL = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data/"
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def _read(name):
    path = ROOT / "data" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL + name, timeout=60) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path} has unexpected sha256 {digest}; delete it and retry")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows]


def load():
    """Return (labels, train, val, test); each split is (texts, label_ids).

    Validation is 10% of the official train file. Test is the official test file
    and is used only for the final numbers.
    """
    texts, names = _read("train.csv")
    test_texts, test_names = _read("test.csv")
    labels = sorted(set(names))
    ids = {name: i for i, name in enumerate(labels)}
    x_train, x_val, y_train, y_val = train_test_split(
        texts, [ids[n] for n in names], test_size=0.1, stratify=names, random_state=42
    )
    return labels, (x_train, y_train), (x_val, y_val), (test_texts, [ids[n] for n in test_names])


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
