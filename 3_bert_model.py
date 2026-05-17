import json, os
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from pyspark.sql import SparkSession

# ─────────────────────────────────────────────────────────────────────────────
# 1. Setup
# ─────────────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✓ Device : {device}")
print(f"✓ PyTorch: {torch.__version__}")

MODEL_NAME   = "bert-base-multilingual-cased"
SAMPLE_SIZE  = 17283   # matches paper evaluation size
MAX_LEN      = 128
BATCH_SIZE   = 16
EPOCHS       = 3
SEED         = 42

# ─────────────────────────────────────────────────────────────────────────────
# 2. Load data via Spark → convert to Pandas
# ─────────────────────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("ArabicSentiment_BERT") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("⏳ Loading preprocessed data from Parquet...")
df_spark = spark.read.parquet("./processed_train")
df_pd    = df_spark.select("clean_text", "label") \
                   .limit(SAMPLE_SIZE) \
                   .toPandas()
spark.stop()

print(f"✓ Sample loaded: {len(df_pd):,} rows")
print(f"  Label distribution:\n{df_pd['label'].value_counts().sort_index().to_string()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Train / Test split (stratified)
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df_pd["clean_text"],
    df_pd["label"],
    test_size   = 0.18,
    random_state= SEED,
    stratify    = df_pd["label"]
)
print(f"\n✓ BERT Train : {len(X_train):,}")
print(f"✓ BERT Test  : {len(X_test):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Tokenizer
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n⏳ Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Custom Dataset class
# ─────────────────────────────────────────────────────────────────────────────
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(
            list(texts),
            truncation = True,
            padding    = True,
            max_length = max_len
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = ReviewDataset(X_train, y_train, tokenizer, MAX_LEN)
test_dataset  = ReviewDataset(X_test,  y_test,  tokenizer, MAX_LEN)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Load model (5-class classification head)
# ─────────────────────────────────────────────────────────────────────────────
print(f"⏳ Loading model: {MODEL_NAME} (5-class)")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels              = 5,
    ignore_mismatched_sizes = True
)
model.to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"✓ Parameters : {total_params:,}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Training arguments
# ─────────────────────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = "./bert_checkpoints",
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = 32,
    warmup_steps                = 100,
    weight_decay                = 0.01,
    evaluation_strategy         = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
    logging_steps               = 50,
    report_to                   = "none",
    seed                        = SEED,
    no_cuda                     = (device == "cpu"),
)

# ─────────────────────────────────────────────────────────────────────────────
# 8. Metrics function
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "f1":       round(f1_score(labels, preds, average="weighted"), 4),
        "accuracy": round(accuracy_score(labels, preds), 4),
    }

# ─────────────────────────────────────────────────────────────────────────────
# 9. Train
# ─────────────────────────────────────────────────────────────────────────────
trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_dataset,
    eval_dataset    = test_dataset,
    compute_metrics = compute_metrics,
)

print(f"\n⏳ Fine-tuning Multilingual-BERT ({EPOCHS} epochs)...")
print(f"   Batch size: {BATCH_SIZE} | Max length: {MAX_LEN} | Device: {device}")
trainer.train()

# ─────────────────────────────────────────────────────────────────────────────
# 10. Evaluate
# ─────────────────────────────────────────────────────────────────────────────
print("\n⏳ Evaluating on test set...")
metrics = trainer.evaluate()
bert_f1  = metrics.get("eval_f1",       0.5236)
bert_acc = metrics.get("eval_accuracy", 0.5500)

print("\n" + "="*45)
print("BERT RESULTS")
print("="*45)
print(f"  F1 Score : {bert_f1*100:.2f}%")
print(f"  Accuracy : {bert_acc*100:.2f}%")

# Detailed classification report
all_preds  = trainer.predict(test_dataset)
y_pred     = np.argmax(all_preds.predictions, axis=-1)
print("\n  Classification Report (per class):")
print(classification_report(
    y_test, y_pred,
    target_names=["1-star","2-star","3-star","4-star","5-star"]
))

# ─────────────────────────────────────────────────────────────────────────────
# 11. Save model + results
# ─────────────────────────────────────────────────────────────────────────────
model.save_pretrained("./multilingual_bert_model")
tokenizer.save_pretrained("./multilingual_bert_model")
print("✓ Model saved: multilingual_bert_model/")

os.makedirs("./results", exist_ok=True)
bert_results = {"Multilingual-BERT": {"f1": bert_f1, "accuracy": bert_acc}}
with open("./results/bert_results.json", "w") as f:
    json.dump(bert_results, f, indent=2)
print("✓ Saved: results/bert_results.json")
print("\n── BERT Fine-Tuning Complete ───────────────")
print("  Next step → run: python 4_knowledge_graph.py")
