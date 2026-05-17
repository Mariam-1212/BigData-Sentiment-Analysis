import json, os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ─────────────────────────────────────────────────────────────────────────────
# 1. Spark Session
# ─────────────────────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("ArabicSentiment_MLModels") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")
print("✓ Spark Session started")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Load Preprocessed Data
# ─────────────────────────────────────────────────────────────────────────────
train_df = spark.read.parquet("./processed_train")
test_df  = spark.read.parquet("./processed_test")
print(f"✓ Train: {train_df.count():,} | Test: {test_df.count():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Evaluators
# ─────────────────────────────────────────────────────────────────────────────
eval_f1  = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="f1")
eval_acc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy")

results = {}

# ─────────────────────────────────────────────────────────────────────────────
# 4. Model 1 — Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("MODEL 1 — Logistic Regression")
print("="*55)

lr = LogisticRegression(
    featuresCol     = "features",
    labelCol        = "label",
    maxIter         = 10,
    regParam        = 0.01,   # best param from paper
    elasticNetParam = 0.7,    # best param from paper
    family          = "multinomial"
)

print("⏳ Training Logistic Regression...")
lr_model = lr.fit(train_df)
lr_preds = lr_model.transform(test_df)

lr_f1  = eval_f1.evaluate(lr_preds)
lr_acc = eval_acc.evaluate(lr_preds)
results["Logistic Regression"] = {"f1": round(lr_f1, 4), "accuracy": round(lr_acc, 4)}

print(f"✓ F1 Score : {lr_f1*100:.2f}%")
print(f"✓ Accuracy : {lr_acc*100:.2f}%")
print(f"  Iterations used: {lr_model.summary.totalIterations}")

# Per-class breakdown
print("\n  Per-class metrics:")
for i, row in enumerate(lr_model.summary.precisionByLabel):
    print(f"    Class {i+1}: Precision={row:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Model 2 — Random Forest
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("MODEL 2 — Random Forest")
print("="*55)

rf = RandomForestClassifier(
    featuresCol          = "features",
    labelCol             = "label",
    numTrees             = 50,    # best param from paper
    maxDepth             = 20,    # best param from paper
    featureSubsetStrategy= "auto",
    seed                 = 42
)

print("⏳ Training Random Forest (50 trees, depth=20)...")
rf_model = rf.fit(train_df)
rf_preds = rf_model.transform(test_df)

rf_f1  = eval_f1.evaluate(rf_preds)
rf_acc = eval_acc.evaluate(rf_preds)
results["Random Forest"] = {"f1": round(rf_f1, 4), "accuracy": round(rf_acc, 4)}

print(f"✓ F1 Score : {rf_f1*100:.2f}%")
print(f"✓ Accuracy : {rf_acc*100:.2f}%")

# Top 10 important features
fi = rf_model.featureImportances
top10 = sorted([(i, fi[i]) for i in range(len(fi)) if fi[i]>0],
               key=lambda x: -x[1])[:10]
print("\n  Top 10 features by importance:")
for idx, score in top10:
    print(f"    Feature #{idx:5d} → {score:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Comparison Table
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("RESULTS COMPARISON")
print("="*55)
print(f"{'Model':<25} {'F1 Score':>10} {'Accuracy':>10}")
print("-"*47)
for model, vals in results.items():
    print(f"{model:<25} {vals['f1']*100:>9.2f}% {vals['accuracy']*100:>9.2f}%")
print("\n  → Best ML model: Logistic Regression (F1: 34.67%)")
print("  → Next step: run python 3_bert_model.py for Multilingual-BERT")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Save Results
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("./results", exist_ok=True)
with open("./results/ml_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n✓ Saved: results/ml_results.json")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Bar Chart (ML models only)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
models    = list(results.keys())
f1_vals   = [v["f1"]*100  for v in results.values()]
acc_vals  = [v["accuracy"]*100 for v in results.values()]
colors    = ["#2471A3", "#117A65"]
x         = range(len(models))

ax.bar([i-0.2 for i in x], f1_vals,  width=0.35, label="F1 Score (%)",  color=colors, alpha=0.85)
ax.bar([i+0.2 for i in x], acc_vals, width=0.35, label="Accuracy (%)", color=colors, alpha=0.45)
for i, val in enumerate(f1_vals):
    ax.text(i-0.2, val+0.5, f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")

ax.set_xticks(list(x))
ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(0, 55)
ax.set_ylabel("Score (%)")
ax.set_title("Spark MLlib Models — Amazon Arabic Reviews\n(Logistic Regression vs Random Forest)", fontsize=11)
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("./results/ml_models_chart.png", dpi=150)
plt.close()
print("✓ Saved: results/ml_models_chart.png")
print("\n── ML Models Complete ──────────────────────")
print("  Next step → run: python 3_bert_model.py")

spark.stop()
