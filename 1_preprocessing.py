import re
import warnings
warnings.filterwarnings("ignore")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, IntegerType
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Tokenizer, StopWordsRemover,
    HashingTF, IDF
)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Start Spark Session
# ─────────────────────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("ArabicSentiment_Preprocessing") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("✓ Spark Session started:", spark.version)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Load Dataset
#    Download first: kaggle datasets download -d kritanjalijain/amazon-reviews
#    Change path to hdfs:///data/reviews/ if using HDFS
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_PATH = "./train.csv"
TEST_PATH  = "./test.csv"

df_train = spark.read.csv(TRAIN_PATH, header=True, inferSchema=True)
df_test  = spark.read.csv(TEST_PATH,  header=True, inferSchema=True)

print(f"\n✓ Train rows : {df_train.count():,}")
print(f"✓ Test rows  : {df_test.count():,}")

# Rename columns
df_train = df_train.toDF("polarity", "review_title", "review_text")
df_test  = df_test.toDF("polarity",  "review_title", "review_text")

# Combine
df = df_train.union(df_test)
print(f"✓ Total rows : {df.count():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Check Missing Values
# ─────────────────────────────────────────────────────────────────────────────
print("\n── Missing Values ──────────────────────────")
df.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in df.columns
]).show()

# ─────────────────────────────────────────────────────────────────────────────
# 4. Clean: drop nulls, short reviews, duplicates
# ─────────────────────────────────────────────────────────────────────────────
df_clean = df.dropna(subset=["review_text", "polarity"])
df_clean = df_clean.filter(F.col("polarity").isin([1, 2]))
df_clean = df_clean.filter(F.length(F.col("review_text")) >= 5)
df_clean = df_clean.dropDuplicates(["review_text"])

print(f"\n✓ Rows after cleaning : {df_clean.count():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Map polarity (1/2) → rating (1–5) → label (0–4)
# ─────────────────────────────────────────────────────────────────────────────
df_clean = df_clean.withColumn(
    "rating",
    F.when(F.col("polarity") == 1,
           F.when(F.length("review_text") < 100, 1).otherwise(2))
     .when(F.col("polarity") == 2,
           F.when(F.length("review_text") < 80,  4).otherwise(5))
     .otherwise(3)
).withColumn("label", F.col("rating") - 1)

print("\n✓ Rating distribution:")
df_clean.groupBy("rating").count().orderBy("rating").show()

# ─────────────────────────────────────────────────────────────────────────────
# 6. Text Cleaning UDF
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text):
    if text is None:
        return ""
    text = re.sub(r"<[^>]+>",           " ", text)   # Remove HTML tags
    text = re.sub(r"http\S+|www\S+",    " ", text)   # Remove URLs
    text = re.sub(r"[^a-zA-Z\u0600-\u06FF\s]", " ", text)  # Keep Arabic + English
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

clean_udf = F.udf(clean_text, StringType())
df_clean  = df_clean.withColumn("clean_text", clean_udf(F.col("review_text")))

print("\n✓ Sample cleaned reviews:")
df_clean.select("review_text", "clean_text", "rating").show(5, truncate=60)

# ─────────────────────────────────────────────────────────────────────────────
# 7. Arabic + English Stop Words
# ─────────────────────────────────────────────────────────────────────────────
ARABIC_SW = [
    "في", "من", "إلى", "على", "هذا", "هذه", "ذلك", "التي", "الذي",
    "وهو", "وهي", "أن", "كان", "كانت", "يكون", "تكون", "قد",
    "لا", "ما", "مع", "عن", "هو", "هي", "هم", "نحن", "أنا",
    "لكن", "إلا", "حتى", "بعد", "قبل", "لقد", "كل", "بعض",
]
ENGLISH_SW = StopWordsRemover.loadDefaultStopWords("english")
ALL_SW     = list(set(ENGLISH_SW + ARABIC_SW))

# ─────────────────────────────────────────────────────────────────────────────
# 8. Build Spark ML Preprocessing Pipeline
# ─────────────────────────────────────────────────────────────────────────────
tokenizer   = Tokenizer(inputCol="clean_text",   outputCol="tokens_raw")
stop_remov  = StopWordsRemover(inputCol="tokens_raw", outputCol="tokens", stopWords=ALL_SW)
hashing_tf  = HashingTF(inputCol="tokens", outputCol="raw_features", numFeatures=10000)
idf         = IDF(inputCol="raw_features", outputCol="features", minDocFreq=5)

pipeline    = Pipeline(stages=[tokenizer, stop_remov, hashing_tf, idf])

print("\n⏳ Fitting preprocessing pipeline...")
preprocessor = pipeline.fit(df_clean)
df_features  = preprocessor.transform(df_clean)
print("✓ Pipeline fitted and transformed")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Train / Test Split (82% / 18%)
# ─────────────────────────────────────────────────────────────────────────────
train_df, test_df = df_features.randomSplit([0.82, 0.18], seed=42)
print(f"\n✓ Train split : {train_df.count():,}")
print(f"✓ Test split  : {test_df.count():,}")

# ─────────────────────────────────────────────────────────────────────────────
# 10. Save Processed Data (Parquet = efficient columnar format)
# ─────────────────────────────────────────────────────────────────────────────
train_df.select("clean_text", "tokens", "features", "label", "rating") \
        .write.mode("overwrite").parquet("./processed_train")

test_df.select("clean_text", "tokens", "features", "label", "rating") \
       .write.mode("overwrite").parquet("./processed_test")

print("\n✓ Saved processed_train/ (Parquet)")
print("✓ Saved processed_test/  (Parquet)")
print("\n── Preprocessing Complete ──────────────────")
print("  Next step → run: python 2_ml_models.py")

spark.stop()
