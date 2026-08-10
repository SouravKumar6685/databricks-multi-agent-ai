# Databricks notebook source
# MAGIC %md
# MAGIC # Silver to Gold Aggregation
# MAGIC Joining transactions with customers for business reporting.

# COMMAND ----------

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

def generate_gold_report():
    # ANTI-PATTERN: Hardcoded paths inside the function body instead of passing as arguments or using configs
    customers = spark.read.parquet("/mnt/silver/customers")
    transactions = spark.read.parquet("/mnt/silver/transactions")
    
    # ANTI-PATTERN: Using a slow shuffle join instead of a broadcast join for a small lookup table
    # Assuming 'customers' is a small lookup dimension table
    report_df = transactions.join(customers, "customer_id", "inner")
    
    # ANTI-PATTERN: Unnecessary collect() forcing all data to driver before writing
    data = report_df.collect()
    
    report_df.write.mode("overwrite").parquet("/mnt/gold/customer_report")
    return "Success"

# COMMAND ----------
# generate_gold_report()