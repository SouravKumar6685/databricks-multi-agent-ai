# Databricks notebook source
# MAGIC %md
# MAGIC # Gold to Analytics
# MAGIC Preparing final dataset for BI tools and exporting to external API.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import StringType
import requests

spark = SparkSession.builder.getOrCreate()

# ANTI-PATTERN: Security Risk - Hardcoded external API token
BI_API_TOKEN = "bi-token-987654321-xyz"

def export_to_dashboard():
    df1 = spark.read.parquet("/mnt/gold/customer_report")
    
    # ANTI-PATTERN: Performance - Using a Python UDF instead of native PySpark functions.
    # This forces data serialization back and forth between the JVM and Python.
    def categorize_user(age):
        if age > 50:
            return "Senior"
        else:
            return "General"
            
    # Registering the bad UDF
    categorize_udf = udf(categorize_user, StringType())
    
    # ANTI-PATTERN: Code Quality - Bad variable names (df2) and no comments
    df2 = df1.withColumn("UserCategory", categorize_udf(df1["age"]))
    
    # ANTI-PATTERN: Security - Printing sensitive data to Databricks console logs
    df2.show(truncate=False)
    
    return "Data ready for BI"

# COMMAND ----------
# export_to_dashboard()