# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze to Silver Transformation

# COMMAND ----------
import pandas as pd
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# ANTI-PATTERN: Hardcoded Secrets (Security Agent should catch this!)
DB_PASSWORD = "super_secret_password_123!"

def clean_customer_data(file_path):
    df = pd.read_csv(file_path)
    
    cleaned_data = []
    for index, row in df.iterrows():
        if pd.notna(row['email']):
            cleaned_data.append({
                'id': row['id'],
                'email': row['email'].lower(),
                'status': 'active'
            })
            
    return spark.createDataFrame(pd.DataFrame(cleaned_data))