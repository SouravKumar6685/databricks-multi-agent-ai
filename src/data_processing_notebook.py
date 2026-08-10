# Databricks notebook source
# MAGIC %md
# MAGIC # Customer Data Processing
# MAGIC This notebook processes customer data.

# COMMAND ----------

import pandas as pd
import time

def process_large_dataset():
    # BAD PRACTICE 1: Using pandas instead of PySpark for big data in Databricks
    print("Loading data...")
    df = pd.read_csv("/dbfs/mnt/datalake/customers.csv")
    
    # BAD PRACTICE 2: Iterating through rows is extremely slow
    processed_names = []
    for index, row in df.iterrows():
        # BAD PRACTICE 3: Hardcoded sensitive logic and slow processing
        if row['age'] > 18:
            processed_names.append(row['name'].upper())
            
    return processed_names

# COMMAND ----------

process_large_dataset()