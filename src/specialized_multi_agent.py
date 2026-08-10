import os
import time
import mlflow
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# 1. Setup MLflow Tracking
mlflow.set_tracking_uri("databricks://dev")
user_email = "1109souravkumar@gmail.com" 
experiment_path = f"/Users/{user_email}/specialized_multi_agent_reviews"
mlflow.set_experiment(experiment_path)

# 2. Initialize Local LLM (Qwen 3B via Ollama)
llm = ChatOpenAI(
    model="qwen2.5-coder:3b",
    api_key="ollama-local",
    base_url="http://localhost:11434/v1",
    temperature=0.1
)

# --- 3. Define the Specialized Agents ---

def call_agent(role_prompt, code_content, agent_name):
    """Helper function to execute a specific agent."""
    print(f"  🕵️‍♂️ [Agent: {agent_name}] Analyzing code...")
    messages = [
        SystemMessage(content=role_prompt),
        HumanMessage(content=f"Review this PySpark code:\n\n{code_content}")
    ]
    start_time = time.time()
    response = llm.invoke(messages)
    latency = time.time() - start_time
    print(f"     ✅ {agent_name} finished in {latency:.1f}s")
    return response.content, latency

def agent_security(code):
    prompt = (
        "You are a strict Cloud Security Architect. Your ONLY job is to find security vulnerabilities "
        "in the provided code, such as hardcoded passwords, AWS keys, PII leaks, or unencrypted paths. "
        "If you find issues, list them. If no issues, reply 'Security: Passed'."
    )
    return call_agent(prompt, code, "Security")

def agent_performance(code):
    prompt = (
        "You are a Databricks Performance Engineer. Your ONLY job is to find PySpark performance bottlenecks "
        "like using Pandas for big data, missing broadcast joins, or using .collect() improperly. "
        "List the bottlenecks and provide the PySpark alternative."
    )
    return call_agent(prompt, code, "Performance")

def agent_code_quality(code):
    prompt = (
        "You are a Python Clean Code Specialist. Your ONLY job is to check for readability, missing docstrings, "
        "bad variable names, and lack of modularity. Provide 2-3 brief bullet points for improvement."
    )
    return call_agent(prompt, code, "Code Quality")

# --- 4. Main Orchestration Logic ---

def orchestrate_review(file_path):
    print(f"\n📂 Starting Multi-Agent Review for: {os.path.basename(file_path)}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        code_content = f.read()

    run_name = f"MultiAgent_{os.path.basename(file_path).split('.')[0]}"
    
    with mlflow.start_run(run_name=run_name):
        pipeline_start = time.time()
        
        # 1. Run Security Agent
        sec_report, sec_lat = agent_security(code_content)
        
        # 2. Run Performance Agent
        perf_report, perf_lat = agent_performance(code_content)
        
        # 3. Run Code Quality Agent
        qual_report, qual_lat = agent_code_quality(code_content)
        
        # 4. Synthesize Final Report
        final_report = f"""# Multi-Agent Code Review: {os.path.basename(file_path)}

## 🛡️ Security Architect's Review
{sec_report}

## 🚀 Performance Engineer's Review
{perf_report}

## 🧹 Code Quality Specialist's Review
{qual_report}
"""
        total_latency = time.time() - pipeline_start
        
        # Log all metrics and the compiled report to MLflow
        mlflow.log_metric("latency_security", sec_lat)
        mlflow.log_metric("latency_performance", perf_lat)
        mlflow.log_metric("latency_quality", qual_lat)
        mlflow.log_metric("latency_total", total_latency)
        
        mlflow.log_text(code_content, f"original_{os.path.basename(file_path)}")
        mlflow.log_text(final_report, "final_multi_agent_report.md")
        
        print(f"🏁 Review completed in {total_latency:.1f}s. Report uploaded to MLflow.")

if __name__ == "__main__":
    # Updated to include all 3 notebooks!
    notebooks = [
        "src/bronze_to_silver.py", 
        "src/silver_to_gold.py",
        "src/gold_to_analytics.py"
    ]
    
    print("🚀 Firing up the Specialized AI Swarm for all 3 Notebooks...")
    for nb in notebooks:
        if os.path.exists(nb):
            orchestrate_review(nb)
        else:
            print(f"⚠️ Warning: File {nb} not found.")