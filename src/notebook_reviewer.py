import os
import time
from typing import TypedDict
import mlflow
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

# 1. Setup MLflow Tracking
mlflow.set_tracking_uri("databricks://dev")
user_email = "1109souravkumar@gmail.com" 
experiment_path = f"/Users/{user_email}/notebook_code_reviews"
mlflow.set_experiment(experiment_path)

# 2. Initialize Local LLM via LangChain
llm = ChatOpenAI(
    model="qwen2.5-coder:3b",
    api_key="ollama-local",
    base_url="http://localhost:11434/v1",
    temperature=0.1 # Very low temperature for analytical consistency
)

# 3. Define Graph State
class ReviewState(TypedDict):
    file_path: str
    code_content: str
    review_report: str

# --- 4. Define Nodes ---

def node_read_notebook(state: ReviewState):
    print(f"\n[Node: Reader] Reading Databricks notebook: {state['file_path']}...")
    try:
        with open(state['file_path'], 'r', encoding='utf-8') as file:
            content = file.read()
        return {"code_content": content}
    except Exception as e:
        return {"code_content": f"Error reading file: {e}"}

def node_analyze_code(state: ReviewState):
    print("\n[Node: Reviewer] Analyzing code for Databricks best practices...")
    
    system_prompt = (
        "You are a Senior Databricks Data Engineer and strict Code Reviewer. "
        "Review the provided Databricks notebook code. Look for:\n"
        "1. Performance issues (e.g., using Pandas instead of PySpark for big data).\n"
        "2. Anti-patterns (e.g., iterating over rows, hardcoded paths).\n"
        "3. Readability and maintainability.\n"
        "Output a professional Code Review Report with bullet points."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Review this Databricks notebook:\n\n{state['code_content']}")
    ]
    
    response = llm.invoke(messages)
    return {"review_report": response.content}

# --- 5. Build the Graph ---

workflow = StateGraph(ReviewState)

workflow.add_node("read", node_read_notebook)
workflow.add_node("review", node_analyze_code)

workflow.set_entry_point("read")
workflow.add_edge("read", "review")
workflow.add_edge("review", END)

app = workflow.compile()

# --- 6. Execution and Tracking ---
if __name__ == "__main__":
    target_notebook = "src/data_processing_notebook.py"
    
    with mlflow.start_run(run_name="qwen_notebook_review"):
        start_time = time.time()
        
        # Run the graph
        final_state = app.invoke({"file_path": target_notebook})
        
        total_time = time.time() - start_time
        
        print("\n=== CODE REVIEW REPORT ===")
        print(final_state["review_report"])
        print("==========================\n")
        
        # Log to Databricks
        mlflow.log_param("reviewed_file", target_notebook)
        mlflow.log_metric("review_latency_seconds", total_time)
        mlflow.log_text(final_state["code_content"], "original_notebook_code.py")
        mlflow.log_text(final_state["review_report"], "code_review_report.md")
        
        print(f"✅ Code Review Complete in {total_time:.2f}s. Report uploaded to Databricks MLflow.")