import os
import time
import subprocess
from typing import TypedDict
import mlflow
from ddgs import DDGS
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

# 1. Setup MLflow Tracking
mlflow.set_tracking_uri("databricks://dev")
user_email = "1109souravkumar@gmail.com" 
experiment_path = f"/Users/{user_email}/multi_agent_llm_experiment"
mlflow.set_experiment(experiment_path)

# 2. Initialize Local LLM via LangChain (pointing to Ollama)
llm = ChatOpenAI(
    model="qwen2.5-coder:3b",
    api_key="ollama-local",
    base_url="http://localhost:11434/v1",
    temperature=0.2
)

# 3. Define the Graph State
# This acts as the shared memory passed between all nodes
class AgentState(TypedDict):
    task: str
    search_context: str
    current_code: str
    execution_logs: str
    iteration_count: int

# --- 4. Define Nodes (The Actors) ---

def node_web_search(state: AgentState):
    print("\n[Node: Web Search] Gathering context...")
    results = DDGS().text(state["task"], max_results=3)
    context = "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    return {"search_context": context, "iteration_count": state.get("iteration_count", 0)}

def node_generator(state: AgentState):
    print("\n[Node: Generator] Drafting initial code...")
    system_prompt = f"You are an expert Python developer. Output ONLY raw executable Python code. No explanations. Context:\n{state.get('search_context', '')}"
    
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=state["task"])]
    response = llm.invoke(messages)
    return {"current_code": response.content}

def node_executor(state: AgentState):
    print("\n[Node: Executor] Running code locally...")
    clean_code = state["current_code"].replace("```python", "").replace("```", "").strip()
    file_name = "temp_langgraph_execution.py"
    
    with open(file_name, "w", encoding="utf-8") as f:
        f.write(clean_code)
        
    try:
        result = subprocess.run(["python", file_name], capture_output=True, text=True, timeout=15)
        os.remove(file_name)
        logs = f"SUCCESS:\n{result.stdout}" if result.returncode == 0 else f"ERROR:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        os.remove(file_name)
        logs = "ERROR: Execution timed out."
        
    print(f"Execution Logs:\n{logs.strip()}")
    return {"execution_logs": logs, "iteration_count": state["iteration_count"] + 1}

def node_reviewer(state: AgentState):
    print("\n[Node: Reviewer] Fixing code based on execution errors...")
    system_prompt = "You are a debugger. Output ONLY raw corrected Python code. No markdown."
    prompt = f"Execution logs:\n{state['execution_logs']}\n\nOriginal Code:\n{state['current_code']}\n\nFix the errors."
    
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    return {"current_code": response.content}

# --- 5. Define Conditional Routing ---

def should_continue(state: AgentState):
    """Determines whether to loop back to the reviewer or finish."""
    # If there is an error AND we haven't tried too many times, route to review
    if "ERROR:" in state.get("execution_logs", "") and state["iteration_count"] < 3:
        return "review"
    # Otherwise, end the graph
    return "end"

# --- 6. Build and Compile the Graph ---

workflow = StateGraph(AgentState)

# Add all nodes
workflow.add_node("search", node_web_search)
workflow.add_node("generate", node_generator)
workflow.add_node("execute", node_executor)
workflow.add_node("review", node_reviewer)

# Define the flow (Edges)
workflow.set_entry_point("search")
workflow.add_edge("search", "generate")
workflow.add_edge("generate", "execute")

# The Executor node branches dynamically based on success/failure
workflow.add_conditional_edges(
    "execute", 
    should_continue, 
    {
        "review": "review", # If should_continue returns "review", go to Reviewer
        "end": END          # If should_continue returns "end", finish the graph
    }
)

# After Reviewer fixes the code, send it back to Executor to test it again
workflow.add_edge("review", "execute")

# Compile into a runnable app
app = workflow.compile()

# --- 7. Execution and MLflow Tracking ---
if __name__ == "__main__":
    task = "Write a Python script that prints out the current price of Bitcoin today."
    
    with mlflow.start_run(run_name="langgraph_cyclic_agents"):
        start_time = time.time()
        
        # Invoke the graph with the initial state
        final_state = app.invoke({
            "task": task, 
            "iteration_count": 0
        })
        
        total_time = time.time() - start_time
        
        # Log telemetry to Databricks
        mlflow.log_metric("total_latency", total_time)
        mlflow.log_metric("total_iterations", final_state["iteration_count"])
        mlflow.log_text(final_state["current_code"], "final_langgraph_code.py")
        mlflow.log_text(final_state["execution_logs"], "langgraph_terminal_logs.txt")
        
        print(f"\n✅ LangGraph Pipeline Complete in {total_time:.2f}s. Metrics synced to Databricks.")