import mlflow
import time
import subprocess
import os
from openai import OpenAI
from ddgs import DDGS

# 1. Initialize Clients
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama-local")
MODEL_NAME = "qwen2.5-coder:3b"

mlflow.set_tracking_uri("databricks://dev")
user_email = "1109souravkumar@gmail.com" 
experiment_path = f"/Users/{user_email}/multi_agent_llm_experiment"
mlflow.set_experiment(experiment_path)

# --- NEW TOOLS ---

def tool_web_search(query):
    """Tool: Searches the web and returns a summarized context."""
    print(f"\n[Tool: Web Search] Searching for: '{query}'...")
    results = DDGS().text(query, max_results=3)
    context = "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    return context

def tool_execute_code(code_string):
    """Tool: Saves the code to a file and executes it, capturing stdout/stderr."""
    print("\n[Tool: Code Executor] Running the generated code locally...")
    
    # Strip markdown code blocks if the model included them
    clean_code = code_string.replace("```python", "").replace("```", "").strip()
    
    file_name = "temp_agent_execution.py"
    with open(file_name, "w", encoding="utf-8") as f:
        f.write(clean_code)
        
    try:
        # Run the script and capture the terminal output
        result = subprocess.run(["python", file_name], capture_output=True, text=True, timeout=15)
        
        # Clean up the temp file
        os.remove(file_name)
        
        if result.returncode == 0:
            return f"SUCCESS:\n{result.stdout}"
        else:
            return f"ERROR:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        os.remove(file_name)
        return "ERROR: Execution timed out (infinite loop?)."

# --- AGENTS ---

def agent_generator(task_prompt, search_context=""):
    """Agent 1: Writes code, optionally using web search context."""
    print(f"\n[Agent 1: Generator] Drafting code...")
    start_time = time.time()
    
    system_prompt = "You are an expert Python developer. Output ONLY raw executable Python code. No explanations, no markdown blocks."
    if search_context:
        system_prompt += f"\nUse this up-to-date web context to help:\n{search_context}"
        
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt}
        ],
        temperature=0.2
    )
    
    return response.choices[0].message.content, (time.time() - start_time)

def agent_reviewer(generated_code, execution_logs):
    """Agent 2: Fixes the code based on the actual terminal output."""
    print("\n[Agent 2: Reviewer] Analyzing execution logs to fix the code...")
    start_time = time.time()
    
    prompt = f"The following code was executed. Here are the terminal logs:\n\n{execution_logs}\n\nOriginal Code:\n{generated_code}\n\nFix any errors and output ONLY the corrected raw Python code."
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a debugger. Output only raw code."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )
    
    return response.choices[0].message.content, (time.time() - start_time)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # A task that requires knowing current information and executing code
    task = "Write a Python script that prints out the current price of Bitcoin. Do not use an API key, just print a hardcoded value based on your web search context."
    
    with mlflow.start_run(run_name="qwen_active_agents"):
        # 1. Search the web to get real-time context
        web_context = tool_web_search("Current price of Bitcoin today")
        
        # 2. Generate code with that context
        draft_code, gen_lat = agent_generator(task, web_context)
        
        # 3. Execute the drafted code
        execution_output = tool_execute_code(draft_code)
        print(f"Execution Output:\n{execution_output}")
        
        # 4. If it failed, have Agent 2 review and fix it
        final_code = draft_code
        rev_lat = 0
        if "ERROR:" in execution_output:
            final_code, rev_lat = agent_reviewer(draft_code, execution_output)
            print("\n[Pipeline] Code was fixed by Agent 2.")
            # Verify the fix
            execution_output = tool_execute_code(final_code)
            print(f"Fixed Execution Output:\n{execution_output}")
        
        # Log to MLflow
        mlflow.log_metric("total_latency", gen_lat + rev_lat)
        mlflow.log_text(final_code, "final_executable_code.py")
        mlflow.log_text(execution_output, "terminal_logs.txt")
        
        print("\n✅ Active Pipeline Complete. Metrics synced to Databricks MLflow.")