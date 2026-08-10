import mlflow
import sys
from compute_tasks import compute_square, faulty_compute_cube

# 1. Connect local MLflow to your Databricks workspace via your authenticated profile
mlflow.set_tracking_uri("databricks://dev")


user_email = "1109souravkumar@gmail.com"
experiment_path = f"/Users/{user_email}/multi_agent_experiment"
mlflow.set_experiment(experiment_path)

print(f"Starting Multi-Agent Simulation. Tracking to: {experiment_path}")

# 3. Execute the run
with mlflow.start_run(run_name="agent_robustness_test"):
    # Log hyperparameters or agent configurations
    mlflow.log_param("agent_framework", "custom_python_orchestrator")
    mlflow.log_param("test_input_value", 3)
    
    tasks_succeeded = 0
    total_tasks = 2

    print("\n[Agent 1] Executing compute_square...")
    try:
        sq_result = compute_square(3)
        print(f"✅ Success! Square result: {sq_result}")
        mlflow.log_metric("square_result", sq_result)
        tasks_succeeded += 1
    except Exception as e:
        print(f"❌ Failed: {e}")

    print("\n[Agent 2] Executing faulty_compute_cube...")
    try:
        # This will trigger the bug (returns None) which we'll simulate catching
        cube_result = faulty_compute_cube(3)
        
        if cube_result is None:
            raise ValueError("Agent 2 returned None instead of a computed value.")
            
        print(f"✅ Success! Cube result: {cube_result}")
        mlflow.log_metric("cube_result", cube_result)
        tasks_succeeded += 1
    except Exception as e:
        print(f"❌ Agent 2 Failed as expected: {e}")
        # Log the failure reason to MLflow
        mlflow.log_param("agent_2_error", str(e))
    
    # 4. Log overall evaluation metrics
    success_rate = tasks_succeeded / total_tasks
    mlflow.log_metric("agent_success_rate", success_rate)
    
    if success_rate == 1.0:
        mlflow.set_tag("status", "SUCCESS")
    else:
        mlflow.set_tag("status", "PARTIAL_FAILURE")

print("\nSimulation complete. Metrics synced to Databricks MLflow.")