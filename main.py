"""
AI Data Science Copilot - Main Application Entrypoint

This script coordinates configurations, initializations, and bootstrapper rules 
to run the Google ADK Multi-Agent Team and execute data science tasks.
"""

import sys
from config.config import validate_environment
from agents.planner_agent import PlannerAgent

def main():
    print("Initializing AI Data Science Copilot...")
    
    # Verify environment keys (e.g. GEMINI_API_KEY)
    validate_environment()
    
    # 1. Instantiate the single Planner Agent (Coordinator)
    coordinator = PlannerAgent()
    
    # 2. Simulate receiving uploaded dataset info (e.g., from a CSV upload)
    sample_dataset_info = {
        "filename": "customer_churn.csv",
        "shape": (5000, 7),
        "target_variable": "churned",
        "task_type": "classification",
        "columns": ["customer_id", "age", "monthly_charges", "total_charges", "tenure", "support_calls", "churned"]
    }
    
    # 3. Trigger the workflow pipeline coordination
    run_results = coordinator.coordinate_workflow(sample_dataset_info)
    
    print(f"\nExecution Summary:")
    print(f"Status: {run_results['status']}")
    print(f"Best Model Selected: {run_results['best_model']}")
    print(f"Final Model Score: {run_results['accuracy_metric']}")
    print(f"Saved Report Path: {run_results['report_path']}")

if __name__ == "__main__":
    main()

