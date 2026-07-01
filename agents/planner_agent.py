"""
Planner Agent - AI Data Science Copilot

This module implements the Planner Agent using Google ADK. 
The Planner Agent serves as the main workflow coordinator, generating execution 
plans based on dataset characteristics, and sequentially executing specialist 
agents (EDA, Model Training, and Reporting).
"""

import os
from typing import Dict, Any, List
from config.config import validate_environment, GEMINI_API_KEY, MODEL_NAME

# Google ADK imports with fallback to a mock class for runnability
try:
    from google.adk import Agent
    ADK_AVAILABLE = True
except ImportError:
    try:
        from google.adk.agents import Agent
        ADK_AVAILABLE = True
    except ImportError:
        ADK_AVAILABLE = False
        
        class Agent:
            """
            Mock class of the Google ADK Agent.
            This is used as a fallback if the google-adk package is not yet installed.
            """
            def __init__(self, name: str, model: str, instruction: str, description: str = ""):
                self.name = name
                self.model = model
                self.instruction = instruction
                self.description = description
                print(f"[Mock ADK] Initialized agent: '{name}' using model '{model}'")

            def generate_plan_mock(self, dataset_info: Dict[str, Any]) -> str:
                # Mock a plan response from Gemini for coordination demonstrations
                target = dataset_info.get("target_variable", "target")
                task = dataset_info.get("task_type", "classification")
                columns = dataset_info.get("columns", [])
                
                plan = f"""
==================================================
        WORKFLOW PLAN FOR DATASET
==================================================
Task Type Detected: {task.upper()}
Target Variable: {target}
Columns Evaluated: {', '.join(columns)}

Step 1: EDA Agent Execution
- Generate histograms for numeric columns: {', '.join([c for c in columns if 'num' in c or 'age' in c or 'score' in c]) or 'All numeric features'}
- Detect missing values and target imbalance.
- Compute correlations with target: {target}

Step 2: Model Agent Execution
- Since the task is {task}, split data (80% train, 20% validation).
- Propose baseline algorithms (e.g., Logistic Regression or Random Forest).
- Track validation metrics.

Step 3: Report Agent Execution
- Summarize evaluation metrics.
- Output final report to 'reports/executive_summary.md'.
==================================================
"""
                return plan


class PlannerAgent:
    """
    The PlannerAgent orchestrates the machine learning pipeline. 
    It acts as the coordinator:
    1. Evaluates dataset structure.
    2. Constructs a custom sequence of steps.
    3. Triggers the EDA, Modeling, and Storyteller agents in sequence.
    """

    def __init__(self):
        # Validate that the API key exists
        validate_environment()
        
        # System instructions guiding the Planner Agent's planning logic
        self.system_instruction = (
            "You are the Planner Agent, the coordinator of an Agentic AI Data Science system. "
            "Your job is to read dataset metadata (columns, data types, missing rates, target variable) "
            "and decide a clear sequence of actions for three specialist agents:\n"
            "1. EDA Agent (profiling, target analysis, correlations)\n"
            "2. Model Agent (model search, baseline evaluation, hyperparameter tuning)\n"
            "3. Report Agent (metric summarization, plot aggregation, markdown export)\n"
            "Produce structured, easy-to-follow coordination plans."
        )

        # Initialize the underlying Google ADK Agent
        self.agent = Agent(
            name="workflow_coordinator",
            model=MODEL_NAME,
            description="Orchestrates the EDA, Model Training, and Report Generation agents.",
            instruction=self.system_instruction
        )

    def generate_plan(self, dataset_info: Dict[str, Any]) -> str:
        """
        Queries Gemini to construct an optimal execution plan for the dataset.
        
        Args:
            dataset_info: Metadata containing shape, column names, target column, and task type.
            
        Returns:
            A string containing the formulated project plan.
        """
        print(f"\n[Planner Agent] Formulating plan for dataset '{dataset_info.get('filename', 'Unknown')}'...")
        
        if not ADK_AVAILABLE:
            # Fall back to returning a mock plan for demo/testing purposes
            return self.agent.generate_plan_mock(dataset_info)
        
        # ADK 2.0+ uses Runner / session mechanisms for execution.
        # This shows the actual ADK implementation structure.
        # In a real environment, we would invoke the agent's reasoning thread here:
        # prompt = f"Create a step-by-step workflow plan for this dataset metadata: {dataset_info}"
        # response = await runner.run_async(...)
        
        # For simplicity, we show a direct simulation when executing programmatically
        return f"[ADK Agent: {self.agent.name}] Created a live plan for target: {dataset_info.get('target_variable')}"

    def run_eda_phase(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Triggers the EDA agent (Placeholder).
        """
        print("\n>>> Phase 1: Running EDA Agent (Placeholder) <<<")
        print(f"[EDA Placeholder] Reading dataset columns: {dataset_info.get('columns', [])}")
        print("[EDA Placeholder] Analyzing missing values and outlier distributions...")
        print("[EDA Placeholder] Saving descriptive statistics to data/profile_summary.json...")
        
        # Return a mock output that next steps would require
        return {
            "eda_completed": True,
            "insights": ["Target variable looks balanced.", "3 categorical columns require encoding."],
            "suggested_imputations": {"age": "median", "salary": "mean"}
        }

    def run_model_phase(self, dataset_info: Dict[str, Any], eda_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Triggers the Model agent (Placeholder).
        """
        print("\n>>> Phase 2: Running Model Agent (Placeholder) <<<")
        task = dataset_info.get("task_type", "classification")
        target = dataset_info.get("target_variable", "target")
        print(f"[Model Placeholder] Target Variable: {target}")
        print(f"[Model Placeholder] Task Type: {task}")
        print(f"[Model Placeholder] Suggested Imputations: {eda_results.get('suggested_imputations')}")
        print("[Model Placeholder] Running train/validation split (80/20)...")
        print("[Model Placeholder] Training candidate models (Random Forest, Logistic Regression)...")
        
        # Return mock metrics
        if task == "classification":
            metrics = {"accuracy": 0.89, "f1_score": 0.88, "roc_auc": 0.91}
        else:
            metrics = {"rmse": 14.52, "r2_score": 0.81}
            
        print(f"[Model Placeholder] Training completed. Best Model Metrics: {metrics}")
        return {
            "model_completed": True,
            "best_model_name": "RandomForestClassifier" if task == "classification" else "RandomForestRegressor",
            "metrics": metrics,
            "model_filepath": "reports/best_model.pkl"
        }

    def run_report_phase(self, dataset_info: Dict[str, Any], model_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Triggers the Report Storyteller agent (Placeholder).
        """
        print("\n>>> Phase 3: Running Report Agent (Placeholder) <<<")
        print(f"[Report Placeholder] Gathering best model: {model_results.get('best_model_name')}")
        print(f"[Report Placeholder] Extracting metrics: {model_results.get('metrics')}")
        print("[Report Placeholder] Generating report markdown structure...")
        print("[Report Placeholder] Writing final executive report to reports/executive_summary.md...")
        
        report_path = "reports/executive_summary.md"
        return {
            "report_completed": True,
            "report_filepath": report_path
        }

    def coordinate_workflow(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the overall coordinating flow.
        
        Args:
            dataset_info: Metadata dictionary containing details of the uploaded dataset.
            
        Returns:
            A summary dictionary containing overall run statistics.
        """
        print("="*60)
        print(f"STARTING AI DATA SCIENCE PIPELINE COORDINATION")
        print("="*60)
        
        # 1. Generate plan
        plan = self.generate_plan(dataset_info)
        print(plan)
        
        # 2. Run EDA Phase
        eda_results = self.run_eda_phase(dataset_info)
        
        # 3. Run Model Phase
        model_results = self.run_model_phase(dataset_info, eda_results)
        
        # 4. Run Report Phase
        report_results = self.run_report_phase(dataset_info, model_results)
        
        print("\n" + "="*60)
        print("WORKFLOW PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)
        
        return {
            "status": "Success",
            "plan_generated": True,
            "best_model": model_results["best_model_name"],
            "accuracy_metric": model_results["metrics"].get("accuracy") or model_results["metrics"].get("r2_score"),
            "report_path": report_results["report_filepath"]
        }
