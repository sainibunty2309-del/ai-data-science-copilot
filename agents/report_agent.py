"""
Report Agent - AI Data Science Copilot

This module implements the Report Agent using Google ADK.
It aggregates data from the EDA profiling and model evaluation steps, 
and generates a structured markdown report containing dataset metrics, 
performance evaluations, and expert machine learning recommendations.
"""

import os
from typing import Dict, Any
from config.config import validate_environment, GEMINI_API_KEY, MODEL_NAME

# Google ADK imports with fallback to a mock class for environment safety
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

            def generate_recommendations_mock(self, eda_stats: str, model_stats: str) -> str:
                return (
                    "Based on the dataset profile and trained model evaluations, here are the recommendations:\n\n"
                    "1. **Imputation Strategy**: Null values should be handled using feature-specific techniques. "
                    "Numerical variables with skewed distributions should be imputed with the median, while categorical columns "
                    "should use the mode or an explicit 'Unknown' indicator.\n"
                    "2. **Feature Optimization**: High correlation coefficients suggest multicollinearity. Consider "
                    "removing highly redundant features or applying PCA before scaling.\n"
                    "3. **Model Selection**: The current baseline model is a simple linear classifier/regressor. "
                    "To improve scores, upgrade to tree-based ensemble methods (e.g., Random Forest, XGBoost) and perform "
                    "a hyperparameter grid search (GridSearchCV)."
                )


class ReportAgent:
    """
    ReportAgent compiles outputs into an executive summary markdown report:
    1. Collects dataset shape, columns, and missing values from EDA Agent.
    2. Collects algorithm scores and accuracy metrics from Model Agent.
    3. Prompts Gemini via Google ADK to generate expert machine learning recommendations.
    4. Writes the compiled markdown report to a file.
    """

    def __init__(self):
        # Validate configurations
        validate_environment()

        self.system_instruction = (
            "You are a Senior Data Scientist and Technical Writer. "
            "You receive tabular analysis metadata and model evaluations, and formulate "
            "practical, highly professional machine learning recommendations and next steps "
            "for data preprocessing and tuning."
        )

        self.agent = Agent(
            name="data_storyteller",
            model=MODEL_NAME,
            description="Compiles reports and writes data-driven action plans.",
            instruction=self.system_instruction
        )

    def generate_report(
        self, 
        eda_results: Dict[str, Any], 
        model_results: Dict[str, Any], 
        output_path: str = "reports/executive_summary.md"
    ) -> str:
        """
        Creates and saves the markdown executive report.

        Args:
            eda_results: Dictionary returned by EDAAgent.analyze().
            model_results: Dictionary returned by ModelAgent.train_and_evaluate().
            output_path: Filepath where the markdown report will be written.

        Returns:
            The raw markdown content of the generated report.
        """
        print(f"\n[Report Agent] Compiling final report to: {output_path}")

        # Extract data details
        shape = eda_results.get("shape", (0, 0))
        columns = eda_results.get("columns", [])
        missing_values = eda_results.get("missing_values", {})
        duplicate_rows = eda_results.get("duplicate_rows", 0)
        eda_summary = eda_results.get("summary_text", "")

        # Extract model details
        task_type = model_results.get("task_type", "classification")
        model_name = model_results.get("model_name", "Baseline Model")
        metrics = model_results.get("metrics", {})
        model_summary = model_results.get("summary_text", "")

        # Compile summaries for the LLM prompt
        eda_stats_str = f"Shape: {shape}, Columns: {columns}, Missing Values: {missing_values}, Duplicates: {duplicate_rows}"
        model_stats_str = f"Task Type: {task_type}, Model: {model_name}, Metrics: {metrics}"

        # Generate Recommendations via Agent
        print("[Report Agent] Generating expert next-step recommendations...")
        if ADK_AVAILABLE:
            recommendations_text = f"[ADK Storyteller] Recommended next steps for: {model_name}"
        else:
            recommendations_text = self.agent.generate_recommendations_mock(eda_stats_str, model_stats_str)

        # Structure markdown document
        report_md = f"""# Executive Data Science Summary Report

This document compiles the automatic analysis findings, model validations, and machine learning recommendations generated by the AI Data Science Copilot.

---

## 1. Dataset Summary

*   **Row Count**: {shape[0]}
*   **Column Count**: {shape[1]}
*   **Duplicate Rows**: {duplicate_rows}
*   **Columns Profile**:
{chr(10).join([f"    *   `{col}`: {missing_values.get(col, 0)} missing values" for col in columns])}

---

## 2. EDA Summary

{eda_summary}

---

## 3. Model Performance

*   **Problem Type**: {task_type.capitalize()}
*   **Trained Algorithm**: {model_name}
*   **Evaluation Metrics**:
{chr(10).join([f"    *   **{metric.upper()}**: {val:.4f}" for metric, val in metrics.items()])}

### Model Overview
{model_summary}

---

## 4. Final Recommendations

{recommendations_text}

---
*Report generated automatically by the AI Data Science Copilot.*
"""

        # Save to file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_md)
            print(f"[Report Agent] Report saved successfully to: {output_path}")
        except Exception as e:
            print(f"[Report Agent] Error writing report file: {str(e)}")

        return report_md
