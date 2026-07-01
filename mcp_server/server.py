"""
MCP Server - AI Data Science Copilot

This module implements the Model Context Protocol (MCP) server using FastMCP.
It exposes four core tools to read datasets, perform profiling (via EDAAgent), 
train algorithms (via ModelAgent), and output markdown reports (via ReportAgent).
"""

import os
import pandas as pd
from typing import Dict, Any
from fastmcp import FastMCP

# Import the Google ADK agents
from agents.eda_agent import EDAAgent
from agents.model_agent import ModelAgent
from agents.report_agent import ReportAgent

# Initialize the FastMCP server for the Copilot
mcp = FastMCP("Data Science Copilot Server")


@mcp.tool()
def read_dataset(file_path: str) -> Dict[str, Any]:
    """
    Reads a CSV dataset and extracts basic structural metadata including shape, 
    columns, datatypes, missing values, duplicates, and top 5 rows preview.

    Args:
        file_path: Path to the CSV dataset.

    Returns:
        A dictionary containing structural info and preview data.
    """
    print(f"[MCP Tool: read_dataset] Reading {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise ValueError(f"Error loading CSV file: {str(e)}")

    if df.empty:
        raise ValueError("The provided CSV file is empty.")

    # Calculate statistics
    shape = df.shape
    columns = list(df.columns)
    dtypes = df.dtypes.astype(str).to_dict()
    missing_values = df.isnull().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    
    # Get top 5 rows preview
    preview = df.head(5).fillna("NaN").to_dict(orient="records")

    return {
        "status": "success",
        "file_name": os.path.basename(file_path),
        "shape": shape,
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "preview": preview
    }


@mcp.tool()
def perform_eda(file_path: str) -> Dict[str, Any]:
    """
    Triggers the EDA Agent to analyze a dataset, generate statistics, 
    save distribution plots (histograms/boxplots), and write a natural language summary.

    Args:
        file_path: Path to the CSV dataset.

    Returns:
        A dictionary containing the full EDA statistics and LLM summary text.
    """
    print(f"[MCP Tool: perform_eda] Triggering EDAAgent on {file_path}")
    agent = EDAAgent()
    
    # The analyze method returns shape, columns, missing values, correlation, and LLM summary
    results = agent.analyze(file_path=file_path)
    return results


@mcp.tool()
def train_model(file_path: str, target_column: str) -> Dict[str, Any]:
    """
    Triggers the Model Agent to preprocess data, detect the task type, 
    train a baseline Logistic or Linear Regression model, and evaluate its metrics.

    Args:
        file_path: Path to the CSV dataset.
        target_column: The target column to predict.

    Returns:
        A dictionary containing trained model name, metrics, and evaluation summaries.
    """
    print(f"[MCP Tool: train_model] Triggering ModelAgent on {file_path} targeting {target_column}")
    agent = ModelAgent()
    
    # The train_and_evaluate method handles encoding, splitting, fitting, scoring, and summarizing
    results = agent.train_and_evaluate(file_path=file_path, target_column=target_column)
    
    # Remove the un-serializable raw sklearn model object from the return payload to prevent RPC error
    if "trained_model_object" in results:
        del results["trained_model_object"]
        
    return results


@mcp.tool()
def generate_report(eda_results: Dict[str, Any], model_results: Dict[str, Any]) -> str:
    """
    Triggers the Report Agent to compile the EDA insights and modeling metrics 
    into a structured executive summary report in Markdown format.

    Args:
        eda_results: Dictionary containing the results of perform_eda.
        model_results: Dictionary containing the results of train_model.

    Returns:
        A string containing the raw markdown report text.
    """
    print("[MCP Tool: generate_report] Triggering ReportAgent to write markdown report")
    agent = ReportAgent()
    
    # The generate_report method creates the reports/executive_summary.md file and returns the text
    report_content = agent.generate_report(eda_results=eda_results, model_results=model_results)
    return report_content


if __name__ == "__main__":
    # Start the FastMCP server (will host in standard stdio or SSE mode)
    mcp.run()
