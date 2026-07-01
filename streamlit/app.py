"""
AI Data Science Copilot - Streamlit Presentation Layer

This module implements a clean, simple, and beginner-friendly Streamlit web app
for uploading datasets, profiling data, training regression/classification baselines,
reviewing expert recommendations, and downloading executive reports.
It reuses existing project logic and MCP server tools.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import streamlit as st

# Ensure project root is in python path to handle relative imports correctly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import DATA_DIR, REPORTS_DIR, validate_environment
from mcp_server.server import read_dataset, perform_eda, train_model, generate_report

# Keys used in st.session_state
SESSION_KEYS = [
    "uploaded_file_name",
    "dataset_info",
    "eda_results",
    "model_results",
    "report_content",
    "analysis_completed"
]


def initialize_session_state() -> None:
    """
    Initializes necessary Streamlit session state keys.
    """
    for key in SESSION_KEYS:
        if key not in st.session_state:
            st.session_state[key] = None if key != "analysis_completed" else False


def reset_app_state() -> None:
    """
    Clears all cached calculations and resets the app state.
    """
    for key in SESSION_KEYS:
        st.session_state[key] = None if key != "analysis_completed" else False


def extract_recommendations(report_content: str) -> str:
    """
    Helper function to parse the recommendations section from the final markdown report.

    Args:
        report_content: The full report markdown string.

    Returns:
        The extracted recommendations section.
    """
    section_delimiter = "## 4. Final Recommendations"
    if section_delimiter in report_content:
        parts = report_content.split(section_delimiter)
        recommendations = parts[1].split("---")[0].strip()
        return recommendations
    return "Recommendations summary is not available in the generated report."


def main() -> None:
    # Set page configuration using native Streamlit properties
    st.set_page_config(
        page_title="AI Data Science Copilot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    initialize_session_state()

    # Application Header
    st.title("🤖 AI Data Science Copilot")
    st.write("An automated AI companion to analyze your datasets and train baseline models.")
    st.write("---")

    # Sidebar for configuration and agent info
    st.sidebar.header("Configuration")
    
    # Validate API key environment settings
    api_key_valid = validate_environment()
    if api_key_valid:
        st.sidebar.success("GEMINI_API_KEY detected.")
    else:
        st.sidebar.warning("GEMINI_API_KEY is missing. System will run in mockup mode.")

    # Reset option
    if st.sidebar.button("Reset Application"):
        reset_app_state()
        st.rerun()

    st.sidebar.write("---")
    st.sidebar.markdown(
        """
        **Workflow Phases:**
        1. **EDA**: Data profiling, missing rates, and value distributions.
        2. **Modeling**: Target column task detection, preprocessing, and training.
        3. **Reporting**: Synthesis of model scores and next-step recommendations.
        """
    )

    # 1. Upload CSV
    st.header("1. Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload your dataset (CSV format)",
        type=["csv"],
        help="Upload a CSV file containing your dataset."
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name
        
        # Check if a new file has been uploaded
        if st.session_state["uploaded_file_name"] != file_name:
            reset_app_state()
            st.session_state["uploaded_file_name"] = file_name
            
            # Save the uploaded file locally inside the project's data directory
            os.makedirs(DATA_DIR, exist_ok=True)
            local_file_path = DATA_DIR / "uploaded_dataset.csv"
            
            try:
                # Retrieve and write raw bytes
                file_bytes = uploaded_file.getvalue()
                if len(file_bytes) == 0:
                    st.error("The uploaded CSV file is empty. Please upload a valid CSV.")
                    return
                
                local_file_path.write_bytes(file_bytes)
                
                # Double check that file is parseable by Pandas
                try:
                    df = pd.read_csv(local_file_path)
                    if df.empty or len(df.columns) == 0:
                        st.error("The uploaded CSV does not contain valid tabular data.")
                        return
                except Exception as parse_error:
                    st.error(f"Error reading CSV structure: {str(parse_error)}")
                    if local_file_path.exists():
                        os.remove(local_file_path)
                    return
                
                # 2. Preview Dataset: Extract stats using the read_dataset MCP tool
                with st.spinner("Extracting dataset statistics..."):
                    dataset_info = read_dataset(str(local_file_path))
                    st.session_state["dataset_info"] = dataset_info
                    
            except Exception as e:
                st.error(f"An error occurred while uploading the file: {str(e)}")
                return

        # Fetch active stats from state
        dataset_info = st.session_state["dataset_info"]
        if dataset_info is not None and dataset_info.get("status") == "success":
            shape = dataset_info.get("shape", (0, 0))
            columns = dataset_info.get("columns", [])
            dtypes = dataset_info.get("dtypes", {})
            missing_values = dataset_info.get("missing_values", {})
            duplicate_rows = dataset_info.get("duplicate_rows", 0)
            preview_records = dataset_info.get("preview", [])

            # Display high-level stats summary
            st.header("2. Dataset Overview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows x Columns", f"{shape[0]} rows × {shape[1]} columns")
            with col2:
                st.metric("Duplicate Rows", f"{duplicate_rows}")
            with col3:
                total_missing = sum(missing_values.values())
                st.metric("Total Missing Values", f"{total_missing}")

            # Expandable preview section
            with st.expander("Explore Dataset Preview & Schema", expanded=True):
                tab_preview, tab_schema = st.tabs(["Data Preview", "Column Specifications"])
                
                with tab_preview:
                    if preview_records:
                        st.dataframe(pd.DataFrame(preview_records), use_container_width=True)
                    else:
                        st.info("No data preview available.")

                with tab_schema:
                    # Construct schema summary
                    schema_list = []
                    for col in columns:
                        missing_count = missing_values.get(col, 0)
                        missing_pct = (missing_count / shape[0]) * 100 if shape[0] > 0 else 0.0
                        schema_list.append({
                            "Column": col,
                            "Data Type": dtypes.get(col, "unknown"),
                            "Missing Count": missing_count,
                            "Missing Percentage": f"{missing_pct:.2f}%"
                        })
                    st.dataframe(pd.DataFrame(schema_list), use_container_width=True)

            # 3. Select Target Column
            st.header("3. Select Target Column")
            target_column = st.selectbox(
                "Select target variable to predict:",
                options=columns,
                index=len(columns) - 1 if columns else 0,
                help="The Model Agent will predict this column using the other columns as features."
            )

            # 4. Run AI Analysis
            st.header("4. Run AI Analysis")
            if st.button("Start Auto-ML Workflow"):
                local_file_path = DATA_DIR / "uploaded_dataset.csv"
                
                # Reset previous results before running pipeline
                for k in ["eda_results", "model_results", "report_content"]:
                    st.session_state[k] = None
                st.session_state["analysis_completed"] = False

                try:
                    # Phase 1: EDA
                    with st.spinner("Phase 1/3: Running exploratory analysis & saving distributions..."):
                        eda_results = perform_eda(str(local_file_path))
                        st.session_state["eda_results"] = eda_results

                    # Phase 2: Model Training
                    with st.spinner("Phase 2/3: Preprocessing dataset & training baseline model..."):
                        model_results = train_model(str(local_file_path), target_column)
                        st.session_state["model_results"] = model_results

                    # Phase 3: Reporting
                    with st.spinner("Phase 3/3: Synthesizing evaluations & generating markdown report..."):
                        report_content = generate_report(eda_results, model_results)
                        st.session_state["report_content"] = report_content

                    st.session_state["analysis_completed"] = True
                    st.success("Workflow pipeline completed successfully!")

                except Exception as e:
                    st.error(f"Workflow execution failed: {str(e)}")

            # Display outputs if workflow is run and saved in session state
            if st.session_state["analysis_completed"]:
                st.write("---")
                st.header("5. Analysis & Model Results")

                eda_res = st.session_state["eda_results"]
                model_res = st.session_state["model_results"]
                report_md = st.session_state["report_content"]

                # Use simple tabs to display results
                tab_eda, tab_model, tab_recs, tab_download = st.tabs([
                    "EDA Summary & Plots",
                    "Model Performance",
                    "Recommendations",
                    "Download Report"
                ])

                # 5. Display EDA Summary
                with tab_eda:
                    st.subheader("Exploratory Data Analysis Summary")
                    if eda_res and "summary_text" in eda_res:
                        st.markdown(eda_res["summary_text"])
                    
                    st.write("---")
                    st.subheader("Distribution Visualizations")
                    
                    hist_path = REPORTS_DIR / "histograms.png"
                    box_path = REPORTS_DIR / "boxplots.png"

                    col_hist, col_box = st.columns(2)
                    with col_hist:
                        if hist_path.exists():
                            st.image(str(hist_path), caption="Feature Histograms", use_container_width=True)
                        else:
                            st.info("Histogram plot file not found.")
                    with col_box:
                        if box_path.exists():
                            st.image(str(box_path), caption="Feature Boxplots", use_container_width=True)
                        else:
                            st.info("Boxplot plot file not found.")

                # 6. Display Model Performance
                with tab_model:
                    st.subheader("Model Performance Details")
                    if model_res:
                        model_name = model_res.get("model_name", "Baseline Model")
                        task_type = model_res.get("task_type", "Classification").capitalize()
                        metrics = model_res.get("metrics", {})

                        # Display baseline metrics in columns
                        metric_cols = st.columns(len(metrics) + 2 if metrics else 2)
                        with metric_cols[0]:
                            st.metric("Algorithm Trained", model_name)
                        with metric_cols[1]:
                            st.metric("Task Type", task_type)

                        col_idx = 2
                        for m_key, m_val in metrics.items():
                            with metric_cols[col_idx]:
                                st.metric(m_key.upper().replace("_", " "), f"{m_val:.4f}")
                            col_idx += 1

                        st.write("---")
                        st.subheader("Model Summary")
                        st.markdown(model_res.get("summary_text", ""))
                    else:
                        st.info("Model details not available.")

                # 7. Display Recommendations
                with tab_recs:
                    st.subheader("Expert Machine Learning Recommendations")
                    if report_md:
                        recommendations_text = extract_recommendations(report_md)
                        st.markdown(recommendations_text)
                    else:
                        st.info("Recommendations not available.")

                # 8. Download Markdown Report
                with tab_download:
                    st.subheader("Download Full Executive Report")
                    if report_md:
                        st.download_button(
                            label="Download Report as Markdown (.md)",
                            data=report_md,
                            file_name="executive_summary.md",
                            mime="text/markdown"
                        )
                        st.write("---")
                        st.subheader("Full Report Preview")
                        st.markdown(report_md)
                    else:
                        st.info("Report content not available.")


if __name__ == "__main__":
    main()
