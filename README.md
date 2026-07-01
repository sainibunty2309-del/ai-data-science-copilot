# AI Data Science Copilot

A production-quality Kaggle Agentic AI Capstone project built with Google ADK (Agent Development Kit), Streamlit, and Model Context Protocol (MCP).

## Project Structure

*   `agents/`: Google ADK multi-agent definitions, roles, and instructions.
*   `mcp/`: Model Context Protocol server codebase and tool bindings.
*   `streamlit/`: Presentational frontend code.
*   `utils/`: Helper utilities (security checks, common routines).
*   `config/`: App and agent parameter settings.
*   `data/`: Working folder for datasets.
*   `reports/`: Directory containing generated EDA and evaluation reports.
*   `main.py`: Entrypoint for orchestrating run cycles.

## Getting Started

1.  Clone this repository.
2.  Set up a Python virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Copy `.env.example` to `.env` and fill in your Gemini API Key:
    ```env
    GEMINI_API_KEY=your_gemini_api_key_here
    ```
