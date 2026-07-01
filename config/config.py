"""
Configuration Loader - AI Data Science Copilot

This module loads environment variables from a .env file and sets up 
global paths and security configurations.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from .env if present
load_dotenv()

# Project root path setup
BASE_DIR = Path(__file__).resolve().parent.parent

# Paths for outputs and workspace data
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

# Core API credentials
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

def validate_environment():
    """
    Validates that necessary API keys are present in the environment.
    """
    if not GEMINI_API_KEY:
        print("WARNING: GEMINI_API_KEY is not set. Google ADK Agent requests will fail.")
        return False
    return True
