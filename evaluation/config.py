"""
Configuration settings for the analogy evaluation pipeline.
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# Project paths - explicitly typed
PROJECT_ROOT_PATH: Path = Path(__file__).parent.parent
BENCHMARK_FILE_PATH: Path = PROJECT_ROOT_PATH / "benchmark" / "analogy_benchmark.json"
RESULTS_DIRECTORY_PATH: Path = PROJECT_ROOT_PATH / "results"

# API Configuration - retrieved from environment variables
OPENAI_API_KEY_VALUE: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY_VALUE: str = os.getenv("ANTHROPIC_API_KEY", "")

# Model configurations dictionary with explicit typing
MODEL_CONFIGURATIONS: Dict[str, Dict[str, Any]] = {
    "gpt-4": {
        "provider": "openai",
        "model_name": "gpt-4",
        "max_tokens": 500,
        "temperature": 0.0
    },
    "gpt-3.5-turbo": {
        "provider": "openai",
        "model_name": "gpt-3.5-turbo",
        "max_tokens": 500,
        "temperature": 0.0
    },
    "claude-2": {
        "provider": "anthropic",
        "model_name": "claude-2.1",
        "max_tokens": 500,
        "temperature": 0.0
    },
    "claude-3-sonnet": {
        "provider": "anthropic",
        "model_name": "claude-3-sonnet-20240229",
        "max_tokens": 500,
        "temperature": 0.0
    }
}

# Available prompting strategies list
AVAILABLE_PROMPTING_STRATEGIES: List[str] = ["zero_shot", "chain_of_thought"]

# Evaluation configuration settings
MAXIMUM_RETRY_ATTEMPTS: int = 3
RETRY_DELAY_SECONDS: int = 2
REQUEST_TIMEOUT_SECONDS: int = 60
