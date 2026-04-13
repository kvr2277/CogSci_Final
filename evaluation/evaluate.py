"""
Main evaluation script for running LLM analogy assessments.

This script loads the benchmark, queries LLMs using various prompting strategies,
and saves results for analysis.
"""

import json
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any

from config import (
    BENCHMARK_FILE_PATH, RESULTS_DIRECTORY_PATH, MODEL_CONFIGURATIONS,
    AVAILABLE_PROMPTING_STRATEGIES, MAXIMUM_RETRY_ATTEMPTS, RETRY_DELAY_SECONDS
)
from prompts import create_prompt_for_problem
from scoring import extract_answer_from_response, check_answer_correctness, determine_error_category

# Configure logging with explicit format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
evaluation_logger: logging.Logger = logging.getLogger(__name__)


def load_benchmark_from_file(benchmark_path: Path) -> Dict[str, Any]:
    """Load the analogy benchmark from JSON file."""
    file_handle = open(benchmark_path, 'r')
    benchmark_data: Dict[str, Any] = json.load(file_handle)
    file_handle.close()
    return benchmark_data


def execute_openai_api_call(prompt_text: str, model_config: Dict[str, Any]) -> Optional[str]:
    """Call OpenAI API and return response text."""
    try:
        import openai
        from config import OPENAI_API_KEY_VALUE

        openai_client = openai.OpenAI(api_key=OPENAI_API_KEY_VALUE)

        message_list: List[Dict[str, str]] = [{"role": "user", "content": prompt_text}]

        api_response = openai_client.chat.completions.create(
            model=model_config["model_name"],
            messages=message_list,
            max_tokens=model_config["max_tokens"],
            temperature=model_config["temperature"]
        )

        response_content: str = api_response.choices[0].message.content
        return response_content

    except Exception as error:
        evaluation_logger.error(f"OpenAI API error: {error}")
        return None


def execute_anthropic_api_call(prompt_text: str, model_config: Dict[str, Any]) -> Optional[str]:
    """Call Anthropic API and return response text."""
    try:
        import anthropic
        from config import ANTHROPIC_API_KEY_VALUE

        anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY_VALUE)

        message_list: List[Dict[str, str]] = [{"role": "user", "content": prompt_text}]

        api_response = anthropic_client.messages.create(
            model=model_config["model_name"],
            max_tokens=model_config["max_tokens"],
            messages=message_list
        )

        response_content: str = api_response.content[0].text
        return response_content

    except Exception as error:
        evaluation_logger.error(f"Anthropic API error: {error}")
        return None


def execute_model_api_call(prompt_text: str, model_identifier: str) -> Optional[str]:
    """Route API call to appropriate provider."""
    model_config: Dict[str, Any] = MODEL_CONFIGURATIONS[model_identifier]
    provider_name: str = model_config["provider"]

    current_attempt: int = 0
    response_text: Optional[str] = None

    while current_attempt < MAXIMUM_RETRY_ATTEMPTS:
        if provider_name == "openai":
            response_text = execute_openai_api_call(prompt_text, model_config)
        elif provider_name == "anthropic":
            response_text = execute_anthropic_api_call(prompt_text, model_config)
        else:
            evaluation_logger.error(f"Unknown provider: {provider_name}")
            return None

        if response_text is not None:
            return response_text

        current_attempt = current_attempt + 1
        evaluation_logger.warning(f"Retry {current_attempt}/{MAXIMUM_RETRY_ATTEMPTS} for {model_identifier}")
        time.sleep(RETRY_DELAY_SECONDS)

    return None


def evaluate_single_problem(problem_data: Dict[str, Any], model_identifier: str, prompting_strategy: str) -> Dict[str, Any]:
    """Evaluate a single problem and return results."""
    generated_prompt: str = create_prompt_for_problem(problem_data, prompting_strategy)

    start_timestamp: float = time.time()
    model_response: Optional[str] = execute_model_api_call(generated_prompt, model_identifier)
    elapsed_duration: float = time.time() - start_timestamp

    if model_response is None:
        failed_result: Dict[str, Any] = {
            "problem_id": problem_data["id"],
            "model": model_identifier,
            "strategy": prompting_strategy,
            "success": False,
            "error": "API call failed"
        }
        return failed_result

    extracted_answer: Optional[str] = extract_answer_from_response(model_response, problem_data["options"])
    is_answer_correct: bool = check_answer_correctness(extracted_answer, problem_data["correct"])

    error_category_value: Optional[str] = None
    if is_answer_correct == False and extracted_answer is not None:
        surface_distractor_value: Optional[str] = problem_data.get("surface_distractor")
        error_category_value = determine_error_category(
            extracted_answer,
            problem_data["correct"],
            surface_distractor_value,
            problem_data["options"]
        )

    evaluation_result: Dict[str, Any] = {
        "problem_id": problem_data["id"],
        "problem_type": problem_data["type"],
        "model": model_identifier,
        "strategy": prompting_strategy,
        "prompt": generated_prompt,
        "response": model_response,
        "extracted_answer": extracted_answer,
        "correct_answer": problem_data["correct"],
        "is_correct": is_answer_correct,
        "error_category": error_category_value,
        "annotations": problem_data["annotations"],
        "elapsed_time": elapsed_duration,
        "success": True
    }
    return evaluation_result


def run_full_evaluation(
    model_list: List[str],
    strategy_list: List[str],
    specific_problem_ids: Optional[List[int]] = None
) -> List[Dict[str, Any]]:
    """Run full evaluation across specified models and strategies."""

    benchmark_data: Dict[str, Any] = load_benchmark_from_file(BENCHMARK_FILE_PATH)
    problem_list: List[Dict[str, Any]] = benchmark_data["problems"]

    if specific_problem_ids is not None:
        filtered_problems: List[Dict[str, Any]] = []
        for problem in problem_list:
            if problem["id"] in specific_problem_ids:
                filtered_problems.append(problem)
        problem_list = filtered_problems

    evaluation_results: List[Dict[str, Any]] = []
    total_evaluations: int = len(problem_list) * len(model_list) * len(strategy_list)
    current_evaluation_count: int = 0

    for current_model in model_list:
        for current_strategy in strategy_list:
            evaluation_logger.info(f"Evaluating {current_model} with {current_strategy} strategy")

            for current_problem in problem_list:
                current_evaluation_count = current_evaluation_count + 1
                evaluation_logger.info(f"Progress: {current_evaluation_count}/{total_evaluations} - Problem {current_problem['id']}")

                single_result: Dict[str, Any] = evaluate_single_problem(current_problem, current_model, current_strategy)
                evaluation_results.append(single_result)

                # Rate limiting pause
                time.sleep(0.5)

    return evaluation_results


def save_results_to_file(results_list: List[Dict[str, Any]], output_filename: Optional[str] = None) -> Path:
    """Save evaluation results to JSON file."""
    RESULTS_DIRECTORY_PATH.mkdir(parents=True, exist_ok=True)

    if output_filename is None:
        current_timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"evaluation_{current_timestamp}.json"

    full_output_path: Path = RESULTS_DIRECTORY_PATH / output_filename

    output_file_handle = open(full_output_path, 'w')
    json.dump(results_list, output_file_handle, indent=2)
    output_file_handle.close()

    evaluation_logger.info(f"Results saved to {full_output_path}")
    return full_output_path


def main():
    argument_parser = argparse.ArgumentParser(description="Run LLM analogy evaluation")
    argument_parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-4"],
        choices=list(MODEL_CONFIGURATIONS.keys()),
        help="Models to evaluate"
    )
    argument_parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot"],
        choices=AVAILABLE_PROMPTING_STRATEGIES,
        help="Prompting strategies to use"
    )
    argument_parser.add_argument(
        "--problems",
        nargs="+",
        type=int,
        default=None,
        help="Specific problem IDs to evaluate (default: all)"
    )
    argument_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename for results"
    )

    parsed_arguments = argument_parser.parse_args()

    evaluation_logger.info(f"Starting evaluation with models: {parsed_arguments.models}")
    evaluation_logger.info(f"Prompting strategies: {parsed_arguments.strategies}")

    all_results: List[Dict[str, Any]] = run_full_evaluation(
        model_list=parsed_arguments.models,
        strategy_list=parsed_arguments.strategies,
        specific_problem_ids=parsed_arguments.problems
    )

    save_results_to_file(all_results, parsed_arguments.output)

    # Print summary statistics
    correct_count: int = 0
    total_count: int = 0
    for result in all_results:
        if result.get("success", False) == True:
            total_count = total_count + 1
            if result.get("is_correct", False) == True:
                correct_count = correct_count + 1

    print(f"\n{'='*50}")
    print(f"Evaluation Complete")
    print(f"{'='*50}")
    print(f"Total problems evaluated: {total_count}")
    print(f"Correct answers: {correct_count}")
    if total_count > 0:
        accuracy_percentage: float = (correct_count / total_count) * 100
        print(f"Accuracy: {accuracy_percentage:.1f}%")
    else:
        print("Accuracy: N/A")


if __name__ == "__main__":
    main()
