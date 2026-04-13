"""
Analysis script for processing and visualizing evaluation results.
"""

import json
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Any

# Add parent directory to path for imports
parent_directory: Path = Path(__file__).parent.parent / "evaluation"
sys.path.insert(0, str(parent_directory))

from scoring import compute_evaluation_metrics


def load_results_from_file(results_file_path: Path) -> List[Dict[str, Any]]:
    """Load evaluation results from JSON file."""
    file_handle = open(results_file_path, 'r')
    results_data: List[Dict[str, Any]] = json.load(file_handle)
    file_handle.close()
    return results_data


def print_metrics_summary(metrics_data: Dict[str, Any]) -> None:
    """Print formatted summary of metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 60)

    # Overall accuracy
    overall_metrics: Dict[str, Any] = metrics_data.get("overall", {})
    correct_value: int = overall_metrics.get('correct', 0)
    total_value: int = overall_metrics.get('total', 0)
    accuracy_value: float = overall_metrics.get('accuracy', 0)
    accuracy_percentage: float = accuracy_value * 100

    print(f"\nOverall Accuracy: {correct_value}/{total_value} ({accuracy_percentage:.1f}%)")

    # By problem type
    print("\n--- By Problem Type ---")
    problem_type_metrics: Dict[str, Dict[str, Any]] = metrics_data.get("by_problem_type", {})
    for problem_type, type_data in problem_type_metrics.items():
        type_correct: int = type_data['correct']
        type_total: int = type_data['total']
        type_accuracy: float = type_data['accuracy'] * 100
        print(f"  {problem_type:20s}: {type_correct:2d}/{type_total:2d} ({type_accuracy:.1f}%)")

    # By complexity
    print("\n--- By Relational Complexity ---")
    complexity_metrics: Dict[str, Dict[str, Any]] = metrics_data.get("by_complexity", {})
    for complexity_level, complexity_data in complexity_metrics.items():
        complexity_correct: int = complexity_data['correct']
        complexity_total: int = complexity_data['total']
        complexity_accuracy: float = complexity_data['accuracy'] * 100
        print(f"  {complexity_level:20s}: {complexity_correct:2d}/{complexity_total:2d} ({complexity_accuracy:.1f}%)")

    # By congruence
    print("\n--- By Surface-Structure Congruence ---")
    congruence_metrics: Dict[str, Dict[str, Any]] = metrics_data.get("by_congruence", {})
    for congruence_type, congruence_data in congruence_metrics.items():
        congruence_correct: int = congruence_data['correct']
        congruence_total: int = congruence_data['total']
        congruence_accuracy: float = congruence_data['accuracy'] * 100
        print(f"  {congruence_type:20s}: {congruence_correct:2d}/{congruence_total:2d} ({congruence_accuracy:.1f}%)")

    # Error breakdown
    print("\n--- Error Type Distribution ---")
    error_counts: Dict[str, int] = metrics_data.get("error_breakdown", {})
    total_errors: int = 0
    for count in error_counts.values():
        total_errors = total_errors + count

    if total_errors > 0:
        sorted_error_items: List[tuple] = sorted(error_counts.items(), key=lambda x: -x[1])
        for error_type, error_count in sorted_error_items:
            error_percentage: float = (error_count / total_errors) * 100
            print(f"  {error_type:25s}: {error_count:3d} ({error_percentage:.1f}%)")
    else:
        print("  No errors to categorize")

    print("\n" + "=" * 60)


def compare_model_performance(results_list: List[Dict[str, Any]]) -> None:
    """Compare performance across different models."""
    model_results_map: Dict[str, List[Dict[str, Any]]] = {}

    for result in results_list:
        if result.get("success") == True:
            model_name: str = result["model"]
            if model_name not in model_results_map:
                model_results_map[model_name] = []
            model_results_map[model_name].append(result)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for model_name, model_data_list in model_results_map.items():
        model_metrics: Dict[str, Any] = compute_evaluation_metrics(model_data_list)
        overall_metrics: Dict[str, Any] = model_metrics.get("overall", {})
        model_accuracy: float = overall_metrics.get('accuracy', 0) * 100

        print(f"\n{model_name}:")
        print(f"  Accuracy: {model_accuracy:.1f}%")

        # Congruency effect calculation
        congruence_data: Dict[str, Dict[str, Any]] = model_metrics.get("by_congruence", {})
        has_congruent: bool = "congruent" in congruence_data
        has_conflict: bool = "conflict" in congruence_data

        if has_congruent and has_conflict:
            congruent_accuracy: float = congruence_data["congruent"]["accuracy"]
            conflict_accuracy: float = congruence_data["conflict"]["accuracy"]
            effect_value: float = (congruent_accuracy - conflict_accuracy) * 100
            print(f"  Congruency Effect: {effect_value:.1f}% points")


def compare_prompting_strategies(results_list: List[Dict[str, Any]]) -> None:
    """Compare performance across prompting strategies."""
    strategy_results_map: Dict[str, List[Dict[str, Any]]] = {}

    for result in results_list:
        if result.get("success") == True:
            strategy_name: str = result["strategy"]
            if strategy_name not in strategy_results_map:
                strategy_results_map[strategy_name] = []
            strategy_results_map[strategy_name].append(result)

    print("\n" + "=" * 60)
    print("PROMPTING STRATEGY COMPARISON")
    print("=" * 60)

    for strategy_name, strategy_data_list in strategy_results_map.items():
        strategy_metrics: Dict[str, Any] = compute_evaluation_metrics(strategy_data_list)
        overall_metrics: Dict[str, Any] = strategy_metrics.get("overall", {})
        strategy_accuracy: float = overall_metrics.get('accuracy', 0) * 100

        print(f"\n{strategy_name}:")
        print(f"  Accuracy: {strategy_accuracy:.1f}%")


def analyze_chain_of_thought_responses(results_list: List[Dict[str, Any]]) -> None:
    """Analyze chain-of-thought responses for reasoning patterns."""
    cot_results_list: List[Dict[str, Any]] = []

    for result in results_list:
        if result.get("strategy") == "chain_of_thought":
            cot_results_list.append(result)

    if len(cot_results_list) == 0:
        return

    print("\n" + "=" * 60)
    print("CHAIN-OF-THOUGHT ANALYSIS")
    print("=" * 60)

    surface_mention_count: int = 0
    relation_mention_count: int = 0

    surface_keywords_list: List[str] = ["similar", "same", "like", "both", "also", "share"]
    relation_keywords_list: List[str] = ["relationship", "relation", "because", "causes", "leads to", "function"]

    for result in cot_results_list:
        response_text: str = result.get("response", "")
        response_lower: str = response_text.lower()

        has_surface_keyword: bool = False
        for keyword in surface_keywords_list:
            if keyword in response_lower:
                has_surface_keyword = True
                break

        if has_surface_keyword:
            surface_mention_count = surface_mention_count + 1

        has_relation_keyword: bool = False
        for keyword in relation_keywords_list:
            if keyword in response_lower:
                has_relation_keyword = True
                break

        if has_relation_keyword:
            relation_mention_count = relation_mention_count + 1

    total_cot_responses: int = len(cot_results_list)
    surface_percentage: float = (surface_mention_count / total_cot_responses) * 100
    relation_percentage: float = (relation_mention_count / total_cot_responses) * 100

    print(f"\nResponses mentioning surface features: {surface_mention_count}/{total_cot_responses} ({surface_percentage:.1f}%)")
    print(f"Responses mentioning relations: {relation_mention_count}/{total_cot_responses} ({relation_percentage:.1f}%)")


def main() -> None:
    """Main analysis entry point."""
    argument_parser = argparse.ArgumentParser(description="Analyze evaluation results")
    argument_parser.add_argument(
        "results_file",
        type=str,
        help="Path to results JSON file"
    )

    parsed_arguments = argument_parser.parse_args()
    results_file_path: Path = Path(parsed_arguments.results_file)

    file_exists: bool = results_file_path.exists()
    if file_exists == False:
        print(f"Error: Results file not found: {results_file_path}")
        sys.exit(1)

    results_data: List[Dict[str, Any]] = load_results_from_file(results_file_path)
    computed_metrics: Dict[str, Any] = compute_evaluation_metrics(results_data)

    print_metrics_summary(computed_metrics)
    compare_model_performance(results_data)
    compare_prompting_strategies(results_data)
    analyze_chain_of_thought_responses(results_data)


if __name__ == "__main__":
    main()
