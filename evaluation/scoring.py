"""
Response parsing, scoring, and error categorization module.
"""

import re
from typing import Optional, Dict, List, Any


def normalize_text_for_comparison(input_text: str) -> str:
    """Normalize text for comparison."""
    lowercased_text: str = input_text.lower()
    stripped_text: str = lowercased_text.strip()
    underscore_replaced: str = stripped_text.replace("_", " ")
    hyphen_replaced: str = underscore_replaced.replace("-", " ")
    return hyphen_replaced


def extract_answer_from_response(response_text: str, available_options: List[str]) -> Optional[str]:
    """
    Extract the selected answer from model response.

    Uses multiple strategies:
    1. Exact match of option in response
    2. Match after 'answer:' or 'answer is'
    3. Last word/phrase matching an option
    """
    if response_text is None or response_text == "":
        return None

    normalized_response: str = normalize_text_for_comparison(response_text)

    # Build mapping of normalized options to original options
    normalized_options_map: Dict[str, str] = {}
    for option in available_options:
        normalized_option: str = normalize_text_for_comparison(option)
        normalized_options_map[normalized_option] = option

    # Strategy 1: Look for answer pattern
    answer_pattern_list: List[str] = [
        r"(?:final answer|answer|my answer)(?:\s*is)?[:\s]+([^\n.]+)",
        r"(?:therefore|thus|so)[,\s]+(?:the answer is\s+)?([^\n.]+)",
        r"^([^\n.]+)$"  # Single line response
    ]

    for pattern in answer_pattern_list:
        regex_match = re.search(pattern, normalized_response, re.IGNORECASE)
        if regex_match is not None:
            candidate_text: str = normalize_text_for_comparison(regex_match.group(1))
            for normalized_opt, original_opt in normalized_options_map.items():
                if normalized_opt in candidate_text or candidate_text in normalized_opt:
                    return original_opt

    # Strategy 2: Find any exact option match in response
    for normalized_opt, original_opt in normalized_options_map.items():
        if normalized_opt in normalized_response:
            return original_opt

    # Strategy 3: Check last sentence
    sentence_list: List[str] = response_text.split('.')
    if len(sentence_list) > 0:
        last_sentence: str = sentence_list[-1]
        last_sentence_normalized: str = normalize_text_for_comparison(last_sentence)
        for normalized_opt, original_opt in normalized_options_map.items():
            if normalized_opt in last_sentence_normalized:
                return original_opt

    return None


def check_answer_correctness(extracted_answer: Optional[str], correct_answer: str) -> bool:
    """Check if extracted answer matches correct answer."""
    if extracted_answer is None:
        return False

    normalized_extracted: str = normalize_text_for_comparison(extracted_answer)
    normalized_correct: str = normalize_text_for_comparison(correct_answer)

    is_match: bool = (normalized_extracted == normalized_correct)
    return is_match


def determine_error_category(
    selected_answer: str,
    correct_answer: str,
    surface_distractor: Optional[str],
    available_options: List[str]
) -> str:
    """
    Categorize the type of error made.

    Error categories:
    - surface_matching: Selected based on surface features rather than structure
    - relational_misidentification: Identified wrong relation type
    - systematicity_failure: Failed to preserve relational structure
    - unknown: Cannot categorize
    """
    selected_normalized: str = normalize_text_for_comparison(selected_answer)

    # Check if selected the surface distractor
    if surface_distractor is not None:
        distractor_normalized: str = normalize_text_for_comparison(surface_distractor)
        if selected_normalized == distractor_normalized:
            return "surface_matching"

    # Check for related but incorrect option (relational error)
    correct_normalized: str = normalize_text_for_comparison(correct_answer)

    # If the selected answer is in options but different from correct
    is_in_options: bool = selected_answer in available_options
    is_different_from_correct: bool = selected_answer != correct_answer

    if is_in_options and is_different_from_correct:
        return "relational_misidentification"

    return "systematicity_failure"


def compute_evaluation_metrics(results_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute evaluation metrics from results."""

    # Filter successful evaluations
    successful_results: List[Dict[str, Any]] = []
    for result in results_list:
        if result.get("success", False) == True:
            successful_results.append(result)

    if len(successful_results) == 0:
        return {"error": "No successful evaluations"}

    total_count: int = len(successful_results)

    correct_count: int = 0
    for result in successful_results:
        if result.get("is_correct", False) == True:
            correct_count = correct_count + 1

    # Breakdown by problem type
    type_metrics_dict: Dict[str, Dict[str, Any]] = {}
    problem_type_list: List[str] = ["proportional", "narrative", "surface_conflict"]

    for problem_type in problem_type_list:
        type_filtered_results: List[Dict[str, Any]] = []
        for result in successful_results:
            if result.get("problem_type") == problem_type:
                type_filtered_results.append(result)

        if len(type_filtered_results) > 0:
            type_correct_count: int = 0
            for result in type_filtered_results:
                if result.get("is_correct", False) == True:
                    type_correct_count = type_correct_count + 1

            type_total: int = len(type_filtered_results)
            type_accuracy: float = type_correct_count / type_total

            type_metrics_dict[problem_type] = {
                "total": type_total,
                "correct": type_correct_count,
                "accuracy": type_accuracy
            }

    # Breakdown by complexity
    complexity_metrics_dict: Dict[str, Dict[str, Any]] = {}
    complexity_level_list: List[str] = ["binary", "ternary", "quaternary"]

    for complexity_level in complexity_level_list:
        complexity_filtered_results: List[Dict[str, Any]] = []
        for result in successful_results:
            annotations: Dict[str, Any] = result.get("annotations", {})
            if annotations.get("relational_complexity") == complexity_level:
                complexity_filtered_results.append(result)

        if len(complexity_filtered_results) > 0:
            complexity_correct_count: int = 0
            for result in complexity_filtered_results:
                if result.get("is_correct", False) == True:
                    complexity_correct_count = complexity_correct_count + 1

            complexity_total: int = len(complexity_filtered_results)
            complexity_accuracy: float = complexity_correct_count / complexity_total

            complexity_metrics_dict[complexity_level] = {
                "total": complexity_total,
                "correct": complexity_correct_count,
                "accuracy": complexity_accuracy
            }

    # Breakdown by surface-structure congruence
    congruence_metrics_dict: Dict[str, Dict[str, Any]] = {}

    congruent_results: List[Dict[str, Any]] = []
    conflict_results: List[Dict[str, Any]] = []

    for result in successful_results:
        annotations: Dict[str, Any] = result.get("annotations", {})
        surface_similarity_value: str = annotations.get("surface_similarity", "")

        if surface_similarity_value == "conflict":
            conflict_results.append(result)
        else:
            congruent_results.append(result)

    if len(congruent_results) > 0:
        congruent_correct_count: int = 0
        for result in congruent_results:
            if result.get("is_correct", False) == True:
                congruent_correct_count = congruent_correct_count + 1

        congruent_total: int = len(congruent_results)
        congruent_accuracy: float = congruent_correct_count / congruent_total

        congruence_metrics_dict["congruent"] = {
            "total": congruent_total,
            "correct": congruent_correct_count,
            "accuracy": congruent_accuracy
        }

    if len(conflict_results) > 0:
        conflict_correct_count: int = 0
        for result in conflict_results:
            if result.get("is_correct", False) == True:
                conflict_correct_count = conflict_correct_count + 1

        conflict_total: int = len(conflict_results)
        conflict_accuracy: float = conflict_correct_count / conflict_total

        congruence_metrics_dict["conflict"] = {
            "total": conflict_total,
            "correct": conflict_correct_count,
            "accuracy": conflict_accuracy
        }

    # Error type breakdown
    error_results: List[Dict[str, Any]] = []
    for result in successful_results:
        if result.get("is_correct", False) == False:
            error_results.append(result)

    error_category_counts: Dict[str, int] = {}
    for result in error_results:
        category: str = result.get("error_category", "unknown")
        if category in error_category_counts:
            error_category_counts[category] = error_category_counts[category] + 1
        else:
            error_category_counts[category] = 1

    overall_accuracy: float = correct_count / total_count

    metrics_result: Dict[str, Any] = {
        "overall": {
            "total": total_count,
            "correct": correct_count,
            "accuracy": overall_accuracy
        },
        "by_problem_type": type_metrics_dict,
        "by_complexity": complexity_metrics_dict,
        "by_congruence": congruence_metrics_dict,
        "error_breakdown": error_category_counts
    }

    return metrics_result
