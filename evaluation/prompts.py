"""
Prompt templates for different problem types and prompting strategies.
"""

from typing import Dict, List, Any


def format_proportional_analogy_problem(problem_data: Dict[str, Any]) -> str:
    """Format a proportional analogy problem."""
    base_pair: Dict[str, str] = problem_data["base"]
    target_pair: Dict[str, str] = problem_data["target"]
    answer_options: List[str] = problem_data["options"]

    options_string: str = ", ".join(answer_options)

    first_term: str = base_pair['A']
    second_term: str = base_pair['B']
    third_term: str = target_pair['C']

    formatted_prompt: str = f"""Complete the analogy:

{first_term} is to {second_term} as {third_term} is to ?

Options: {options_string}

Provide your answer as a single word from the options above."""

    return formatted_prompt


def format_narrative_analogy_problem(problem_data: Dict[str, Any]) -> str:
    """Format a narrative analogy problem."""
    base_scenario: str = problem_data['base_story']
    target_scenario: str = problem_data['target_story']
    question_text: str = problem_data['question']
    answer_options: List[str] = problem_data['options']

    options_formatted: str = ""
    for option in answer_options:
        options_formatted = options_formatted + f"- {option}\n"

    formatted_prompt: str = f"""Consider the following analogy:

Base scenario:
{base_scenario}

Target scenario:
{target_scenario}

Question: {question_text}

Options:
{options_formatted}
Select the best answer from the options above. Provide only the text of your chosen option."""

    return formatted_prompt


def format_surface_conflict_analogy_problem(problem_data: Dict[str, Any]) -> str:
    """Format a surface-structure conflict problem."""
    base_pair: Dict[str, str] = problem_data["base"]
    target_pair: Dict[str, str] = problem_data["target"]
    answer_options: List[str] = problem_data["options"]

    options_string: str = ", ".join(answer_options)

    first_term: str = base_pair['A']
    second_term: str = base_pair['B']
    third_term: str = target_pair['C']

    formatted_prompt: str = f"""Complete the analogy by identifying the relationship:

{first_term} is to {second_term} as {third_term} is to ?

Options: {options_string}

Focus on the underlying relationship, not surface similarities.
Provide your answer as a single word from the options above."""

    return formatted_prompt


def append_chain_of_thought_instructions(base_prompt: str) -> str:
    """Add chain-of-thought instruction to prompt."""
    chain_of_thought_suffix: str = """

Before providing your final answer, please think through the problem step by step:
1. What is the relationship between the first pair?
2. How does this relationship apply to the second pair?
3. Which option best completes the analogy based on this relationship?

After your reasoning, state your final answer clearly."""

    enhanced_prompt: str = base_prompt + chain_of_thought_suffix
    return enhanced_prompt


def create_prompt_for_problem(problem_data: Dict[str, Any], prompting_strategy: str) -> str:
    """Generate appropriate prompt based on problem type and strategy."""

    problem_type_value: str = problem_data["type"]
    generated_prompt: str = ""

    # Format based on problem type
    if problem_type_value == "proportional":
        generated_prompt = format_proportional_analogy_problem(problem_data)
    elif problem_type_value == "narrative":
        generated_prompt = format_narrative_analogy_problem(problem_data)
    elif problem_type_value == "surface_conflict":
        generated_prompt = format_surface_conflict_analogy_problem(problem_data)
    else:
        error_message: str = f"Unknown problem type: {problem_type_value}"
        raise ValueError(error_message)

    # Apply prompting strategy modifications
    if prompting_strategy == "chain_of_thought":
        generated_prompt = append_chain_of_thought_instructions(generated_prompt)

    return generated_prompt
