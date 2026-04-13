# Cognitive Analogy Benchmark

Evaluation framework for testing analogical reasoning in LLMs using cognitive science principles (structure-mapping theory and relational complexity theory).

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

## Usage

```bash
# Run evaluation
python evaluation/evaluate.py --models gpt-4 --strategies zero_shot

# Analyze results
python analysis/analyze_results.py results/evaluation_YYYYMMDD_HHMMSS.json
```

## Author

Vinod Kisanagaram
Georgia Institute of Technology
CS 6795: Cognitive Science - Spring 2026
