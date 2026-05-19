# AutoGlue's Official Repository

Welcome to the official repository for **AutoGlue**, a framework for generating Behavior-Driven Development (BDD) glue code from Gherkin steps with LLM agents and retrieval over project context.

## Environment Setup

- Python: >= 3.10
- Java and Maven
- Defects4J-style Java project metadata in `dataset/Java`
- A Java language server. This repository expects JDT LS under `app/jdtls`.

Install the Python dependencies used by the agents, retrievers, and evaluation scripts in your own environment, including LangChain, LangGraph, ChromaDB, pandas, python-dotenv, and the metric packages required by the evaluation scripts.

## Running AutoGlue

1. Set environment variables:

```bash
export OPENROUTER_API_KEY=<your_api_key>
export MODEL_NAME=<provider/model>
```

2. Generate glue code for a project:

```bash
python run_agents.py \
  --project_name <project_name> \
  --project_root <path_to_target_project> \
  --meta_data_path <path_to_project_metadata>
```

Example:

```bash
python run_agents.py \
  --project_name metasfresh \
  --project_root tmp/metasfresh \
  --meta_data_path dataset/Java/metasfresh
```

## Results

Generated results are written to `output/java/<project_name>`. The outputs reported in the paper, including main results, baselines, ablations, and LLM-as-judge files, are available in the `output` folder.

## Repository Structure

- `multi_agents/`: AutoGlue multi-agent workflow and tool definitions.
- `baselines/`: Prompt-only, few-shot, RAG, and ablation baselines.
- `utils/`: LSP, symbol search, and Gherkin context utilities.
- `evaluation/`: Evaluation and LLM-as-judge scripts.
- `dataset/`: Processed metadata, vector stores, Gherkin scenarios, and step definitions.
- `output/`: Generated results and judged outputs.
