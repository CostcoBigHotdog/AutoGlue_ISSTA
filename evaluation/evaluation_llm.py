import os
import json
import logging
from collections import Counter

# ===============================
# Global Config
# ===============================
ROOT_DIR = "/home/xinyu/projects/third_paper/output/java"

METHOD_JSONS = {
    "AutoGlue": "multi_agent_judged.json",
    "AutoGlue2": "multi_agent_judged_tempdefault.json",
    "AutoGlue3": "multi_agent_judged_tempdefault_2.json",
    # "RAG": "rag_baseline_judged.json",
    # "Few-shot": "few_shot_baseline_judged.json",
    # "Plain Prompt": "prompt_baseline_judged.json",

    # Ablation studies
    # "wo_interpreter": "wo_interpreter_ablation_judged.json",
    # "wo_project": "wo_project_ablation_judged.json",
    # "wo_rag": "wo_rag_ablation_judged.json",

    "gemini": "multi_agent_judged_gemini.json",
    "codex": "multi_agent_judged_codex.json",
    "claude": "multi_agent_judged_claude.json",
    "temp0": "multi_agent_judged_temp0.json",
}

AUTOGLUE_JSON = METHOD_JSONS["AutoGlue"]

LOG_DIR = "logs"
LOG_PATH = os.path.join(LOG_DIR, "evaluation_llm.log")
os.makedirs(LOG_DIR, exist_ok=True)

# ===============================
# Logging setup
# ===============================
logging.basicConfig(
    filename=LOG_PATH,
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)
logger.info("=" * 80)
logger.info("LLM-as-Judge evaluation started (AutoGlue-aligned)")

# ===============================
# Score utils
# ===============================
def score_to_label(score: float) -> str:
    if 4.0 <= score <= 5.0:
        return "Exact Match"
    elif 2.0 <= score < 4.0:
        return "Partial Match"
    elif 1.0 <= score < 2.0:
        return "Mismatch"
    else:
        return "Invalid"

# ===============================
# Pre-scan: find projects aligned with AutoGlue
# ===============================
aligned_projects = []

for project in sorted(os.listdir(ROOT_DIR)):
    project_dir = os.path.join(ROOT_DIR, project)
    autoglue_path = os.path.join(project_dir, AUTOGLUE_JSON)

    if os.path.isdir(project_dir) and os.path.isfile(autoglue_path):
        aligned_projects.append(project)

logger.info(
    f"Total projects aligned with AutoGlue ({AUTOGLUE_JSON}): "
    f"{len(aligned_projects)}"
)

# ===============================
# Main evaluation
# ===============================
for method_name, json_name in METHOD_JSONS.items():
    logger.info("-" * 80)
    logger.info(f"Evaluating method: {method_name}")

    mode = "multi" if method_name == "AutoGlue" else "baseline"

    label_counter = Counter()
    total_steps = 0

    for project in aligned_projects:
        project_dir = os.path.join(ROOT_DIR, project)
        json_path = os.path.join(project_dir, json_name)

        # ⭐ 核心对齐逻辑：
        # AutoGlue 一定存在，其他方法如果缺失则跳过该 project
        if not os.path.isfile(json_path):
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        # step-level aggregation
        best_score_per_step = {}

        for item in records:
            sid = item.get("step_definition_id")
            score = item.get("llm_judge_score")

            if sid is None or score is None:
                continue

            try:
                score = float(score)
            except Exception:
                continue

            if sid not in best_score_per_step:
                best_score_per_step[sid] = score
            else:
                if mode == "multi":
                    best_score_per_step[sid] = max(best_score_per_step[sid], score)
                else:
                    best_score_per_step[sid] = min(best_score_per_step[sid], score)

        # convert to labels
        for score in best_score_per_step.values():
            label = score_to_label(score)
            label_counter[label] += 1
            total_steps += 1

    logger.info(
        f"Total evaluated steps (unique step_definition_id): {total_steps}"
    )

    for label in ["Exact Match", "Partial Match", "Mismatch"]:
        count = label_counter[label]
        ratio = (count / total_steps * 100) if total_steps > 0 else 0.0
        logger.info(f"{label}: {count} ({ratio:.1f}%)")

    if label_counter.get("Invalid", 0) > 0:
        logger.info(f"Invalid score entries: {label_counter['Invalid']}")

logger.info("=" * 80)
logger.info("LLM-as-Judge evaluation finished")
