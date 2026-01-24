import os
import json
import logging
from collections import Counter

# ===============================
# Global Config
# ===============================
ROOT_DIR = "/home/xinyu/projects/third_paper/output/java"

JUDGED_JSON = "multi_agent_judged.json"
PARTIAL_JSON = "multi_agent_partial_classified.json"

LOG_DIR = "logs"
LOG_PATH = os.path.join(LOG_DIR, "evaluation_partial_breakdown_aligned.log")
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
logger.info("Aligned Partial Match breakdown (UNDER vs OVER) started")

# ===============================
# Utils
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
# Pre-scan: projects with both files
# ===============================
aligned_projects = []

for project in sorted(os.listdir(ROOT_DIR)):
    project_dir = os.path.join(ROOT_DIR, project)
    judged_path = os.path.join(project_dir, JUDGED_JSON)
    partial_path = os.path.join(project_dir, PARTIAL_JSON)

    if (
        os.path.isdir(project_dir)
        and os.path.isfile(judged_path)
        and os.path.isfile(partial_path)
    ):
        aligned_projects.append(project)

logger.info(
    f"Total projects with both judged and partial files: "
    f"{len(aligned_projects)}"
)

# ===============================
# Main evaluation
# ===============================
category_counter = Counter()
total_partial_steps = 0

for project in aligned_projects:
    project_dir = os.path.join(ROOT_DIR, project)

    judged_path = os.path.join(project_dir, JUDGED_JSON)
    partial_path = os.path.join(project_dir, PARTIAL_JSON)

    # ---------- step-level final label from judged.json ----------
    with open(judged_path, "r", encoding="utf-8") as f:
        judged_records = json.load(f)

    best_score_per_step = {}

    for item in judged_records:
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
            best_score_per_step[sid] = max(best_score_per_step[sid], score)

    final_label_per_step = {
        sid: score_to_label(score)
        for sid, score in best_score_per_step.items()
    }

    # ---------- load partial classified items ----------
    with open(partial_path, "r", encoding="utf-8") as f:
        partial_records = json.load(f)

    # 只保留最终被判为 Partial 的 step
    partial_steps = {
        sid
        for sid, label in final_label_per_step.items()
        if label == "Partial Match"
    }

    # step-level aggregation for partial categories
    best_item_per_step = {}

    for item in partial_records:
        sid = item.get("step_definition_id")
        score = item.get("llm_judge_score")

        if sid not in partial_steps:
            continue

        try:
            score = float(score)
        except Exception:
            continue

        if sid not in best_item_per_step:
            best_item_per_step[sid] = item
        else:
            old_score = float(best_item_per_step[sid]["llm_judge_score"])
            if score > old_score:
                best_item_per_step[sid] = item

    # ---------- statistics ----------
    for item in best_item_per_step.values():
        category = item.get("partial_category", "Unknown")
        category_counter[category] += 1
        total_partial_steps += 1

# ===============================
# Logging results
# ===============================
logger.info(
    f"Total Partial Match steps (aligned with judge): "
    f"{total_partial_steps}"
)

# MISSING_ACTION, INVOCATION_ORDER_MISMATCH, PARAMETER_MISMATCH, CONDITION_MISMATCH, or OVER_IMPLEMENTATION
for category in [
    "MISSING_ACTION",
    "INVOCATION_ORDER_MISMATCH",
    "PARAMETER_MISMATCH",
    "CONDITION_MISMATCH",
    "OVER_IMPLEMENTATION",
    "Unknown",
]:
    count = category_counter.get(category, 0)
    ratio = (
        count / total_partial_steps * 100
        if total_partial_steps > 0
        else 0.0
    )
    logger.info(f"{category}: {count} ({ratio:.1f}%)")

logger.info("=" * 80)
logger.info("Aligned Partial Match breakdown finished")
