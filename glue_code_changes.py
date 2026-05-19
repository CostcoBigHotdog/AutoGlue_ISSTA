import json
import shutil
import subprocess
import logging
from pathlib import Path

import pandas as pd

# ===============================
# Global Config
# ===============================
DATASET_ROOT = Path("/home/xinyu/projects/third_paper/dataset/Java")
ANALYSIS_JSON = DATASET_ROOT / "analysis.json"
CLONE_ROOT = Path("./tmp_repos")
CLONE_ROOT.mkdir(exist_ok=True)

LOG_DIR = "logs"
LOG_PATH = Path(LOG_DIR) / "glue_code_changes.log"
Path(LOG_DIR).mkdir(exist_ok=True)

# ===============================
# Logging setup
# ===============================
logging.basicConfig(
    filename=LOG_PATH,
    filemode="w",
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)
logger.info("Glue code changes analysis started")

# ===============================
# Utils
# ===============================
def run_cmd(cmd, cwd=None):
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout


def count_glue_code_changes(repo_dir, file_path, start_line, end_line):
    output = run_cmd(
        [
            "git", "log",
            "--no-patch",
            "-L", f"{start_line},{end_line}:{file_path}",
            "--pretty=oneline"
        ],
        cwd=repo_dir
    )
    return len([l for l in output.splitlines() if l.strip()])


# ===============================
# Main workflow
# ===============================
with open(ANALYSIS_JSON, "r", encoding="utf-8") as f:
    analysis_data = json.load(f)

rows = []
all_change_counts = []

total_repos = len(analysis_data)

for repo_idx, item in enumerate(analysis_data, start=1):
    repo_name = item["repository_name"]
    project_name = item.get("project_name", repo_name.replace("/", " "))
    repo_url = item["repository_url"]
    commit_sha = item["lastest_commit_on_default_branch"]["sha"]

    logger.info(
        f"[{repo_idx}/{total_repos}] Processing repository {repo_name}"
    )

    # -------------------------------
    # clone & checkout
    # -------------------------------
    local_repo_dir = CLONE_ROOT / repo_name.replace("/", "_")

    if local_repo_dir.exists():
        shutil.rmtree(local_repo_dir)

    try:
        run_cmd(["git", "clone", repo_url, str(local_repo_dir)])
        run_cmd(["git", "checkout", commit_sha], cwd=local_repo_dir)
    except Exception as e:
        logger.error(
            f"Failed to clone/checkout {repo_name}: {e}"
        )
        continue

    # -------------------------------
    # load step_definitions.json
    # -------------------------------
    dataset_repo_dir = DATASET_ROOT / project_name
    step_def_path = dataset_repo_dir / "step_definitions.json"

    if not step_def_path.exists():
        logger.warning(
            f"{repo_name}: step_definitions.json not found, skipped"
        )
        shutil.rmtree(local_repo_dir)
        continue

    with open(step_def_path, "r", encoding="utf-8") as f:
        step_defs = json.load(f)

    total_steps = len(step_defs)
    change_counts = []

    # -------------------------------
    # step-level processing
    # -------------------------------
    for step_idx, sd in enumerate(step_defs, start=1):
        step_id = sd.get("step_definition_id", "<unknown>")

        try:
            file_path = sd["file_info"]["path"]
            start_line = sd["start_line"]
            end_line = sd["end_line"]

            count = count_glue_code_changes(
                local_repo_dir,
                file_path,
                start_line,
                end_line
            )

            change_counts.append(count)
            all_change_counts.append(count)

            logger.info(
                f"[{repo_name}] "
                f"[{step_idx}/{total_steps}] "
                f"step_definition_id={step_id}, "
                f"found {count} commits"
            )

        except KeyError as e:
            logger.warning(
                f"[{repo_name}] "
                f"[{step_idx}/{total_steps}] "
                f"step_definition_id={step_id} skipped "
                f"(missing field: {e})"
            )

        except Exception as e:
            logger.warning(
                f"[{repo_name}] "
                f"[{step_idx}/{total_steps}] "
                f"step_definition_id={step_id} failed: {e}"
            )

    # -------------------------------
    # per-project summary
    # -------------------------------
    avg_changes = (
        sum(change_counts) / len(change_counts)
        if change_counts else 0
    )

    rows.append({
        "repository": repo_name,
        "num_glue_codes": len(change_counts),
        "avg_glue_code_changes": round(avg_changes, 2)
    })

    shutil.rmtree(local_repo_dir)

# ===============================
# Final summary
# ===============================
df = pd.DataFrame(rows)

overall_avg = (
    sum(all_change_counts) / len(all_change_counts)
    if all_change_counts else 0
)

logger.info("=" * 80)
logger.info("Per-project results:")
logger.info(df.to_string(index=False))

logger.info(
    f"Overall average glue code changes: {overall_avg:.2f}"
)

logger.info("Glue code history analysis finished")
logger.info("=" * 80)

print("Analysis finished. Logs written to:", LOG_PATH)
