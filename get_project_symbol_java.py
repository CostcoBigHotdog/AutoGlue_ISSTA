# ============================================================
# Batch project symbol collection with workspace filtering
# ============================================================

import os
import json
import logging
import subprocess
from pathlib import Path

import pandas as pd

from utils.LSP_manager import LSPManager
from utils.LSP_command import get_document_symbol
from utils.project_symbol_searcher import extract_code_from_range
from shared_states import ProjectInfo


# ============================================================
# Configuration
# ============================================================

ANALYSIS_JSON = Path(
    "/home/xinyu/projects/third_paper/dataset/Java/analysis.json"
)

DATASET_ROOT = Path(
    "/home/xinyu/projects/third_paper/dataset/Java"
)

TMP_ROOT = Path(
    "/home/xinyu/projects/third_paper/tmp"
)

LOG_DIR = Path(
    "/home/xinyu/projects/third_paper/logs"
)

LOG_FILE = LOG_DIR / "project_symbol_collection.log"

CSV_NAME = "project_symbols.csv"

TARGET_REPOS = {
    "DataDog/dd-trace-java"
}

SKIP_REPOS = {
    "metasfresh/metasfresh",
}

VALID_KINDS = {5, 6, 9, 10, 11, 12}

CSV_HEADER = [
    "name",
    "kind",
    "container",
    "file_path",
    "start_line",
    "end_line",
    "code",
]


# ============================================================
# Git helpers
# ============================================================

def run_git(cmd, cwd: Path):
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def ensure_repo_at_commit(repo_url: str, repo_name: str, sha: str) -> Path:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = TMP_ROOT / repo_name

    if not workdir.exists():
        logging.info(f"Cloning {repo_url} into {workdir}")
        subprocess.run(
            ["git", "clone", repo_url, str(workdir)],
            check=True,
        )

    r = run_git(["git", "checkout", sha], workdir)
    if r.returncode != 0:
        run_git(["git", "fetch", "--all", "--tags"], workdir)
        r = run_git(["git", "checkout", sha], workdir)

    if r.returncode != 0:
        raise RuntimeError(
            f"Cannot checkout {sha} in {workdir}:\n{r.stderr}"
        )

    return workdir


# ============================================================
# Symbol flattening
# ============================================================

def flatten_symbols(symbols, abs_file_path: str, rel_file_path: str, container=None):
    flat = []

    for sym in symbols or []:
        kind = sym.get("kind")
        if kind not in VALID_KINDS:
            continue

        r = sym.get("range", {})
        start = r.get("start", {}).get("line", -1)
        end = r.get("end", {}).get("line", -1)

        flat.append(
            (
                sym.get("name"),
                kind,
                container,
                rel_file_path,
                start,
                end,
                extract_code_from_range(abs_file_path, start, end),
            )
        )

        if "children" in sym:
            flat.extend(
                flatten_symbols(
                    sym["children"],
                    abs_file_path,
                    rel_file_path,
                    container=sym.get("name"),
                )
            )

    return flat


# ============================================================
# Symbol collection
# ============================================================

def collect_project_symbols_to_csv(workspace_root, csv_path, allowed_workspaces):
    manager = LSPManager()
    manager.set_workspace(str(workspace_root))
    lsp_client = manager.get_client()

    workspace_root = Path(workspace_root).resolve()
    allowed_roots = [
        (workspace_root / w).resolve()
        for w in allowed_workspaces
    ]

    if csv_path.exists():
        csv_path.unlink()

    pd.DataFrame([], columns=CSV_HEADER).to_csv(csv_path, index=False)

    for root, _, files in os.walk(workspace_root):
        root_path = Path(root).resolve()

        if not any(
            root_path == ar or root_path.is_relative_to(ar)
            for ar in allowed_roots
        ):
            continue

        for f in files:
            if not f.endswith(".java"):
                continue

            abs_file = root_path / f
            rel_file = abs_file.relative_to(workspace_root)

            try:
                result = get_document_symbol(lsp_client, str(abs_file))
            except Exception as e:
                logging.error(
                    f"LSP document symbol failed: {abs_file}: {e}"
                )
                continue
            flat = flatten_symbols(
                result,
                str(abs_file),
                str(rel_file),
            )

            if flat:
                pd.DataFrame(flat, columns=CSV_HEADER).to_csv(
                    csv_path,
                    mode="a",
                    header=False,
                    index=False,
                )



# ============================================================
# Batch driver
# ============================================================

def process_all_projects():
    with open(ANALYSIS_JSON, "r", encoding="utf-8") as f:
        projects = json.load(f)

    for proj in projects:
        repo_name = proj["repository_name"]
        project_name = proj.get("project_name", repo_name.replace("/", " "))

        if TARGET_REPOS and repo_name not in TARGET_REPOS:
            continue

        if repo_name in SKIP_REPOS:
            logging.info(f"Skipping {repo_name}")
            continue

        repo_url = proj["repository_url"]
        sha = proj["lastest_commit_on_default_branch"]["sha"]
        allowed_workspaces = proj.get("workspace", [])

        if not allowed_workspaces:
            logging.warning(
                f"No workspace defined for {repo_name}, skipping"
            )
            continue

        result_dir = DATASET_ROOT / project_name
        result_dir.mkdir(parents=True, exist_ok=True)
        csv_path = result_dir / CSV_NAME

        logging.info("=" * 80)
        logging.info(f"Processing {repo_name}")
        logging.info(f"Workspaces: {allowed_workspaces}")

        repo_short_name = repo_name.split("/")[-1]

        try:
            workdir = ensure_repo_at_commit(
                repo_url=repo_url,
                repo_name=repo_short_name,
                sha=sha,
            )
        except Exception as e:
            logging.warning(
                f"Git setup failed for {repo_name}: {e}"
            )
            continue

        ProjectInfo.project_root = str(workdir)

        collect_project_symbols_to_csv(
            workspace_root=workdir,
            csv_path=csv_path,
            allowed_workspaces=allowed_workspaces,
        )

        logging.info(f"Finished {repo_name}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        filename=str(LOG_FILE),
        filemode="w",
    )

    process_all_projects()
