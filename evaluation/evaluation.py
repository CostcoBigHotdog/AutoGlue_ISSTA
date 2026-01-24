import os
import json
import re
import pandas as pd
import logging

# ===============================
# Global Config
# ===============================
ROOT_DIR = "/home/xinyu/projects/third_paper/output/java"

METHOD_JSONS = {
    "AutoGlue": "multi_agent.json",
    "Few-shot": "few_shot_baseline.json",
    "Plain Prompt": "prompt_baseline.json",
}

CODEBLEU_WEIGHTS = (0.1, 0.1, 0.4, 0.4)

LOG_DIR = "logs"
LOG_PATH = os.path.join(LOG_DIR, "evaluation.log")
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
logger.info("Evaluation started")

# ===============================
# Common utils
# ===============================
def remove_java_method_annotations(code: str) -> str:
    pattern = r"(?m)^\s*@.*(?:\n|$)"
    return re.sub(pattern, "", code)

def iter_projects_with_methods():
    for project in sorted(os.listdir(ROOT_DIR)):
        pdir = os.path.join(ROOT_DIR, project)
        if not os.path.isdir(pdir):
            continue

        paths = {}
        for method, fname in METHOD_JSONS.items():
            fpath = os.path.join(pdir, fname)
            if os.path.exists(fpath):
                paths[method] = fpath

        if len(paths) == len(METHOD_JSONS):
            yield project, paths

# ===============================
# CodeBLEU
# ===============================
from codebleu import calc_codebleu

def eval_codebleu(json_path: str, mode: str):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    best = {}

    for item in data:
        pred = item.get("generated_code")
        ref = item.get("ground_truth_code")
        sid = item.get("step_definition_id")

        if not pred or not ref or sid is None:
            continue

        try:
            score = calc_codebleu(
                references=[remove_java_method_annotations(ref)],
                predictions=[remove_java_method_annotations(pred)],
                lang="java",
                weights=CODEBLEU_WEIGHTS,
            )["codebleu"]
        except Exception:
            continue

        if sid not in best:
            best[sid] = score
        else:
            best[sid] = max(best[sid], score) if mode == "multi" else min(best[sid], score)

    return sum(best.values()), len(best)

# ===============================
# METEOR
# ===============================
from nltk.translate import meteor
from nltk.tokenize import word_tokenize

def eval_meteor(json_path: str, mode: str):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    best = {}

    for item in data:
        pred = item.get("generated_code")
        ref = item.get("ground_truth_code")
        sid = item.get("step_definition_id")

        if not pred or not ref or sid is None:
            continue

        try:
            score = meteor(
                [word_tokenize(remove_java_method_annotations(ref))],
                word_tokenize(remove_java_method_annotations(pred)),
            )
        except Exception:
            continue

        if sid not in best:
            best[sid] = score
        else:
            best[sid] = max(best[sid], score) if mode == "multi" else min(best[sid], score)

    return sum(best.values()), len(best)

# ===============================
# ROUGE-L
# ===============================
from rouge import Rouge
rouge = Rouge()

def eval_rouge_l(json_path: str, mode: str):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    best = {}

    for item in data:
        pred = item.get("generated_code")
        ref = item.get("ground_truth_code")
        sid = item.get("step_definition_id")

        if not pred or not ref or sid is None:
            continue

        try:
            score = rouge.get_scores(
                remove_java_method_annotations(pred),
                remove_java_method_annotations(ref),
            )[0]["rouge-l"]["f"]
        except Exception:
            continue

        if sid not in best:
            best[sid] = score
        else:
            best[sid] = max(best[sid], score) if mode == "multi" else min(best[sid], score)

    return sum(best.values()), len(best)

# ===============================
# API overlap
# ===============================
from tree_sitter import Language, Parser
import tree_sitter_java as tsjava

JAVA_LANGUAGE = Language(tsjava.language())
parser = Parser()
parser.language = JAVA_LANGUAGE

def extract_entities(code: str):
    tree = parser.parse(bytes(code, "utf8"))
    root = tree.root_node
    code_bytes = bytes(code, "utf8")
    entities = set()

    def walk(node):
        if node.child_count == 0:
            tok = code_bytes[node.start_byte:node.end_byte].decode("utf8")
            if tok.isidentifier():
                entities.add(tok)
        else:
            for ch in node.children:
                walk(ch)

    walk(root)
    return entities

def api_metrics_one_pair(ref_code: str, pred_code: str):
    gt = extract_entities(ref_code)
    gen = extract_entities(pred_code)

    inter = gt & gen
    p = len(inter) / len(gen) if gen else 0.0
    r = len(inter) / len(gt) if gt else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1

def eval_api(json_path: str, mode: str):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    best = {}

    for item in data:
        pred = item.get("generated_code")
        ref = item.get("ground_truth_code")
        sid = item.get("step_definition_id")

        if not pred or not ref or sid is None:
            continue

        try:
            p, r, f1 = api_metrics_one_pair(
                remove_java_method_annotations(ref),
                remove_java_method_annotations(pred),
            )
        except Exception:
            continue

        if sid not in best:
            best[sid] = (p, r, f1)
        else:
            bp, br, bf = best[sid]
            best[sid] = (
                max(bp, p), max(br, r), max(bf, f1)
            ) if mode == "multi" else (
                min(bp, p), min(br, r), min(bf, f1)
            )

    p_sum = sum(v[0] for v in best.values())
    r_sum = sum(v[1] for v in best.values())
    f1_sum = sum(v[2] for v in best.values())
    return p_sum, r_sum, f1_sum, len(best)

# ===============================
# Global aggregation
# ===============================
def aggregate_metric(eval_fn, method_name):
    total_sum = total_steps = 0
    mode = "multi" if "Multi" in method_name else "baseline"

    for _, paths in iter_projects_with_methods():
        s, c = eval_fn(paths[method_name], mode)
        total_sum += s
        total_steps += c

    return total_sum / total_steps if total_steps > 0 else 0.0

def aggregate_api(idx, method_name):
    total = steps = 0
    mode = "multi" if "Multi" in method_name else "baseline"

    for _, paths in iter_projects_with_methods():
        p_sum, r_sum, f1_sum, c = eval_api(paths[method_name], mode)
        total += [p_sum, r_sum, f1_sum][idx]
        steps += c

    return total / steps if steps > 0 else 0.0

# ===============================
# Final table
# ===============================
rows = {
    "CodeBLEU": [],
    "METEOR": [],
    "ROUGE-L": [],
    "API Precision": [],
    "API Recall": [],
    "API F1": [],
}

for method in METHOD_JSONS:
    rows["CodeBLEU"].append(aggregate_metric(eval_codebleu, method))
    rows["METEOR"].append(aggregate_metric(eval_meteor, method))
    rows["ROUGE-L"].append(aggregate_metric(eval_rouge_l, method))
    rows["API Precision"].append(aggregate_api(0, method))
    rows["API Recall"].append(aggregate_api(1, method))
    rows["API F1"].append(aggregate_api(2, method))

table = pd.DataFrame(rows, index=METHOD_JSONS.keys()).T
pd.set_option("display.precision", 4)

logger.info("Final aggregated results\n%s", table.to_string())
logger.info("Evaluation finished")
logger.info("=" * 80)

print(table)
