import contextvars
from typing import TypedDict


# The information of the current target project 
GHERKIN_STEPS_DB_PATH = "gherkin_steps.db"
project_root_path = "/home/xinyu/projects/third_paper/tmp/metasfresh"


# The ground truth information for the current target step
class GroundTruthType(TypedDict):
    file_path: str
    start_line: int
    end_line: int
    code: str

ground_truth: contextvars.ContextVar[GroundTruthType] = contextvars.ContextVar(
    "ground_truth",
    default={
        "symbol": '',
        "file_path": '',
        "start_line": 0,
        "end_line": 0,
        "code": '',
        "step_definition_id": None
    }
)

