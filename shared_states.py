import contextvars
from typing import TypedDict


# The current target project information 
class ProjectInfo:
    project_root = "/home/xinyu/projects/third_paper/tmp/metasfresh"
    project_workspace = "/home/xinyu/projects/third_paper/tmp/metasfresh/backend/de.metas.cucumber"
    meta_data_path = "/home/xinyu/projects/third_paper/dataset/Java/metasfresh metasfresh"
    file_symbol_path = "symbol_index.db"
    

# The current target step ground truth information
class GroundTruthType(TypedDict):
    feature: str
    scenario: str   
    step: str

    symbol: str
    file_path: str
    start_line: int
    end_line: int
    code: str
    step_definition_id: int | None

ground_truth: contextvars.ContextVar[GroundTruthType] = contextvars.ContextVar(
    "ground_truth",
    default={
        'feature': '',
        'scenario': '',
        'step': '',
        
        "symbol": '',
        "file_path": "",
        "start_line": 0,
        "end_line": 0,
        "code": "",
        "step_definition_id": None
    }
)

