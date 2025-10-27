import contextvars
from typing import TypedDict


# The current target project information 
class ProjectInfo:
    project_root = "/home/xinyu/projects/third_paper/tmp/metasfresh"
    meta_data_path = "/home/xinyu/projects/third_paper/dataset/Java/metasfresh metasfresh"
    gherkin_step_dataset_path = "gherkin_steps.db"
    project_symbol_database_path = "symbol_index.db"
    

# The current target step ground truth information
class GroundTruthType(TypedDict):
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
        'step': 'When set custom columns for S_ResourceType:\n| S_ResourceType_ID.Identifier | OPT.TimeSlotStart | OPT.TimeSlotEnd | OPT.ChargeableQty |\n| resourceType | 12:25 | 15:00 | 10 |',
        "symbol": 'setCustomColumn_S_ResourceType',
        "file_path": "backend/de.metas.cucumber/src/test/java/de/metas/cucumber/stepdefs/AD_Column_StepDef.java",
        "start_line": 131,
        "end_line": 138,
        "code": "\t@When(\"set custom columns for S_ResourceType:\")\n\tpublic void setCustomColumn_S_ResourceType(@NonNull final DataTable dataTable)\n\t{\n\t\tfor (final Map<String, String> row : dataTable.asMaps())\n\t\t{\n\t\t\tsetS_ResourceType_customColumnsValues(row);\n\t\t}\n\t}",
        "step_definition_id": 1218
    }
)

