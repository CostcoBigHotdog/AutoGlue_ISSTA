import logging
from typing import List, Dict, Any

from utils import LSP_client
from utils import LSP_command
from utils.LSP_manager import LSPManager
from utils import gherkin_steps_searcher
from utils import project_symbol_searcher

from langchain_core.tools import tool



@tool
def get_similar_step(query: str):
    """Find similar Cucumber step in the workspace."""
    # results = ["And load C_AcctSchema:"]
    # return results
    return {
    "file_path": "/home/xinyu/projects/third_paper/tmp/metasfresh/backend/de.metas.cucumber/src/test/java/de/metas/cucumber/stepdefs/acctschema/C_AcctSchema_StepDef.java",
    "start_line": 55,
    "end_line": 61,
    "code": "@And(\"load C_AcctSchema:\")\n"
        "public void load_C_AcctSchemas(@NonNull final DataTable dataTable)\n"
        "{\n"
        "\tDataTableRows.of(dataTable)\n"
        "\t\t.setAdditionalRowIdentifierColumnName(I_C_AcctSchema.COLUMNNAME_C_AcctSchema_ID)\n"
        "\t\t.forEach(this::loadAcctSchema);\n"
        "}"
    }


@tool
def get_step_definition(step_text: str):
    """Get the step definition code for a given Cucumber step."""
    return {
    "file_path": "/home/xinyu/projects/third_paper/tmp/metasfresh/backend/de.metas.cucumber/src/test/java/de/metas/cucumber/stepdefs/acctschema/C_AcctSchema_StepDef.java",
    "start_line": 55,
    "end_line": 61,
    "code": "@And(\"load C_AcctSchema:\")\n"
        "public void load_C_AcctSchemas(@NonNull final DataTable dataTable)\n"
        "{\n"
        "\tDataTableRows.of(dataTable)\n"
        "\t\t.setAdditionalRowIdentifierColumnName(I_C_AcctSchema.COLUMNNAME_C_AcctSchema_ID)\n"
        "\t\t.forEach(this::loadAcctSchema);\n"
        "}"
}



@tool
def search_symbol_definition(keyword: str):
    """
    Search the project symbol database by name and return matching code snippets.

    Args:
        keyword: Symbol(class or method) name.

    Returns:
        A list of matching symbols. Each item includes:
        - name: symbol name
        - kind: symbol type (e.g., Class, Method)
        - container: parent scope or class name
        - file_path: absolute path of the source file
        - start_line, end_line: line range of the definition
        - code: extracted source code snippet
    """
    rows = project_symbol_searcher.search_symbol_sql(keyword)
    results = []
    for name, kind, container, file_path, start_line, end_line in rows:
        code = project_symbol_searcher.extract_code_from_range(file_path, start_line, end_line)
        results.append({
            "name": name,
            "kind": kind,
            "container": container,
            "file_path": file_path,
            # "start_line": start_line,
            # "end_line": end_line,
            "code": code
        })
    return results
