import os
from typing_extensions import TypedDict
from typing import Any
from dotenv import load_dotenv
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from chromadb import PersistentClient


load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",     # embedding model
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)

@dataclass
class ProjectInfo:
    # project path
    project_name: str
    project_root: str
    meta_data_path: str
    project_symbol_path: str

    # vector stores
    steps_vectorstore: Any
    glue_code_vectorstore: Any


# The current target step ground truth information
@dataclass
class BDDRuntimeContext:
    # ground truth info
    feature: str
    scenario: str   
    step: str

    symbol: str
    file_path: str
    start_line: int
    end_line: int
    code: str
    step_definition_id: int | None

    # project info
    project_info: ProjectInfo


def build_project_context(project_name: str, project_root: str, meta_data_path: str, embeddings) -> ProjectInfo:
    steps_vector_db_dir = meta_data_path + "/steps_vector_db"
    glue_code_vector_db_dir = meta_data_path + "/glue_code_vector_db"

    steps_vectorstore = Chroma(
        client=PersistentClient(path=steps_vector_db_dir),
        collection_name="gherkin_steps",
        embedding_function=embeddings,
    )

    glue_code_vectorstore = Chroma(
        client=PersistentClient(path=glue_code_vector_db_dir),
        collection_name="glue_codes",
        embedding_function=embeddings,
    )

    return ProjectInfo(
        project_name=project_name,
        project_root=project_root,
        meta_data_path=meta_data_path,
        project_symbol_path=os.path.join(meta_data_path, "project_symbols.csv"),
        steps_vectorstore=steps_vectorstore,
        glue_code_vectorstore=glue_code_vectorstore,
    )

