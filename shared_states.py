import contextvars
import os
from typing_extensions import TypedDict
from dotenv import load_dotenv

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



# The current target project information 
class ProjectInfo:
    project_root = "/home/xinyu/projects/third_paper/tmp/metasfresh"
    project_workspace = "/home/xinyu/projects/third_paper/tmp/metasfresh/backend/de.metas.cucumber"
    meta_data_path = "/home/xinyu/projects/third_paper/dataset/Java/metasfresh metasfresh"
    file_symbol_path = "symbol_index.db"
    project_symbol_path = os.path.join(meta_data_path, "project_symbols.csv")



# vector database setup
# step vector DB
steps_vector_db_dir = ProjectInfo.meta_data_path + "/steps_vector_db"
step_client = PersistentClient(path=steps_vector_db_dir)
steps_vectorstore = Chroma(
    client=step_client,                    
    collection_name="gherkin_steps", 
    embedding_function=embeddings,
)
# glue code vector DB
glue_code_vector_db_dir = ProjectInfo.meta_data_path + "/glue_code_vector_db"
glue_code_client = PersistentClient(path=glue_code_vector_db_dir)
glue_code_vectorstore = Chroma(
    client=glue_code_client,
    collection_name="glue_codes",
    embedding_function=embeddings,
)
    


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


