import logging
from utils.LSP_client import LSPClient

class LSPManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._client = None
            cls._instance._workspace = None
        return cls._instance

    def set_workspace(self, workspace_path: str):
        if self._workspace != workspace_path:
            logging.info(f"Switching workspace: {self._workspace} → {workspace_path}")
            self._workspace = workspace_path
            if self._client:
                try:
                    self._client.shutdown()
                    logging.info("Old JDTLS client shut down.")
                except Exception as e:
                    logging.warning(f"Error shutting down old client: {e}")
                finally:
                    self._client = None

    def get_client(self) -> LSPClient:
        if self._workspace is None:
            raise ValueError("Workspace not set. Call set_workspace(path) first.")

        if self._client is None:
            logging.info(f"Starting JDTLS for {self._workspace}")
            self._client = LSPClient(
                jdtls_path="/home/xinyu/projects/third_paper/app/jdtls",
                config_path="/home/xinyu/projects/third_paper/app/jdtls/config_linux",
                data_path="/home/xinyu/projects/third_paper/.jdtls",
            )
            self._client.start_server()
            self._client.initialize(self._workspace, log_all=True)
        return self._client

    def restart(self):
        if self._client:
            try:
                self._client.shutdown()
            except Exception as e:
                logging.warning(f"Error during restart: {e}")
        self._client = None
        logging.info("JDTLS restarted.")
        return self.get_client()

    def shutdown(self):
        if self._client:
            try:
                self._client.shutdown()
                logging.info("JDTLS stopped.")
            except Exception as e:
                logging.warning(f"Error during shutdown: {e}")
            finally:
                self._client = None
