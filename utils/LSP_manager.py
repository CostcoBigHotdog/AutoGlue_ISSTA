import logging
from utils.LSP_client import LSPClient  # 你自己的实现

class LSPManager:
    """
    Manage the lifecycle of the JDTLS client:
    - Singleton: only one Manager instance globally
    - Factory: create or reuse LSPClient per workspace
    - Auto switch: automatically shutdown and restart when the workspace changes
    - Controlled restart: supports force_restart
    """
    _instance = None
    _active_client = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_client(
        self,
        jdtls_path: str,
        config_path: str,
        workspace_path: str,
        force_restart: bool = False,
        log_all: bool = False,
    ) -> LSPClient:
        if (
            force_restart
            or self._active_client is None
            or self._active_client.workspace_path != workspace_path
        ):
            if self._active_client is not None:
                logging.info(f"Switching LSP workspace to: {workspace_path}")
                try:
                    self._active_client.shutdown()
                except Exception as e:
                    logging.warning(f"Error shutting down old LSP: {e}")

            logging.info(f"Starting new JDTLS for workspace: {workspace_path}")

            client = LSPClient(
                jdtls_path=jdtls_path,
                config_path=config_path,
                workspace_path=workspace_path,
            )
            client.start_server()
            client.initialize(workspace_path, log_all=log_all)
            self._active_client = client

        return self._active_client

    def shutdown(self):
        if self._active_client:
            try:
                self._active_client.shutdown()
            except Exception as e:
                logging.warning(f"Error during shutdown: {e}")
            finally:
                self._active_client = None
                logging.info("🛑 LSP client shutdown complete.")

    def is_active(self) -> bool:
        return self._active_client is not None

    def current_workspace(self) -> str:
        return (
            self._active_client.workspace_path
            if self._active_client is not None
            else None
        )
