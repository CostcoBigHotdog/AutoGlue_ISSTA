import subprocess
import json
import time
import os
import logging
from xmlrpc import client

from utils.LSPClient import LSPClient
from langchain_core.tools import tool


def get_document_symbol(lsp_client: LSPClient, file_path: str):
    """
    Get document symbol
    """
    msg_id = 2001
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/documentSymbol",
        "params": {"textDocument": {"uri": f"file://{file_path}"}}
    })

    msg = lsp_client.wait_for_response(target_id=msg_id)
    logging.info("\n=== SYMBOL RESULT ===\n" + json.dumps(msg["result"], indent=2))
    return msg["result"]


def prepare_call_hierarchy(lsp_client: LSPClient, file_path: str, line: int, character: int):
    """
    Prepare call hierarchy
    """
    msg_id = 2002
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/prepareCallHierarchy",
        "params": {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": line, "character": character}
        }
    })

    msg = lsp_client.wait_for_response(target_id=msg_id)
    logging.info("\n=== CALL HIERARCHY RESULT ===\n" + json.dumps(msg["result"], indent=2))
    return msg["result"]
