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
    msg_id = 2000
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/documentSymbol",
        "params": {"textDocument": {"uri": f"file://{file_path}"}}
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    return msg["result"]


def prepare_call_hierarchy(lsp_client: LSPClient, file_path: str, line: int, character: int):
    """
    Prepare call hierarchy
    """
    msg_id = 3000
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/prepareCallHierarchy",
        "params": {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": line, "character": character}
        }
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")
    if not result:
        logging.warning("⚠️ No call hierarchy item found.")
        return None

    call_item = result[0]
    return call_item


def get_outgoing_calls(lsp_client, call_item):
    msg_id = 3001
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "callHierarchy/outgoingCalls",
        "params": {"item": call_item}
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result", [])
    return result


def get_incoming_calls(lsp_client, call_item):
    msg_id = 3002
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "callHierarchy/incomingCalls",
        "params": {"item": call_item}
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result", [])
    return result