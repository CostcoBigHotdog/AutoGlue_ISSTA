import subprocess
import json
import time
import os
import logging
from xmlrpc import client

from utils.LSP_client import LSPClient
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
        logging.warning("No call hierarchy item found.")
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


def prepare_type_hierarchy(lsp_client, file_path: str, line: int, character: int):
    """
    Prepare type hierarchy for a class or interface.
    Equivalent to 'textDocument/prepareTypeHierarchy'.
    """
    msg_id = 4000
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/prepareTypeHierarchy",
        "params": {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": line, "character": character}
        }
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")
    if not result:
        logging.warning("No type hierarchy item found.")
        return None
    return result[0]


def extract_code_snippet_from_hierarchyitem(item, context_lines=0):
    """
    Extract the full lines of source code corresponding to a HierarchyItem
    (CallHierarchyItem or TypeHierarchyItem), ignoring column offsets.

    Args:
        item: dict. The HierarchyItem containing 'uri' and 'range'.
        context_lines: Number of extra context lines to include (default 0).

    Returns:
        str: The extracted code snippet (full lines).
    """
    try:
        uri = item["uri"]
        file_path = uri.replace("file://", "")

        start_line = item["range"]["start"]["line"]
        end_line = item["range"]["end"]["line"]

        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + 1 + context_lines)

        snippet_lines = lines[start_idx:end_idx]

        snippet = "".join(snippet_lines).strip("\n")
        return snippet

    except Exception as e:
        logging.error(f"Failed to extract snippet: {e}")
        return None


def search_workspace_symbol(lsp_client: LSPClient, query: str):
    """
    Search symbols in the entire workspace.
    Equivalent to 'workspace/symbol'.

    Args:
        lsp_client (LSPClient): The active LSP client instance.
        query (str): The symbol name or keyword to search for.

    Returns:
        list[dict]: List of matched symbols with details such as name, kind, location, etc.
    """
    msg_id = 5000
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "workspace/symbol",
        "params": {"query": query}
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)

    result = msg.get("result", [])
    if not result:
        logging.warning(f"No symbols found for query: '{query}'")
        return []
    
    # logging.info(f"✅ Found {len(result)} symbols for query: '{query}'")
    return result


def get_definition(lsp_client: LSPClient, file_path: str, line: int, character: int):
    """
    Go to definition for a symbol at the given position.
    Equivalent to 'textDocument/definition'.
    """
    msg_id = 6001
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/definition",
        "params": {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": line, "character": character}
        }
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")

    if not result:
        logging.warning("No definition found.")
        return None

    # 保持原始返回结构，不做任何包装
    return result


def get_hover(lsp_client: LSPClient, file_path: str, line: int, character: int):
    """
    Get hover information (type, documentation, etc.) for a symbol at the given position.
    Equivalent to 'textDocument/hover'.

    Args:
        lsp_client (LSPClient): The active LSP client instance.
        file_path (str): Path to the Java source file.
        line (int): Zero-based line number.
        character (int): Zero-based character offset in the line.

    Returns:
        dict or None: The hover result, which may contain 'contents' and 'range'.
    """
    msg_id = 6002
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/hover",
        "params": {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": line, "character": character}
        }
    })

    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")

    if not result:
        logging.warning("No hover info found.")
        return None

    # 保留原始返回结构
    return result
