import logging
from utils.LSP_client import LSPClient


def get_document_symbol(lsp_client: LSPClient, file_path: str):
    msg_id = 2000
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": f"file://{file_path}"}},
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    return msg["result"]


def prepare_call_hierarchy(
    lsp_client: LSPClient, file_path: str, line: int, character: int
):
    msg_id = 3000
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/prepareCallHierarchy",
            "params": {
                "textDocument": {"uri": f"file://{file_path}"},
                "position": {"line": line, "character": character},
            },
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")
    if not result:
        logging.warning("No call hierarchy item found.")
        return None

    call_item = result[0]
    return call_item


def get_outgoing_calls(lsp_client, call_item):
    msg_id = 3001
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "callHierarchy/outgoingCalls",
            "params": {"item": call_item},
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result", [])
    return result


def get_incoming_calls(lsp_client, call_item):
    msg_id = 3002
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "callHierarchy/incomingCalls",
            "params": {"item": call_item},
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result", [])
    return result


def prepare_type_hierarchy(lsp_client, file_path: str, line: int, character: int):
    msg_id = 4000
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/prepareTypeHierarchy",
            "params": {
                "textDocument": {"uri": f"file://{file_path}"},
                "position": {"line": line, "character": character},
            },
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")
    if not result:
        logging.warning("No type hierarchy item found.")
        return None
    return result[0]


def extract_code_snippet_from_hierarchyitem(item, context_lines=0):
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
    msg_id = 5000
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "workspace/symbol",
            "params": {"query": query},
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)

    result = msg.get("result", [])
    if not result:
        logging.warning(f"No symbols found for query: '{query}'")
        return []

    return result


def get_definition(lsp_client: LSPClient, file_path: str, line: int, character: int):
    msg_id = 6001
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/definition",
            "params": {
                "textDocument": {"uri": f"file://{file_path}"},
                "position": {"line": line, "character": character},
            },
        }
    )
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")

    if not result:
        logging.warning("No definition found.")
        return None

    return result


def get_hover(lsp_client: LSPClient, file_path: str, line: int, character: int):
    msg_id = 6002
    lsp_client.send_message(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/hover",
            "params": {
                "textDocument": {"uri": f"file://{file_path}"},
                "position": {"line": line, "character": character},
            },
        }
    )

    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=True)
    result = msg.get("result")

    if not result:
        logging.warning("No hover info found.")
        return None

    return result
