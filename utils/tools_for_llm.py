import logging
import json

from utils import LSP_client
from utils import LSP_command



def extract_code_from_range(file_path: str, start_line: int, end_line: int, context_lines: int = 0):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        start_idx = max(0, start_line - context_lines)
        end_idx = min(len(lines), end_line + 1 + context_lines)

        snippet_lines = lines[start_idx:end_idx]
        snippet = "".join(snippet_lines)
        return snippet
    except Exception as e:
        logging.error(f"Failed to extract code snippet from {file_path}: {e}")
        return None


def look_up_symbol_definition(lsp_client, file_path: str, line: int, character: int):
    """
    通过 LSP definition + documentSymbol 定位 symbol 的定义并返回对应代码片段
    """
    # Step 1: 获取 definition 信息
    msg_id = 7001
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
        logging.error("No definition found.")
        return None

    definition = result[0]
    uri = definition["uri"]
    target_file = uri.replace("file://", "")
    target_start = definition["range"]["start"]["line"]
    target_end = definition["range"]["end"]["line"]

    logging.info(f"Definition found in {target_file} ({target_start}-{target_end})")

    # Step 2: 获取该文件的 document symbols
    msg_id = 7002
    lsp_client.send_message({
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "textDocument/documentSymbol",
        "params": {"textDocument": {"uri": uri}}
    })
    msg = lsp_client.wait_for_response(target_id=msg_id, log_all=False)
    symbols = msg.get("result", [])

    if not symbols:
        logging.error("No document symbols found in definition file.")
        return extract_code_from_range(target_file, target_start, target_end)

    # Step 3: 遍历 symbol 查找 range 起始行匹配的定义
    def match_symbol_from_start_line(symbols):
        for sym in symbols:
            sline = sym["selectionRange"]["start"]["line"]
            if sline == target_start:
                return sym
            if "children" in sym:
                found = match_symbol_from_start_line(sym["children"])
                if found:
                    return found
        return None

    matched_symbol = match_symbol_from_start_line(symbols)

    if matched_symbol:
        start_line = matched_symbol["range"]["start"]["line"]
        end_line = matched_symbol["range"]["end"]["line"]
        logging.info(f"Matched symbol: {matched_symbol['name']} ({start_line}-{end_line})")
    else:
        logging.warning("No exact symbol match found by start line, fallback to definition range.")
        start_line, end_line = target_start, target_end

    # Step 4: 提取代码
    code = extract_code_from_range(target_file, start_line, end_line)
    return code

