import subprocess
import json
import time
import os
import logging

class LSPClient:
    def __init__(self, jdtls_path, config_path, workspace_path, java_file=None):
        self.jdtls_path = jdtls_path
        self.config_path = config_path
        self.workspace_path = workspace_path
        self.java_file = java_file
        self.proc = None

    # =====================================
    # 启动 JDTLS
    # =====================================
    def start_server(self):
        jdtls_cmd = [
            "java",
            "-Declipse.application=org.eclipse.jdt.ls.core.id1",
            "-Dosgi.bundles.defaultStartLevel=4",
            "-Declipse.product=org.eclipse.jdt.ls.core.product",
            "-Dlog.level=ALL",
            "-noverify",
            "-Xmx1G",
            "-jar", os.path.join(self.jdtls_path, "plugins/org.eclipse.equinox.launcher_1.7.0.v20250519-0528.jar"),
            "-configuration", self.config_path,
            "-data", self.workspace_path
        ]

        self.proc = subprocess.Popen(
            jdtls_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,  # 必须是二进制流
            bufsize=0
        )
        logging.info("✅ JDTLS started...")
        time.sleep(3)

    # =====================================
    # 读取 LSP 消息
    # =====================================
    def read_message(self):
        """严格按照 Content-Length 解析 LSP 消息"""
        header = b""
        while True:
            chunk = self.proc.stdout.read(1)
            if not chunk:
                continue
            header += chunk
            if header.endswith(b"\r\n\r\n"):
                break

        headers = header.decode("utf-8").split("\r\n")
        content_length = 0
        for h in headers:
            if h.lower().startswith("content-length:"):
                content_length = int(h.split(":")[1].strip())
                break

        body = self.proc.stdout.read(content_length)
        if not body:
            return None

        return json.loads(body.decode("utf-8"))

    # =====================================
    # 发送 LSP 消息
    # =====================================
    def send_message(self, msg):
        msg_bytes = json.dumps(msg).encode("utf-8")
        content = f"Content-Length: {len(msg_bytes)}\r\n\r\n".encode("utf-8") + msg_bytes
        self.proc.stdin.write(content)
        self.proc.stdin.flush()
        logging.info(f"[SEND] {msg.get('method', msg.get('id'))}")

    # =====================================
    # 初始化
    # =====================================
    def initialize(self, root_uri):
        msg_id = 1
        self.send_message({
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "initialize",
            "params": {
                "processId": None,
                "rootUri": root_uri,
                "capabilities": {}
            }
        })

        while True:
            msg = self.read_message()
            if not msg:
                continue
            if msg.get("id") == msg_id:
                logging.info("✅ [RECV] initialize result")
                break
            elif "method" in msg:
                logging.debug(f"[LOG] {msg['method']}")

        # initialized 通知
        self.send_message({"jsonrpc": "2.0", "method": "initialized", "params": {}})

    # =====================================
    # 关闭服务器
    # =====================================
    def shutdown(self):
        """规范关闭 JDTLS 服务器"""
        shutdown_id = 999
        self.send_message({
            "jsonrpc": "2.0",
            "id": shutdown_id,
            "method": "shutdown"
        })

        # 等待服务器回复 shutdown 确认
        while True:
            msg = self.read_message()
            if not msg:
                continue
            if msg.get("id") == shutdown_id:
                logging.info("✅ [RECV] shutdown ack")
                break

        # 发送 exit 通知
        self.send_message({
            "jsonrpc": "2.0",
            "method": "exit"
        })

        # 关闭子进程
        try:
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc.stderr.close()
        except Exception:
            pass

        self.proc.terminate()
        self.proc.wait(timeout=5)
        logging.info("🛑 JDTLS terminated.")


    # =====================================
    # 打开文件
    # =====================================
    def open_file(self, file_path):
        with open(file_path, "r") as f:
            code = f.read()

        self.send_message({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": f"file://{file_path}",
                    "languageId": "java",
                    "version": 1,
                    "text": code
                }
            }
        })

    # =====================================
    # 请求 documentSymbol
    # =====================================
    def document_symbol(self, file_path):
        msg_id = 2001
        self.send_message({
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": f"file://{file_path}"}}
        })

        while True:
            msg = self.read_message()
            if not msg:
                continue
            if "id" in msg and msg["id"] == msg_id:
                logging.info("\n=== SYMBOL RESULT ===")
                logging.info(json.dumps(msg["result"], indent=2))
                break
            elif "method" in msg:
                logging.debug(f"[LOG] {msg['method']}")
