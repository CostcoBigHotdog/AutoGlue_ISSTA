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
            text=False,
            bufsize=0
        )
        logging.info("JDTLS started...")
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
    # 统一的响应等待函数
    # =====================================
    def wait_for_response(self, target_id=None, target_method=None, log_all=False):
        """
        循环读取 LSP 消息直到匹配目标。
        - target_id: 期待匹配的 message id
        - target_method: 期待匹配的通知方法（如 "window/logMessage"）
        """
        while True:
            msg = self.read_message()
            if not msg:
                continue

            if log_all:
                logging.debug(json.dumps(msg, indent=2))

            # 匹配响应 ID
            if target_id is not None and msg.get("id") == target_id:
                return msg

            # 匹配指定方法（如 server 发的通知）
            if target_method is not None and msg.get("method") == target_method:
                return msg

            # 否则继续等待或记录日志
            if "method" in msg:
                logging.debug(f"[LOG] {msg['method']}")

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

        # 直接调用统一等待函数
        msg = self.wait_for_response(target_id=msg_id)
        logging.info("[RECV] initialize result")

        # initialized 通知
        self.send_message({"jsonrpc": "2.0", "method": "initialized", "params": {}})

    # =====================================
    # 关闭服务器
    # =====================================
    def shutdown(self):
        shutdown_id = 999
        self.send_message({
            "jsonrpc": "2.0",
            "id": shutdown_id,
            "method": "shutdown"
        })

        # 等待响应
        self.wait_for_response(target_id=shutdown_id)
        logging.info("[RECV] shutdown ack")

        self.send_message({"jsonrpc": "2.0", "method": "exit"})

        try:
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc.stderr.close()
        except Exception:
            pass

        self.proc.terminate()
        self.proc.wait(timeout=5)
        logging.info("🛑 JDTLS terminated.")
