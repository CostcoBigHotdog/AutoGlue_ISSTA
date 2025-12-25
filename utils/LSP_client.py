import subprocess
import json
import time
import os
import logging


class LSPClient:
    def __init__(self, jdtls_path, config_path, data_path, java_file=None):
        self.jdtls_path = jdtls_path
        self.config_path = config_path
        self.data_path = data_path
        self.java_file = java_file
        self.proc = None


    def start_server(self):
        jdtls_cmd = [
            "java",
            "-Declipse.application=org.eclipse.jdt.ls.core.id1",
            "-Dosgi.bundles.defaultStartLevel=4",
            "-Declipse.product=org.eclipse.jdt.ls.core.product",
            "-Dlog.level=ALL",
            "-Dsyntaxserver=true",
            "-noverify",
            "-Xmx1G",
            "-jar", os.path.join(self.jdtls_path, "plugins/org.eclipse.equinox.launcher_1.7.0.v20250519-0528.jar"),
            "-configuration", self.config_path,
            "-data", self.data_path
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

    def read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                continue
            buf += chunk
        return buf


    def read_message(self):
        header = b""
        while True:
            chunk = self.proc.stdout.read(1)
            if not chunk:
                continue
            header += chunk
            if header.endswith(b"\r\n\r\n"):
                break

        headers = header.decode("utf-8", errors="replace").split("\r\n")
        content_length = None
        for h in headers:
            if h.lower().startswith("content-length:"):
                content_length = int(h.split(":")[1].strip())
                break

        if content_length is None:
            return None

        body = self.read_exact(content_length)

        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as e:
            logging.error("JSON decode failed")
            logging.error(body[:500])
            logging.error("... truncated ...")
            raise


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
                logging.debug(msg)

            # 匹配响应 ID
            if target_id is not None and msg.get("id") == target_id:
                logging.info(f"[RECV] {msg}")
                return msg

            # 匹配指定方法（如 server 发的通知）
            if target_method is not None and msg.get("method") == target_method:
                logging.info(f"[RECV] {msg}")
                return msg


    def send_message(self, msg):
        msg_bytes = json.dumps(msg).encode("utf-8")
        content = f"Content-Length: {len(msg_bytes)}\r\n\r\n".encode("utf-8") + msg_bytes
        self.proc.stdin.write(content)
        self.proc.stdin.flush()
        logging.info(f"[SEND] {msg}")


    def initialize(self, root_path, log_all=False):
        root_uri = f"file://{root_path}"
        msg_id = 1

        self.send_message({
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "initialize",
            "params": {
                "processId": None,
                "rootUri": root_uri,
                "capabilities": {
                    "textDocument": {
                        "documentSymbol": {
                            "hierarchicalDocumentSymbolSupport": True
                        }
                    }
                }
            }
        })

        self.wait_for_response(target_id=msg_id)
        logging.info("[RECV] initialize result")

        self.send_message({"jsonrpc": "2.0", "method": "initialized", "params": {}})

        logging.info("Waiting for ServiceReady...")

        while True:
            msg = self.read_message()
            if not msg:
                continue

            if log_all:
                logging.debug(msg)

            if msg.get("method") == "language/status":
                p = msg.get("params", {})
                if p.get("type") == "ServiceReady" or p.get('message') == "LightWeightServiceReady":
                    logging.info("ServiceReady received.")
                    break
            # elif msg.get("method") == "window/logMessage":
            #     text = msg.get("params", {}).get("message", "")
            #     if "Workspace initialized" in text or "initialization job finished" in text:
            #         logging.info("Workspace initialized.")
            #         break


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
