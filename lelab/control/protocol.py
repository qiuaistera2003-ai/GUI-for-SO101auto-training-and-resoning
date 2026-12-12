"""服务器 ⇄ 控制进程通信：本地 TCP（127.0.0.1）上的 JSON 行。

为什么不用 multiprocessing.Pipe：控制进程要能单独被杀、单独崩溃，而且 Windows / macOS 都要能用；
一行一个 JSON 也方便抓包和以后换 msgpack。

消息（schema 版本见 PROTOCOL_VERSION）：
  服务器 → 控制进程
    {"type":"init","token":..., "profile":{...}}
    {"type":"heartbeat","operator_ok":bool,"t":float}
    {"type":"cmd","id":int,"cmd":str,"args":{...}}
  控制进程 → 服务器
    {"type":"hello","token":...,"pid":int,"v":int}
    {"type":"ready"} | {"type":"fatal","error":str}
    {"type":"ack","id":int,"ok":bool,"error":str|None,"result":...}
    {"type":"telemetry", ...}   见 process.py 的 _telemetry()
    {"type":"event","level":"info|warn|error","msg":str,"t":float}
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
from collections.abc import Iterator

PROTOCOL_VERSION = 1
MAX_LINE = 1 << 20


class Channel:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._wlock = threading.Lock()
        self._rfile = sock.makefile("rb")
        self.closed = False

    def send(self, obj: dict) -> bool:
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._wlock:
                self.sock.sendall(data)
            return True
        except OSError:
            self.closed = True
            return False

    def __iter__(self) -> Iterator[dict]:
        while True:
            try:
                line = self._rfile.readline(MAX_LINE)
            except OSError:
                break
            if not line:
                break
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
        self.closed = True

    def close(self) -> None:
        self.closed = True
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self.sock.close()
