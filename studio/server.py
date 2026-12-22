from __future__ import annotations
import json
import os
import socket
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import psycopg2

STUDIO = Path(__file__).resolve().parent
ENGINE = ""

def engine(*word: object) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(ENGINE)
        connection.sendall(b"\0".join(str(each).encode() for each in word))
        connection.shutdown(socket.SHUT_WR)
        received = bytearray()
        chunk = connection.recv(1 << 16)
        while chunk:
            received += chunk
            chunk = connection.recv(1 << 16)
        return bytes(received)
def watch_engine() -> None:
    sys.stdin.buffer.read()
    os._exit(0)
def setting(table: str) -> list[dict]:
    with psycopg2.connect(os.environ["DATABASE_URL"]) as connection, connection.cursor() as cursor:
        cursor.execute('SELECT "column", code, token FROM column_setting WHERE "table" = %s', (table,))
        rows = cursor.fetchall()
    found = []
    for column, code, token in rows: found.append({"column": column, "code": code, "token": token})
    return found

class Player:
    def __init__(self) -> None:
        self.master = 499
        self.channel: list[int] = []
        self.mono = False
    def play(self, *argument: object) -> None:
        engine(*argument)
        self.send_mixer()
    def send_mixer(self) -> None:
        engine("master", f"{self.master / 499.0:.6f}")
        for c, step in enumerate(self.channel): engine("volume", c, f"{step / 499.0:.6f}")
        engine("mono", int(self.mono))
    def mixer(self, master: int, channel: list[int], mono: bool) -> None:
        self.master = master
        self.channel = channel
        self.mono = mono
        self.send_mixer()
    def level(self) -> dict:
        word = engine("level").decode().split()
        if not word: return {}
        return {"x": float(word[1]), "level": [float(each) for each in word[2:]]}
    def pause(self) -> None:
        engine("pause")
    def stop(self) -> None:
        engine("stop")
PLAYER = Player()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(STUDIO), **kwargs)
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def send_bytes(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        route, _, verb = self.path.removeprefix("/").partition("/")
        if route == "cli": self.send_bytes(engine(verb, *body))
        if route == "setting": self.send_bytes(json.dumps(setting(body["table"])).encode())
        if route == "play":
            PLAYER.play(verb, *body)
            self.send_bytes(b"")
        if route == "mixer":
            PLAYER.mixer(body["master"], body["channel"], body["mono"])
            self.send_bytes(b"")
        if route == "level":
            self.send_bytes(json.dumps(PLAYER.level()).encode())
        if route == "pause":
            PLAYER.pause()
            self.send_bytes(b"")
        if route == "stop":
            PLAYER.stop()
            self.send_bytes(b"")
def run(name: str) -> None:
    global ENGINE
    ENGINE = "\0" + name
    threading.Thread(target=watch_engine, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(url, flush=True)
    webbrowser.open(url)
    server.serve_forever()
