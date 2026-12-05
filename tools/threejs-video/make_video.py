#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""three.js 粒子动画渲染器 —— 无头 Chrome/Edge + CDP + ffmpeg，只依赖 Python 标准库。

它把求解器写出的 result*.sphbin 逐帧交给本地 three.js 查看器渲染，用无头浏览器
截图，最后交给 ffmpeg 编码成 mp4。不需要先转 .dat，不需要 Node，也不需要把
上百万个帧文件硬链接成批次目录（HTTP 服务按批次虚拟映射）。

典型用法
--------
    python make_video.py doctor                     # 先自检：浏览器 / GPU / ffmpeg
    python make_video.py run --src D:\\run --out D:\\shots --video out.mp4

只出帧、不编码：

    python make_video.py render --src D:\\run --out D:\\shots --from 0 --to 599

已有帧，只重新编码：

    python make_video.py encode --frames D:\\shots --video out.mp4 --fps 60

完整参数见 README.md，或 `python make_video.py render -h`。
"""

from __future__ import print_function

import argparse
import atexit
import base64
import json
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlsplit

VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent
VIEWER_DIR = HERE / "viewer"
IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0

PRINT_LOCK = threading.Lock()
LIVE_PROCS = []
LIVE_PROCS_LOCK = threading.Lock()

SPHBIN_HDR = struct.Struct("<8sIIIIIIII dd 6d 24x")
SOFTWARE_RE = re.compile(
    r"swiftshader|software|basic render|llvmpipe|softpipe|mesa offscreen|"
    r"generic renderer|microsoft basic",
    re.I,
)


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------

def say(msg=""):
    with PRINT_LOCK:
        print(msg, flush=True)


def die(msg, code=2):
    with PRINT_LOCK:
        print("错误: " + str(msg), file=sys.stderr, flush=True)
    raise SystemExit(code)


def human_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return ("%d %s" % (n, unit)) if unit in ("B", "KB") else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%.1f TB" % n


def fmt_num(v):
    """给 URL 用的数字：整数不带 .0，其余保留足够精度。"""
    if v is None:
        return ""
    v = float(v)
    if v == int(v):
        return str(int(v))
    return ("%.6g" % v)


def ensure_utf8_stdio():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# --------------------------------------------------------------------------
# 子进程：一律重定向到文件，避免管道在某些受限环境里不可用
# --------------------------------------------------------------------------

def _popen_kwargs():
    kw = dict(stdin=subprocess.DEVNULL)
    if IS_WIN:
        kw["creationflags"] = CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    return kw


def run_to_file(cmd, log_path, timeout=None, env=None, cwd=None, header=True):
    """运行命令，stdout/stderr 写入 log_path，返回退出码。"""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as f:
        if header:
            f.write(("$ " + " ".join(str(c) for c in cmd) + "\n").encode("utf-8", "replace"))
            f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                env=env, cwd=str(cwd) if cwd else None, **_popen_kwargs())
        with LIVE_PROCS_LOCK:
            LIVE_PROCS.append(proc)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            return -9
        finally:
            with LIVE_PROCS_LOCK:
                if proc in LIVE_PROCS:
                    LIVE_PROCS.remove(proc)


def cmd_text(cmd, timeout=30):
    """跑 --version 之类，返回 (rc, 文本)。"""
    fd, path = tempfile.mkstemp(prefix="tjv-cmd-", suffix=".log")
    os.close(fd)
    try:
        rc = run_to_file(cmd, path, timeout=timeout, header=False)
        try:
            return rc, Path(path).read_text("utf-8", "replace").strip()
        except OSError:
            return rc, ""
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def kill_tree(proc):
    if proc is None:
        return
    try:
        if IS_WIN:
            if proc.poll() is None:
                subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=CREATE_NO_WINDOW)
        else:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except OSError:
                    proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def rmtree_retry(path, attempts=12, delay=0.25):
    """Windows 上 Chrome 退出后句柄还会占一小会儿，删 profile 要重试。"""
    path = str(path)
    for _ in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(delay)
    return False


@atexit.register
def _kill_all():
    with LIVE_PROCS_LOCK:
        procs = list(LIVE_PROCS)
    for p in procs:
        kill_tree(p)


# --------------------------------------------------------------------------
# 浏览器探测 / 启动
# --------------------------------------------------------------------------

BROWSER_VER_CACHE = {}


def browser_candidates(explicit):
    if explicit:
        yield explicit
        env = os.environ.get("THREEJS_VIDEO_BROWSER") or os.environ.get("CHROME_PATH")
        if env:
            yield env
    if IS_WIN:
        roots = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                 os.environ.get("LOCALAPPDATA")]
        rels = [
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"Chromium\Application\chrome.exe",
        ]
        for root in roots:
            if not root:
                continue
            for rel in rels:
                yield os.path.join(root, rel)
    elif IS_MAC:
        yield "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        yield "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
        yield "/Applications/Chromium.app/Contents/MacOS/Chromium"
    else:
        for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser",
                     "microsoft-edge-stable", "microsoft-edge", "chrome"):
            p = shutil.which(name)
            if p:
                yield p
        for p in ("/opt/google/chrome/chrome", "/snap/bin/chromium", "/usr/lib/chromium/chromium"):
            yield p


def find_browser(explicit=""):
    seen = set()
    for cand in browser_candidates(explicit):
        if not cand:
            continue
        p = Path(cand)
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return str(p)
    return ""


def browser_version(exe):
    if exe in BROWSER_VER_CACHE:
        return BROWSER_VER_CACHE[exe]
    rc, text = cmd_text([exe, "--version"], timeout=20)
    ver = text.strip().splitlines()[0].strip() if text.strip() else ""
    BROWSER_VER_CACHE[exe] = ver
    return ver


def _major_version(ver_text):
    m = re.search(r"(\d+)\.\d+\.\d+", ver_text or "")
    return int(m.group(1)) if m else 0


GPU_PRESETS = {
    "vulkan": ["--use-angle=vulkan", "--enable-features=Vulkan"],
    "d3d11": ["--use-angle=d3d11"],
    "gl": ["--use-angle=gl"],
    "default": [],
    "software": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
}
GPU_ORDER_WIN = ["vulkan", "d3d11", "default", "software"]
GPU_ORDER_LINUX = ["vulkan", "gl", "default", "software"]
GPU_ORDER_MAC = ["default", "software"]


def gpu_attempts(requested):
    if requested != "auto":
        if requested not in GPU_PRESETS:
            die("未知的 --gpu 值: %s" % requested)
        return [requested]
    if IS_WIN:
        return list(GPU_ORDER_WIN)
    if IS_MAC:
        return list(GPU_ORDER_MAC)
    return list(GPU_ORDER_LINUX)


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def pick_profile_root(base):
    """Chrome 的 --user-data-dir 要一个能写、且路径稳定的地方。

    优先环境变量（输出目录在网盘上时用它指到本地盘），其次输出目录旁边的
    隐藏目录，最后是当前目录。系统 %TEMP% 在受限环境里可能建不了子目录，
    所以不优先用它。
    """
    cands = []
    env = os.environ.get("THREEJS_VIDEO_PROFILE_DIR")
    if env:
        cands.append(Path(env))
    if base:
        cands.append(Path(base))
    cands.append(Path.cwd() / ".threejs-video-chrome")
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / (".probe-%d" % os.getpid())
            with open(str(probe), "w") as f:
                f.write("ok")
            os.remove(str(probe))
            return c
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def http_json(url, method="GET", timeout=2.0):
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# --------------------------------------------------------------------------
# 极简 WebSocket 客户端（RFC 6455，只做 CDP 需要的那部分）
# --------------------------------------------------------------------------

class WSClient(object):
    def __init__(self, url, timeout=30.0):
        u = urlsplit(url)
        host = u.hostname or "127.0.0.1"
        port = u.port or 80
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        req = (
            "GET %s HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ) % (path, host, port, key)
        self.sock.sendall(req.encode("ascii"))
        self.rf = self.sock.makefile("rb")
        status = self.rf.readline()
        if b" 101 " not in status:
            raise RuntimeError("WebSocket 握手失败: %s" % status.decode("latin1", "replace").strip())
        while True:
            line = self.rf.readline()
            if line in (b"\r\n", b"\n", b""):
                break
        self._frag = b""
        self._closed = False

    def _recv_exact(self, n):
        data = self.rf.read(n)
        if data is None or len(data) < n:
            raise ConnectionError("浏览器调试连接已断开")
        return data

    def _send_frame(self, opcode, payload):
        header = bytearray()
        header.append(0x80 | opcode)
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text):
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self):
        while True:
            h = self._recv_exact(2)
            b0, b1 = h[0], h[1]
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(n) if n else b""
            if masked:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if opcode == 0x8:
                raise ConnectionError("浏览器关闭了调试连接")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                self._frag = payload
            elif opcode == 0x0:
                self._frag += payload
            else:
                continue
            if fin:
                out = self._frag
                self._frag = b""
                return out.decode("utf-8", "replace")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


class CDPError(RuntimeError):
    pass


class CDP(object):
    def __init__(self, ws_url, timeout=60.0):
        self.ws = WSClient(ws_url, timeout=timeout)
        self._id = 0
        self._timeout = timeout
        self.last_events = []

    def call(self, method, params=None, timeout=None):
        self._id += 1
        mid = self._id
        self.ws.sock.settimeout(timeout if timeout else self._timeout)
        self.ws.send_text(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise CDPError("%s -> %s" % (method, json.dumps(msg["error"], ensure_ascii=False)))
                return msg.get("result", {})
            ev = msg.get("method")
            if ev:
                # 只留最近一点事件，出错时好排查
                self.last_events.append(ev)
                del self.last_events[:-20]

    def evaluate(self, expr, await_promise=False, timeout=None):
        r = self.call("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": bool(await_promise),
            "userGesture": True,
        }, timeout=timeout)
        if r.get("exceptionDetails"):
            details = r["exceptionDetails"]
            text = details.get("text", "")
            exc = details.get("exception", {}) or {}
            raise CDPError("页面 JS 异常: %s %s" % (text, exc.get("description", "")[:400]))
        return (r.get("result") or {}).get("value")

    def close(self):
        self.ws.close()


# --------------------------------------------------------------------------
# 静态 / 帧服务：把任意一组文件虚拟成 result0..N，查看器不用改
# --------------------------------------------------------------------------

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".sphbin": "application/octet-stream",
    ".dat": "text/plain; charset=utf-8",
}
VIEWER_FILES = ("index.html", "app.js", "three.min.js")
FRAME_RE = re.compile(r"^/d/([A-Za-z0-9_]+)/result(\d+)\.(sphbin|dat)$")


class FrameHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "threejs-video/" + VERSION

    def log_message(self, fmt, *args):
        pass

    def do_HEAD(self):
        self._dispatch(head=True)

    def do_GET(self):
        self._dispatch(head=False)

    def _dispatch(self, head):
        path = urlsplit(self.path).path
        try:
            if path == "/health":
                return self._text("ok", head)
            if path.startswith("/viewer/"):
                name = path[len("/viewer/"):]
                if name not in VIEWER_FILES:
                    return self.send_error(404)
                return self._file(VIEWER_DIR / name, head)
            m = FRAME_RE.match(path)
            if m:
                batch = self.server.batches.get(m.group(1))
                if not batch:
                    return self.send_error(404)
                idx = int(m.group(2))
                if idx >= len(batch):
                    return self.send_error(404)
                return self._file(batch[idx], head)
            return self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception:
            try:
                self.send_error(500)
            except Exception:
                pass

    def _text(self, text, head):
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _file(self, path, head):
        try:
            f = open(path, "rb")
            size = os.fstat(f.fileno()).st_size
        except OSError:
            return self.send_error(404)
        ctype = MIME.get(Path(path).suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        if head:
            f.close()
            return
        try:
            shutil.copyfileobj(f, self.wfile, 1 << 20)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            f.close()


class FrameServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, batches):
        self.batches = batches
        ThreadingHTTPServer.__init__(self, addr, FrameHandler)

    def handle_error(self, request, client_address):
        # 浏览器切页时会主动断开正在下载的帧，属正常现象，不必刷栈
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        ThreadingHTTPServer.handle_error(self, request, client_address)


def start_server(batches, port):
    httpd = FrameServer(("127.0.0.1", port), batches)
    t = threading.Thread(target=httpd.serve_forever, name="frame-http", daemon=True)
    t.start()
    return httpd


# --------------------------------------------------------------------------
# 浏览器会话
# --------------------------------------------------------------------------

class BrowserSession(object):
    def __init__(self, exe, preset, width, height, dpr, headless=True,
                 port=0, profile_root=None, log_root=None, label="w0"):
        self.exe = exe
        self.preset = preset
        self.width = width
        self.height = height
        self.dpr = dpr
        self.headless = headless
        self.label = label
        self.port = port or free_port()
        self.proc = None
        self.cdp = None
        self.profile = None
        self.log_path = None
        self._profile_root = Path(profile_root) if profile_root else None
        self._log_root = Path(log_root) if log_root else None

    # --- 启动 -------------------------------------------------------------
    def start(self, timeout=90.0):
        ver = browser_version(self.exe)
        major = _major_version(ver)
        headless_flag = "--headless=new" if major >= 112 or major == 0 else "--headless"

        base = Path(self._profile_root) if self._profile_root else Path(tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        self.profile = Path(tempfile.mkdtemp(prefix="tjv-%s-" % self.label, dir=str(base)))
        if self._log_root:
            self._log_root.mkdir(parents=True, exist_ok=True)
            self.log_path = self._log_root / ("%s-%d.log" % (self.label, int(time.time() * 1000)))
        else:
            self.log_path = self.profile / "browser.log"

        args = [self.exe]
        if self.headless:
            args.append(headless_flag)
        args += [
            "--remote-debugging-port=%d" % self.port,
            "--remote-allow-origins=*",
            "--user-data-dir=%s" % self.profile,
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-default-apps",
            "--disable-extensions",
            "--disable-component-update",
            "--disable-sync",
            "--disable-background-networking",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-ipc-flooding-protection",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--mute-audio",
            "--force-device-scale-factor=1",
            "--ignore-gpu-blocklist",
            "--window-size=%d,%d" % (self.width, self.height),
            "--disable-features=Translate,MediaRouter,OptimizationHints",
        ]
        args += GPU_PRESETS[self.preset]
        if not IS_WIN and hasattr(os, "geteuid") and os.geteuid() == 0:
            args += ["--no-sandbox", "--disable-setuid-sandbox"]
        args.append("about:blank")

        with open(self.log_path, "ab") as logf:
            self.proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT,
                                         **_popen_kwargs())
        with LIVE_PROCS_LOCK:
            LIVE_PROCS.append(self.proc)

        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("浏览器启动即退出 (code %s)\n日志: %s\n%s"
                                   % (self.proc.returncode, self.log_path, self._log_tail()))
            try:
                http_json("http://127.0.0.1:%d/json/version" % self.port, timeout=1.0)
                break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("浏览器 %.0f 秒内没有打开调试端口 %d\n日志: %s\n%s"
                               % (timeout, self.port, self.log_path, self._log_tail()))

        page = self._page_target()
        ws_url = page["webSocketDebuggerUrl"].replace("localhost", "127.0.0.1")
        self.cdp = CDP(ws_url, timeout=60.0)
        self.cdp.call("Page.enable")
        self.cdp.call("Runtime.enable")
        try:
            self.cdp.call("Network.enable")
            self.cdp.call("Network.setCacheDisabled", {"cacheDisabled": True})
        except CDPError:
            pass
        try:
            self.cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True})
            self.cdp.call("Page.bringToFront")
        except CDPError:
            pass
        self.set_viewport(self.width, self.height, self.dpr)
        return self

    def _log_tail(self, n=15):
        try:
            lines = Path(self.log_path).read_text("utf-8", "replace").splitlines()
            return "\n".join(lines[-n:])
        except Exception:
            return "(无浏览器日志)"

    def _page_target(self):
        for _ in range(20):
            try:
                items = http_json("http://127.0.0.1:%d/json/list" % self.port)
                pages = [t for t in items if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    # 优先 about:blank 的空白页，其次第一个
                    for p in pages:
                        if (p.get("url") or "").startswith("about:blank"):
                            return p
                    return pages[0]
                # 没有页面就用 PUT /json/new 开一个
                http_json("http://127.0.0.1:%d/json/new?about:blank" % self.port,
                          method="PUT", timeout=3.0)
            except Exception:
                pass
            time.sleep(0.25)
        raise RuntimeError("找不到可调试的页面 (端口 %d)" % self.port)

    def set_viewport(self, width, height, dpr):
        self.cdp.call("Emulation.setDeviceMetricsOverride", {
            "width": int(width), "height": int(height),
            "deviceScaleFactor": float(dpr), "mobile": False,
        })

    # --- 页面操作 ---------------------------------------------------------
    def navigate(self, url):
        r = self.cdp.call("Page.navigate", {"url": url}, timeout=60.0)
        if r.get("errorText"):
            raise RuntimeError("打开页面失败: %s" % r["errorText"])

    def renderer_info(self):
        js = """
        (function () {
          try {
            var c = document.getElementById('view') || document.createElement('canvas');
            var gl = c.getContext('webgl2') || c.getContext('webgl');
            if (!gl) return 'NO-WEBGL';
            var e = gl.getExtension('WEBGL_debug_renderer_info');
            return e ? String(gl.getParameter(e.UNMASKED_RENDERER_WEBGL))
                     : String(gl.getParameter(gl.RENDERER));
          } catch (err) { return 'ERR:' + err.message; }
        })()
        """
        try:
            return str(self.cdp.evaluate(js) or "")
        except Exception as e:
            return "ERR:" + str(e)

    def close(self, keep=False):
        try:
            if self.cdp:
                self.cdp.close()
        except Exception:
            pass
        self.cdp = None
        if self.proc is not None:
            kill_tree(self.proc)
            with LIVE_PROCS_LOCK:
                if self.proc in LIVE_PROCS:
                    LIVE_PROCS.remove(self.proc)
            self.proc = None
        if not keep and self.profile:
            rmtree_retry(self.profile)


def open_session(exe, cfg, label, preset=None, port=0):
    """按给定（或 auto）GPU 预设打开浏览器，返回 (session, preset, renderer)。"""
    attempted = [preset] if preset else gpu_attempts(cfg.gpu)
    last_err = None
    log_root = Path(tempfile.gettempdir()) / "threejs-video-logs"
    for i, p in enumerate(attempted):
        s = BrowserSession(exe, p, cfg.w, cfg.h, cfg.dpr,
                           headless=not cfg.headed, port=port,
                           label=label, log_root=str(log_root),
                           profile_root=getattr(cfg, "profile_root", None))
        try:
            s.start()
            info = s.renderer_info()
            if not SOFTWARE_RE.search(info):
                return s, p, info
            # 软件渲染：auto 模式继续试下一个；已经是最后一个（或显式指定）就接受
            if preset or p == "software" or i == len(attempted) - 1:
                return s, p, info
            s.close()
            last_err = "预设 %s 回落到了软件渲染: %s" % (p, info)
            say("  %s，换下一个 GPU 预设" % last_err)
        except Exception as e:
            last_err = "%s: %s" % (p, e)
            try:
                s.close()
            except Exception:
                pass
            if preset:
                raise
            say("  GPU 预设 %s 启动失败: %s" % (p, str(e).splitlines()[0]))
    raise RuntimeError("没有可用的 GPU 预设。最后一次: %s" % last_err)


# --------------------------------------------------------------------------
# 帧发现 / 批次
# --------------------------------------------------------------------------

def read_sphbin_header(path):
    try:
        with open(path, "rb") as f:
            b = f.read(SPHBIN_HDR.size)
        if len(b) < SPHBIN_HDR.size:
            return None
        v = SPHBIN_HDR.unpack(b)
        return {
            "magic": v[0], "version": v[1], "hsize": v[2], "num": v[3],
            "ntotal": v[4], "solnum": v[5], "nfields": v[6], "step": v[7],
            "flags": v[8], "hsml": v[9],
        }
    except OSError:
        return None


def discover_frames(src, fmt):
    ext = ".sphbin" if fmt == "sphbin" else ".dat"
    rx = re.compile(r"^result(\d+)" + re.escape(ext) + r"$", re.I)
    out = []
    for p in Path(src).iterdir():
        if not p.is_file():
            continue
        m = rx.match(p.name)
        if not m:
            continue
        if p.stat().st_size <= 0:
            continue
        out.append((int(m.group(1)), p))
    out.sort(key=lambda t: t[0])
    return out


def chunk_list(items, n):
    return [items[i:i + n] for i in range(0, len(items), n)]


def auto_keep(files, requested):
    """keep=auto：只保留流体+固体（header 的 ntotal+solnum），丢掉壁面点。"""
    if requested != "auto":
        return int(requested)
    if not files:
        return 0
    h = read_sphbin_header(files[0][1])
    if not h:
        return 0
    keep = int(h["ntotal"]) + int(h["solnum"])
    if keep <= 0 or keep >= int(h["num"]):
        return 0
    return keep


def auto_batch(files, mem_gb, requested):
    if requested != "auto":
        return max(2, int(requested))
    sizes = sorted(p.stat().st_size for _, p in files)
    median = sizes[len(sizes) // 2] if sizes else 0
    # 每帧在页面里大约占：原始 buffer + 位置副本 + 值副本 ≈ 2 倍文件大小
    per_frame = max(2.2 * median, 8 * 1024 * 1024)
    budget = max(0.5, float(mem_gb)) * (1024 ** 3)
    return int(max(2, min(60, budget // per_frame)))


# --------------------------------------------------------------------------
# 渲染一批
# --------------------------------------------------------------------------

RAFS = """
new Promise(function (resolve) {
  var done = false;
  function fin(v) { if (!done) { done = true; resolve(v); } }
  requestAnimationFrame(function () {
    requestAnimationFrame(function () { fin(1); });
  });
  setTimeout(function () { fin(0); }, 3000);
})
"""

HIDE_UI = """
(function (hideTriad, hideLegend) {
  ['hud','stat','tip','loading','toast'].forEach(function (k) {
    var el = document.getElementById(k);
    if (el) el.style.display = 'none';
  });
  if (hideTriad) { var t = document.getElementById('triad'); if (t) t.style.display = 'none'; }
  if (hideLegend) { var l = document.getElementById('legend'); if (l) l.style.display = 'none'; }
  document.body.style.background = '#ffffff';
  document.documentElement.style.background = '#ffffff';
  return true;
})(%s, %s)
"""


class Pins(object):
    def __init__(self):
        self.lock = threading.RLock()
        self.cam = None
        self.vrange = None
        self.state_path = None
        self.meta = {}

    def load(self, path):
        self.state_path = Path(path)
        try:
            d = json.loads(self.state_path.read_text("utf-8"))
        except Exception:
            return
        if isinstance(d.get("cam"), dict):
            self.cam = d["cam"]
        if d.get("vmin") is not None and d.get("vmax") is not None:
            self.vrange = (float(d["vmin"]), float(d["vmax"]))
        old = d.get("render") or {}
        diffs = []
        for k in ("w", "h", "dpr", "size", "keep", "box"):
            if k in old and k in self.meta and str(old[k]) != str(self.meta[k]):
                diffs.append("%s: %s -> %s" % (k, old[k], self.meta[k]))
        if self.cam or self.vrange:
            say("  续渲状态: 色标 %s，机位 %s" % (
                ("%.6g…%.6g" % self.vrange) if self.vrange else "未定",
                "已固定" if self.cam else "未定"))
        if diffs:
            say("  警告: 本次参数与已有帧不一致，接缝可能可见: " + "; ".join(diffs))

    def save(self):
        with self.lock:
            if not self.state_path:
                return
            if not self.cam and not self.vrange:
                return
            d = {"version": 1, "cam": self.cam, "render": self.meta}
            if self.vrange:
                d["vmin"], d["vmax"] = self.vrange
            try:
                tmp = str(self.state_path) + ".tmp"
                Path(tmp).write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")
                os.replace(tmp, str(self.state_path))
            except OSError:
                pass


class Progress(object):
    def __init__(self, total):
        self.total = total
        self.done = 0
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.bytes = 0

    def add(self, nbytes):
        with self.lock:
            self.done += 1
            self.bytes += nbytes
            done, total, elapsed = self.done, self.total, time.time() - self.t0
        rate = elapsed / done if done else 0
        eta = rate * max(0, total - done)
        return done, total, rate, eta


def batch_url(cfg, bid, nframes, keep):
    params = {
        "data": "/d/%s/" % bid,
        "poslive": "1",
        "rot": "0",
        "play": "0",
        "maxframes": str(max(2, nframes)),
        "ax": cfg.ax,
        "val": cfg.val,
        "cmap": cfg.cmap,
    }
    if cfg.fmt == "sphbin":
        params["fmt"] = "sphbin"
    if keep:
        params["keep"] = str(keep)
    if cfg.size != "auto":
        params["size"] = fmt_num(cfg.size)
    if cfg.reverse:
        params["reverse"] = "1"
    if cfg.box:
        params["box"] = cfg.box
    if cfg.range == "manual" and cfg.vmin is not None and cfg.vmax is not None:
        params["range"] = "manual"
        params["vmin"] = fmt_num(cfg.vmin)
        params["vmax"] = fmt_num(cfg.vmax)
    else:
        params["range"] = "frame" if cfg.range in ("auto", "frame") else cfg.range
    return params


def wait_ready(session, cfg):
    t0 = time.time()
    last_err = ""
    while time.time() - t0 < cfg.ready_timeout:
        try:
            st = session.cdp.evaluate(
                "window.__viewer ? {r:!!__viewer.ready, e:__viewer.error||'', "
                "f:__viewer.frames, n:__viewer.n} : null")
        except CDPError as e:
            st = None
            last_err = str(e)
        if st:
            if st.get("e"):
                raise RuntimeError("查看器报错: %s" % st["e"])
            if st.get("r"):
                return st
        time.sleep(0.4)
    raise RuntimeError("查看器 %.0f 秒内没有就绪%s" %
                       (cfg.ready_timeout, (": " + last_err) if last_err else ""))


def apply_camera(session, cfg, pins, stats):
    cdp = session.cdp
    explicit = any(v is not None for v in (cfg.theta, cfg.phi, cfg.radius)) or bool(cfg.focus)
    with pins.lock:
        cam = dict(pins.cam) if pins.cam else None
    if explicit:
        # 以已有/自动机位为底，再只覆盖显式给的那几项
        if cam:
            cdp.evaluate(
                "__viewer.setTargetRaw(%s, %s, %s); __viewer.setCamera(%s, %s, %s); true" % (
                    fmt_num(cam["tx"]), fmt_num(cam["ty"]), fmt_num(cam["tz"]),
                    fmt_num(cam["theta"]), fmt_num(cam["phi"]), fmt_num(cam["radius"])))
        th = "null" if cfg.theta is None else fmt_num(cfg.theta)
        ph = "null" if cfg.phi is None else fmt_num(cfg.phi)
        rd = "null" if cfg.radius is None else fmt_num(cfg.radius)
        cdp.evaluate("__viewer.setCamera(%s, %s, %s); true" % (th, ph, rd))
        if cfg.focus:
            parts = [fmt_num(x) for x in cfg.focus.split(",")]
            if len(parts) == 3:
                cdp.evaluate("__viewer.setTarget(%s, %s, %s); true" % tuple(parts))
        stats = cdp.evaluate("__viewer.stats()") or stats
        with pins.lock:
            # 显式机位优先于 render-state.json，并把它记成后续批次的新基准
            pins.cam = stats["cam"]
            pins.save()
        return
    if cam:
        cdp.evaluate(
            "__viewer.setTargetRaw(%s, %s, %s); __viewer.setCamera(%s, %s, %s); true" % (
                fmt_num(cam["tx"]), fmt_num(cam["ty"]), fmt_num(cam["tz"]),
                fmt_num(cam["theta"]), fmt_num(cam["phi"]), fmt_num(cam["radius"])))
        return
    with pins.lock:
        if pins.cam is None and stats and stats.get("cam"):
            pins.cam = dict(stats["cam"])
            pins.save()


def set_range(session, pins, cfg, stats):
    cdp = session.cdp
    with pins.lock:
        rng = pins.vrange
        if rng is None and cfg.range == "auto" and stats:
            lo = stats.get("gLo")
            hi = stats.get("gHi")
            if lo is None or hi is None or not (float(hi) > float(lo)):
                lo, hi = stats.get("gmin"), stats.get("gmax")
            if lo is not None and hi is not None and float(hi) > float(lo):
                rng = (float(lo), float(hi))
                pins.vrange = rng
                pins.save()
                with PRINT_LOCK:
                    print("  色标自动固定为 %.6g … %.6g（本批 1–99%% 分位，后续批次沿用）"
                          % rng, flush=True)
    if rng:
        cdp.evaluate("__viewer.setRange(%s, %s); true" % (fmt_num(rng[0]), fmt_num(rng[1])))


def render_batch(session, cfg, bid, frames, keep, pins, progress):
    cdp = session.cdp
    params = batch_url(cfg, bid, len(frames), keep)
    url = "http://127.0.0.1:%d/viewer/index.html?%s" % (cfg.port, urlencode(params))
    t_load = time.time()
    session.navigate(url)
    wait_ready(session, cfg)
    load_s = time.time() - t_load
    stats = cdp.evaluate("__viewer.stats()")
    cdp.evaluate(HIDE_UI % ("true" if cfg.hide_triad else "false",
                            "true" if cfg.no_legend else "false"))
    apply_camera(session, cfg, pins, stats)
    set_range(session, pins, cfg, stats)

    nbytes = 0
    n_new = 0
    for i, (src_no, _src_path) in enumerate(frames):
        out = Path(cfg.out) / ("f%04d.png" % src_no)
        if cfg.resume and out.is_file() and out.stat().st_size > 100:
            continue
        t0 = time.time()
        cdp.evaluate("__viewer.setFrame(%d); true" % i)
        painted = cdp.evaluate(RAFS, await_promise=True, timeout=30.0)
        if painted != 1 and n_new == 0:
            say("  警告: requestAnimationFrame 没触发，截图可能是旧画面")
        if cfg.settle > 0:
            time.sleep(cfg.settle / 1000.0)
        shot = cdp.call("Page.captureScreenshot",
                        {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
                        timeout=cfg.shot_timeout)
        data = base64.b64decode(shot.get("data", ""))
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("截图不是 PNG（%d 字节）" % len(data))
        tmp = str(out) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, str(out))
        nbytes += len(data)
        n_new += 1
        done, total, rate, eta = progress.add(len(data))
        with PRINT_LOCK:
            print("  [%d/%d] f%04d.png %s  %.2fs  平均 %.2fs/帧  ETA %s"
                  % (done, total, src_no, human_bytes(len(data)),
                     time.time() - t0, rate, fmt_eta(eta)), flush=True)
    return {"load_s": load_s, "new": n_new, "bytes": nbytes,
            "fps": (n_new / max(1e-9, time.time() - t_load))}


def fmt_eta(sec):
    sec = int(sec)
    if sec < 60:
        return "%ds" % sec
    if sec < 3600:
        return "%dm%02ds" % (sec // 60, sec % 60)
    return "%dh%02dm" % (sec // 3600, (sec % 3600) // 60)


# --------------------------------------------------------------------------
# render 主流程
# --------------------------------------------------------------------------

def do_render(cfg):
    src = Path(cfg.src)
    if not src.is_dir():
        die("源目录不存在: %s" % src)
    if cfg.w <= 0 or cfg.h <= 0 or cfg.dpr <= 0:
        die("--w / --h / --dpr 必须是正数")
    if cfg.range == "manual" and (cfg.vmin is None or cfg.vmax is None):
        die("--range manual 需要同时给 --vmin 和 --vmax")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.profile_root = str(pick_profile_root(out / ".threejs-video" / "chrome"))
    if not (VIEWER_DIR / "index.html").is_file():
        die("包不完整：缺少 %s" % (VIEWER_DIR / "index.html"))

    files = discover_frames(src, cfg.fmt)
    if not files:
        die("在 %s 里没有找到 result*.%s" % (src, cfg.fmt))
    if cfg.from_n is not None:
        files = [t for t in files if t[0] >= cfg.from_n]
    if cfg.to_n is not None:
        files = [t for t in files if t[0] <= cfg.to_n]
    if cfg.step and cfg.step > 1:
        files = files[::cfg.step]
    if not files:
        die("过滤后没有帧可渲染")
    total_frames = len(files)
    keep = auto_keep(files, cfg.keep)
    batch_n = max(2, auto_batch(files, cfg.mem, cfg.batch))

    batches = chunk_list(files, batch_n)
    registry = {}
    work = []
    todo_frames = 0
    skipped = 0
    for bi, chunk in enumerate(batches):
        bid = "b%d" % bi
        paths = [p for _, p in chunk]
        # 查看器至少要 result0 + result1 两个文件才会开始加载；单帧批次补一个同名项
        registry[bid] = paths * 2 if len(paths) == 1 else paths
        missing = [n for n, _ in chunk
                   if not (out / ("f%04d.png" % n)).is_file()]
        if not cfg.resume:
            missing = [n for n, _ in chunk]
        todo_frames += len(missing)
        if cfg.resume and not missing:
            skipped += len(chunk)
            continue
        work.append((bid, chunk))

    hdr = read_sphbin_header(files[0][1]) if cfg.fmt == "sphbin" else None
    npts = int(hdr["num"]) if hdr else 0
    say("源目录   : %s" % src)
    say("输出目录 : %s" % out)
    say("帧       : %d…%d，共 %d 帧%s" % (files[0][0], files[-1][0], total_frames,
                                       ("（其中 %d 帧已存在，跳过）" % skipped) if skipped else ""))
    if hdr:
        say("单帧点数 : %s（流体 %s + 固体 %s + 壁面 %s）" % (
            "{:,}".format(hdr["num"]), "{:,}".format(hdr["ntotal"]),
            "{:,}".format(hdr["solnum"]), "{:,}".format(hdr["num"] - hdr["ntotal"] - hdr["solnum"])))
    if keep:
        say("keep     : %s（只渲染前 keep 个粒子，即流体+固体）" % "{:,}".format(keep))
    say("批次     : %d 帧/批 × %d 批" % (batch_n, len(work)))
    say("分辨率   : %dx%d @dpr=%g（截图 %dx%d）" % (
        cfg.w, cfg.h, cfg.dpr, int(cfg.w * cfg.dpr), int(cfg.h * cfg.dpr)))
    if cfg.workers > 1:
        say("并行     : 最多 %d 个浏览器实例" % min(cfg.workers, len(work)))
    if not work:
        say("所有帧都已存在，无需渲染。")
        return 0

    pins = Pins()
    pins.meta = {"w": cfg.w, "h": cfg.h, "dpr": cfg.dpr,
                 "size": str(cfg.size), "keep": keep, "box": cfg.box}
    state_path = out / "render-state.json"
    pins.load(state_path)
    if cfg.range == "manual" and cfg.vmin is not None and cfg.vmax is not None:
        pins.vrange = (float(cfg.vmin), float(cfg.vmax))
    if cfg.range == "global":
        say("  注意: --range global 是按“本批”统计的，跨批可能跳变；推荐 --range auto")

    browser = find_browser(cfg.chrome)
    if not browser:
        die("没有找到 Chrome/Edge。用 --chrome 指定路径，或设环境变量 CHROME_PATH。")
    say("浏览器   : %s %s" % (browser, browser_version(browser)))

    httpd = None
    try:
        httpd = start_server(registry, cfg.port)
    except OSError as e:
        die("本地帧服务起不来（端口 %s）: %s" % (cfg.port or "自动", e))
    real_port = httpd.server_address[1]
    say("帧服务   : http://127.0.0.1:%d （虚拟批次，无需临时硬链接）" % real_port)
    cfg.port = real_port

    progress = Progress(todo_frames)
    errors = []
    t_all = time.time()
    workers = max(1, int(cfg.workers))

    def worker(worker_id, q):
        session = None
        preset = None
        while True:
            item = q.get()
            if item is None:
                break
            bid, chunk = item
            for attempt in range(cfg.retries + 1):
                try:
                    if session is None:
                        session, preset, info = open_session(
                            browser, cfg, "w%d" % worker_id, preset=None,
                            port=0)
                        say("  worker %d: %s (%s)" % (worker_id, info, preset))
                    render_batch(session, cfg, bid, chunk, keep, pins, progress)
                    break
                except Exception as e:
                    msg = str(e).splitlines()[0] if str(e) else e.__class__.__name__
                    if attempt < cfg.retries:
                        say("  worker %d: 批次 %s 失败（%s），重启浏览器重试…"
                            % (worker_id, bid, msg))
                        if session:
                            session.close(keep=cfg.keep_temp)
                            session = None
                        time.sleep(1.0)
                    else:
                        errors.append((bid, str(e)))
                        say("  worker %d: 批次 %s 失败: %s" % (worker_id, bid, msg))
                        with PRINT_LOCK:
                            traceback.print_exc()
                        if session:
                            session.close(keep=cfg.keep_temp)
                            session = None
            q.task_done()
        if session:
            session.close(keep=cfg.keep_temp)

    try:
        # 多 worker + 自动色标/机位：先单独跑第一批，把色标和机位钉死，避免各批不一致
        q = queue.Queue()
        cam_auto = not any(v is not None for v in (cfg.theta, cfg.phi, cfg.radius)) \
            and not cfg.focus
        need_pin = workers > 1 and (
            (cfg.range == "auto" and pins.vrange is None) or
            (cam_auto and pins.cam is None))
        first = work[0]
        rest = work
        if need_pin:
            rest = work[1:]
            say("先跑第 1 批以固定色标/机位…")
            q.put(first)
            threads = [threading.Thread(target=worker, args=(0, q), daemon=True)]
            for t in threads:
                t.start()
            q.put(None)
            for t in threads:
                t.join()
            if errors:
                say("第一批失败，停止。")
                return 1

        q = queue.Queue()
        threads = []
        nw = min(workers, max(1, len(rest)))
        for i in range(nw):
            t = threading.Thread(target=worker, args=(i, q), daemon=True)
            t.start()
            threads.append(t)
        for item in rest:
            q.put(item)
        for _ in threads:
            q.put(None)
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        say("\n收到 Ctrl+C，已停止排队；已截好的帧会保留，下次加 --resume 继续。")
        return 130
    finally:
        httpd.shutdown()
        httpd.server_close()
        pins.save()
        if not cfg.keep_temp:
            rmtree_retry(out / ".threejs-video", attempts=6)

    dt = time.time() - t_all
    have = len(list(out.glob("f*.png")))
    say("")
    if progress.done:
        say("完成: %d 张 png（%.1f 分钟，%.2f 秒/帧）"
            % (have, dt / 60.0, dt / max(1, progress.done)))
    else:
        say("完成: %d 张 png（%.1f 分钟，本次没有新截图）" % (have, dt / 60.0))
    if errors:
        say("有 %d 批失败：" % len(errors))
        for bid, msg in errors[:10]:
            say("  %s: %s" % (bid, msg.splitlines()[0]))
        return 1
    return 0


# --------------------------------------------------------------------------
# 编码
# --------------------------------------------------------------------------

def find_ffmpeg(explicit=""):
    cands = []
    if explicit:
        cands.append(explicit)
    env = os.environ.get("FFMPEG")
    if env:
        cands.append(env)
    cands += [str(HERE / "ffmpeg" / "bin" / ("ffmpeg.exe" if IS_WIN else "ffmpeg")),
              str(HERE / "ffmpeg" / ("ffmpeg.exe" if IS_WIN else "ffmpeg"))]
    w = shutil.which("ffmpeg")
    if w:
        cands.append(w)
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    return ""


def png_size(path):
    try:
        with open(path, "rb") as f:
            head = f.read(33)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return w, h
    except OSError:
        return None


def do_encode(cfg):
    frames = Path(cfg.frames)
    if not frames.is_dir():
        die("帧目录不存在: %s" % frames)
    files = sorted(frames.glob("f*.png"))
    nums = []
    for f in files:
        m = re.match(r"^f(\d+)\.png$", f.name)
        if m:
            nums.append(int(m.group(1)))
    if not nums:
        die("在 %s 里没有 f####.png" % frames)
    first, last = min(nums), max(nums)
    have = set(nums)
    missing = [n for n in range(first, last + 1) if n not in have]
    if missing:
        die("缺 %d 帧（例如 %s）。补齐后再编码。" %
            (len(missing), ", ".join("f%04d.png" % n for n in missing[:5])))
    ffmpeg = find_ffmpeg(cfg.ffmpeg)
    if not ffmpeg:
        die("没有找到 ffmpeg。用 --ffmpeg 指定，或把 ffmpeg.exe 放到包的 ffmpeg\\bin\\ 下。")

    scale = cfg.scale
    if scale == "auto":
        sz = png_size(files[0])
        if sz and (sz[0] > 1920 or sz[1] > 1080):
            scale = "1920:-2" if sz[0] >= sz[1] else "-2:1080"
        else:
            scale = "none"
    cmd = [ffmpeg, "-y", "-v", "error", "-framerate", str(cfg.fps),
           "-start_number", str(first), "-i", str(frames / "f%04d.png"),
           "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
           "-pix_fmt", cfg.pix_fmt]
    if scale and scale != "none":
        cmd += ["-vf", "scale=%s:flags=lanczos" % scale]
    cmd += ["-movflags", "+faststart", str(cfg.video)]
    Path(cfg.video).parent.mkdir(parents=True, exist_ok=True)
    say("编码: %d 帧 (%d…%d) @ %g fps -> %s" % (len(nums), first, last, cfg.fps, cfg.video))
    if scale and scale != "none":
        say("缩放: %s (lanczos)" % scale)
    log = Path(tempfile.mkdtemp(prefix="tjv-ff-")) / "ffmpeg.log"
    t0 = time.time()
    rc = run_to_file(cmd, log, timeout=None)
    if rc != 0:
        tail = ""
        try:
            tail = "\n".join(log.read_text("utf-8", "replace").splitlines()[-15:])
        except Exception:
            pass
        die("ffmpeg 失败 (code %d)\n%s" % (rc, tail))
    dt = time.time() - t0
    size = Path(cfg.video).stat().st_size
    say("完成: %s  %s  %.1f 秒" % (cfg.video, human_bytes(size), dt))
    return 0


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------

def do_doctor(cfg):
    say("three.js 粒子动画渲染器 %s" % VERSION)
    say("=" * 62)
    say("Python   : %s (%s)" % (sys.version.split()[0], sys.executable))
    say("平台     : %s" % sys.platform)
    ok = True

    say("")
    say("[1] 包完整性")
    for name in ("index.html", "app.js", "three.min.js"):
        p = VIEWER_DIR / name
        if p.is_file() and p.stat().st_size > 1000:
            say("  OK  viewer/%s  %s" % (name, human_bytes(p.stat().st_size)))
        else:
            say("  !!  缺少或过小: viewer/%s" % name)
            ok = False
    if 'setRange' not in (VIEWER_DIR / "app.js").read_text("utf-8", "replace"):
        say("  !!  viewer/app.js 不是本包配套版本（缺 setRange）")
        ok = False

    say("")
    say("[2] 浏览器")
    browser = find_browser(cfg.chrome)
    if not browser:
        say("  !!  没有找到 Chrome/Edge。用 --chrome 指定路径。")
        ok = False
    else:
        say("  路径: %s" % browser)
        say("  版本: %s" % (browser_version(browser) or "未知"))

    say("")
    say("[3] GPU")
    smi = shutil.which("nvidia-smi")
    if not smi and IS_WIN:
        cand = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        if Path(cand).is_file():
            smi = cand
    if smi:
        fd, tmp = tempfile.mkstemp(prefix="tjv-smi-", suffix=".log")
        os.close(fd)
        try:
            run_to_file([smi, "-L"], tmp, timeout=20, header=False)
            for line in Path(tmp).read_text("utf-8", "replace").splitlines()[:12]:
                if line.strip():
                    say("  " + line.strip())
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    else:
        say("  (没有找到 nvidia-smi，跳过)")

    renderer = ""
    preset = ""
    if browser:
        say("")
        say("[4] 无头 WebGL（这是真正决定出图速度的一步）")
        cfg.w, cfg.h, cfg.dpr = 1280, 720, 1.0
        cfg.profile_root = str(pick_profile_root(Path.cwd() / ".threejs-video-chrome"))
        try:
            s, preset, renderer = open_session(browser, cfg, "doctor")
            soft = SOFTWARE_RE.search(renderer) is not None
            say("  GPU 预设: %s" % preset)
            say("  渲染器  : %s" % renderer)
            if soft:
                say("  !!  这是软件渲染（SwiftShader/WARP），会慢 5–10 倍。")
                say("      服务器上请确认 NVIDIA 驱动和 Vulkan 运行时可用。")
                ok = False
            else:
                say("  OK  硬件渲染")
            s.close(keep=cfg.keep_temp)
        except Exception as e:
            say("  !!  启动/探测失败: %s" % str(e).splitlines()[0])
            say("      " + "\n      ".join(str(e).splitlines()[1:8]))
            ok = False
        finally:
            # 不要把隐藏的 profile 目录留在包目录里
            if not cfg.keep_temp:
                rmtree_retry(cfg.profile_root, attempts=4)

    say("")
    say("[5] ffmpeg（只有编码 mp4 需要）")
    ff = find_ffmpeg(getattr(cfg, "ffmpeg", "") or "")
    if ff:
        rc, text = cmd_text([ff, "-version"], timeout=20)
        say("  OK  %s" % (text.splitlines()[0] if text else ff))
    else:
        say("  ??  没有找到 ffmpeg。只出 png 不影响；要直接出 mp4 就装上 ffmpeg，")
        say("      或用 --ffmpeg 指定路径。")

    say("")
    say("=" * 62)
    if ok:
        say("自检通过。下一步：")
        say("  python make_video.py run --src <结果目录> --out <帧目录> --video <输出.mp4>")
        say("先用 2 帧试：加  --from 0 --to 1")
    else:
        say("自检没有全部通过，按上面的 !! 项处理。")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# selftest：造两帧小数据，跑完整链路
# --------------------------------------------------------------------------

def write_sphbin(path, points, step, hsml=0.01):
    import array
    n = len(points)
    hdr = SPHBIN_HDR.pack(b"SPHBIN\0\0", 1, 128, n, n, 0, 4, step, 4, hsml, 1e-5,
                          0.0, 0.0, 0.0, 1.2, 1.0, 0.6)
    buf = array.array("f")
    for x, y, z, p in points:
        buf.extend((x, y, z, p))
    with open(path, "wb") as f:
        f.write(hdr)
        buf.tofile(f)


def make_selftest_frames(dir_path):
    dir_path.mkdir(parents=True, exist_ok=True)
    # 一个小水块，三帧向 +x 摊开；值 p 随高度和帧变化
    nx, ny, nz = 120, 40, 20
    for k in range(3):
        pts = []
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    x = 0.012 + ix * 0.004 + k * 0.006 * (iz / max(1, nz - 1))
                    y = 0.012 + iy * 0.004
                    z = 0.012 + iz * 0.004
                    p = 1000.0 * 9.81 * (0.6 - z) + 800.0 * k + 200.0 * (iy / ny)
                    pts.append((x, y, z, p))
        write_sphbin(dir_path / ("result%d.sphbin" % k), pts, k * 10)
        say("  生成 %s（%d 点）" % (dir_path / ("result%d.sphbin" % k), len(pts)))


def do_selftest(cfg):
    root = Path(cfg.out).resolve() if cfg.out else Path(tempfile.mkdtemp(prefix="tjv-selftest-"))
    frames = root / "frames"
    shots = root / "shots"
    video = root / "selftest.mp4"
    say("自检临时目录: %s" % root)
    say("")
    say("[1/3] 生成示例帧")
    make_selftest_frames(frames)

    say("")
    say("[2/3] 渲染 3 帧（960x540）")

    rcfg = make_render_cfg(
        src=str(frames), out=str(shots), fmt="sphbin",
        from_n=None, to_n=None, step=1, batch="3", workers=1,
        w=960, h=540, dpr=1.0, size=2.0,
        theta=None, phi=None, radius=None, focus="",
        range="auto", vmin=None, vmax=None,
        box="", ax="x(m),y(m),z(m)", val="p", cmap="rainbow", reverse=False,
        keep="0", mem=1.0, settle=40, ready_timeout=300, shot_timeout=120,
        retries=1, resume=True, hide_triad=False, no_legend=False,
        keep_temp=cfg.keep_temp, port=0, chrome=cfg.chrome, gpu=cfg.gpu,
        headed=cfg.headed, profile_root=str(pick_profile_root(root / ".chrome")),
    )
    rc = do_render(rcfg)
    rmtree_retry(root / ".chrome", attempts=4)
    if rc != 0:
        die("渲染失败")
    pngs = list(shots.glob("f*.png"))
    if len(pngs) != 3:
        die("期望 3 张 png，实际 %d 张" % len(pngs))

    say("")
    say("[3/3] 编码 mp4（12 fps）")
    ecfg = make_encode_cfg(frames=str(shots), video=str(video), fps=12, crf=20,
                           preset="veryfast", scale="auto", pix_fmt="yuv420p",
                           ffmpeg="")
    rc = do_encode(ecfg)
    if rc != 0:
        die("编码失败")
    if not video.is_file() or video.stat().st_size < 1000:
        die("mp4 看起来不对: %s" % video)

    say("")
    say("自检通过。")
    say("  帧 : %s" % shots)
    say("  片 : %s (%s)" % (video, human_bytes(video.stat().st_size)))
    if not cfg.keep_temp and not cfg.out:
        shutil.rmtree(str(root), ignore_errors=True)
        say("  临时目录已删除；加 --out 或 --keep 可保留。")
    return 0


# --------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------

def add_browser_args(p):
    p.add_argument("--chrome", default="", help="Chrome/Edge 可执行文件路径（默认自动探测）")
    p.add_argument("--gpu", default="auto",
                   choices=["auto", "vulkan", "d3d11", "gl", "default", "software"],
                   help="无头浏览器的 GPU 后端（默认 auto：逐个试到不回落软件渲染）")
    p.add_argument("--headed", action="store_true", help="显示浏览器窗口（调试用，Windows 上和 --headless 互斥）")
    p.add_argument("--port", type=int, default=0, help="本地帧服务端口（0 = 自动）")
    p.add_argument("--keep-temp", action="store_true", help="保留 Chrome profile 和日志")


def add_render_args(p):
    p.add_argument("--src", required=True, help="含 result*.sphbin 的结果目录")
    p.add_argument("--out", required=True, help="PNG 输出目录")
    p.add_argument("--fmt", default="sphbin", choices=["sphbin", "dat"],
                   help="帧格式（默认 sphbin；dat 是旧文本格式）")
    p.add_argument("--from", dest="from_n", type=int, default=None, help="起始帧号（含）")
    p.add_argument("--to", dest="to_n", type=int, default=None, help="结束帧号（含）")
    p.add_argument("--step", type=int, default=1, help="每隔几帧取一帧（默认 1）")
    p.add_argument("--batch", default="auto", help="每批帧数，或 auto（按单帧大小和 --mem 计算）")
    p.add_argument("--mem", type=float, default=2.0, help="每个浏览器实例的数据内存预算 GB（默认 2）")
    p.add_argument("--workers", type=int, default=1, help="并行浏览器实例数（默认 1）")
    p.add_argument("--w", type=int, default=1920, help="视口宽（CSS px）")
    p.add_argument("--h", type=int, default=1080, help="视口高（CSS px）")
    p.add_argument("--dpr", type=float, default=1.0,
                   help="设备像素比；2 = 2 倍超采样（4K 截图后缩放），默认 1")
    p.add_argument("--size", default="auto", help="点径（CSS px，按 dpr 自动放大）；auto = 查看器自选")
    p.add_argument("--keep", default="auto",
                   help="只渲染前 N 个粒子；auto = 头部 ntotal+solnum（流体+固体，丢壁面）")
    p.add_argument("--theta", type=float, default=None, help="相机方位角（弧度）")
    p.add_argument("--phi", type=float, default=None, help="相机极角（弧度，0=俯视）")
    p.add_argument("--radius", type=float, default=None, help="相机距离")
    p.add_argument("--focus", default="", help="相机目标 x,y,z（数据坐标）")
    p.add_argument("--range", default="auto", choices=["auto", "manual", "frame", "global"],
                   help="色标：auto = 用第一批的 1–99%% 分位固定下来（推荐）")
    p.add_argument("--vmin", type=float, default=None, help="色标下限（给 --range manual 用）")
    p.add_argument("--vmax", type=float, default=None, help="色标上限")
    p.add_argument("--box", default="", help="计算域边框 x0,y0,z0,x1,y1,z1（固定机位和边框）")
    p.add_argument("--ax", default="x(m),y(m),z(m)", help="三个轴标题")
    p.add_argument("--val", default="p", help="色标标题")
    p.add_argument("--cmap", default="rainbow", help="色标：rainbow/turbo/jet/viridis/coolwarm/gray")
    p.add_argument("--reverse", action="store_true", help="反转色标")
    p.add_argument("--settle", type=int, default=60, help="每帧截图前额外等待毫秒（默认 60）")
    p.add_argument("--ready-timeout", type=int, default=900, help="等查看器就绪的秒数")
    p.add_argument("--shot-timeout", type=int, default=180, help="单张截图超时秒数")
    p.add_argument("--retries", type=int, default=1, help="整批失败后的重试次数")
    p.add_argument("--resume", dest="resume", action="store_true", default=True,
                   help="跳过已存在的帧（默认开）")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="覆盖已存在的帧")
    p.add_argument("--hide-triad", action="store_true", help="隐藏右上角坐标三面体")
    p.add_argument("--no-legend", action="store_true", help="隐藏右下角色标")


def add_encode_args(p):
    p.add_argument("--frames", default="", help="PNG 目录（run 时默认等于 --out）")
    p.add_argument("--video", default="", help="输出 mp4（run 时默认 <out>.mp4）")
    p.add_argument("--fps", type=float, default=60.0, help="输出帧率（默认 60）")
    p.add_argument("--crf", type=int, default=10, help="x264 crf（默认 10；越小越清晰越大）")
    p.add_argument("--preset", default="slow", help="x264 preset（默认 slow）")
    p.add_argument("--scale", default="auto", help="auto / none / 1920:-2 / W:H")
    p.add_argument("--pix-fmt", default="yuv420p", help="像素格式（默认 yuv420p）")
    p.add_argument("--ffmpeg", default="", help="ffmpeg 可执行文件路径")


def make_render_cfg(**kw):
    base = dict(src="", out="", fmt="sphbin", from_n=None, to_n=None, step=1,
                batch="auto", mem=2.0, workers=1, w=1920, h=1080, dpr=1.0,
                size="auto", keep="auto", theta=None, phi=None, radius=None,
                focus="", range="auto", vmin=None, vmax=None, box="",
                ax="x(m),y(m),z(m)", val="p", cmap="rainbow", reverse=False,
                settle=60, ready_timeout=900, shot_timeout=180, retries=1,
                resume=True, hide_triad=False, no_legend=False, keep_temp=False,
                port=0, chrome="", gpu="auto", headed=False)
    base.update(kw)
    return argparse.Namespace(**base)


def make_encode_cfg(**kw):
    base = dict(frames="", video="", fps=60.0, crf=10, preset="slow",
                scale="auto", pix_fmt="yuv420p", ffmpeg="")
    base.update(kw)
    return argparse.Namespace(**base)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="make_video.py",
        description="three.js 粒子动画渲染器 %s（无头 Chrome/Edge + CDP，零第三方依赖）" % VERSION)
    ap.add_argument("--version", action="version", version="%(prog)s " + VERSION)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("render", help="只出 PNG 帧")
    add_render_args(p)
    add_browser_args(p)

    p = sub.add_parser("encode", help="把 PNG 帧编码成 mp4")
    add_encode_args(p)

    p = sub.add_parser("run", help="出帧 + 编码（推荐）")
    add_render_args(p)
    add_browser_args(p)
    add_encode_args(p)

    p = sub.add_parser("doctor", help="自检浏览器 / GPU / ffmpeg")
    add_browser_args(p)
    p.add_argument("--ffmpeg", default="", help="ffmpeg 路径")

    p = sub.add_parser("selftest", help="用内置小数据跑完整链路")
    add_browser_args(p)
    p.add_argument("--out", default="", help="保留自检产物的目录")
    return ap


def main(argv=None):
    ensure_utf8_stdio()
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 0
    try:
        if args.cmd == "doctor":
            return do_doctor(args)
        if args.cmd == "selftest":
            return do_selftest(args)
        if args.cmd == "render":
            return do_render(args)
        if args.cmd == "encode":
            if not args.frames:
                die("encode 需要 --frames <PNG 目录>")
            if not args.video:
                die("encode 需要 --video <输出.mp4>")
            return do_encode(args)
        if args.cmd == "run":
            rc = do_render(args)
            if rc != 0:
                return rc
            frames = args.frames or args.out
            video = args.video or (str(Path(args.out).resolve().parent /
                                       (Path(args.out).resolve().name + ".mp4")))
            e = make_encode_cfg(frames=frames, video=video, fps=args.fps,
                                crf=args.crf, preset=args.preset, scale=args.scale,
                                pix_fmt=args.pix_fmt,
                                ffmpeg=getattr(args, "ffmpeg", ""))
            return do_encode(e)
        ap.print_help()
        return 2
    except SystemExit:
        raise
    except KeyboardInterrupt:
        say("\n已中断。")
        return 130
    except Exception as e:
        say("FAIL: %s" % e)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
