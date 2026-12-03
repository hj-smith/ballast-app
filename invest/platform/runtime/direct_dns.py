"""国内数据源直连：本机代理软件（假 IP 模式）会把部分东财、乐咕域名转到走不通的线路，
这里改向阿里公共 DNS（DoH）查真实 IP 再直连，requests 与 curl_cffi（akshare）都生效。
阿里 DNS 查不到时照常走系统解析。"""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from urllib.parse import urlsplit

DIRECT_DOMAINS = ("eastmoney.com", "legulegu.com")
DOH_URL = "https://223.5.5.5/resolve?name={host}&type=A"
TTL_SECONDS = 600

_cache: dict[str, tuple[float, str | None]] = {}
_lock = threading.Lock()
_system_getaddrinfo = socket.getaddrinfo


def _wanted(host: str) -> bool:
    host = (host or "").lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in DIRECT_DOMAINS)


def real_ip(host: str) -> str | None:
    now = time.time()
    with _lock:
        hit = _cache.get(host)
        if hit and now - hit[0] < TTL_SECONDS:
            return hit[1]
    ip = None
    try:
        with urllib.request.urlopen(DOH_URL.format(host=host), timeout=5) as resp:
            answers = json.loads(resp.read().decode("utf-8")).get("Answer") or []
        ips = [a["data"] for a in answers if a.get("type") == 1]
        ip = ips[0] if ips else None
    except Exception:
        ip = None
    with _lock:
        _cache[host] = (now, ip)
    return ip


def _getaddrinfo(host, port, *args, **kwargs):
    if isinstance(host, str) and _wanted(host):
        ip = real_ip(host)
        if ip:
            return _system_getaddrinfo(ip, port, *args, **kwargs)
    return _system_getaddrinfo(host, port, *args, **kwargs)


def install() -> None:
    socket.getaddrinfo = _getaddrinfo
    try:
        import curl_cffi.curl as curl_module
        from curl_cffi.curl import Curl, CurlOpt
    except ImportError:
        return
    _ascii_cacert(curl_module)
    original = Curl.setopt

    def setopt(self, option, value):
        result = original(self, option, value)
        if option == CurlOpt.URL:
            url = value.decode() if isinstance(value, bytes) else str(value)
            parts = urlsplit(url)
            if _wanted(parts.hostname or ""):
                ip = real_ip(parts.hostname)
                if ip:
                    port = parts.port or (443 if parts.scheme == "https" else 80)
                    original(self, CurlOpt.RESOLVE, [f"{parts.hostname}:{port}:{ip}"])
        return result

    Curl.setopt = setopt


def _ascii_cacert(curl_module) -> None:
    """libcurl 读不了中文路径（N:\投资系统\…）下的证书文件：复制一份到纯英文路径给它用。"""
    import os
    import shutil
    from pathlib import Path
    source = Path(curl_module.DEFAULT_CACERT)
    if str(source).isascii():
        return
    target = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Ballast" / "cacert.pem"
    if not target.exists() or target.stat().st_size != source.stat().st_size:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    curl_module.DEFAULT_CACERT = str(target)
