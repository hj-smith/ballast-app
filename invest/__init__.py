"""Ballast 个人投资系统。"""
import subprocess as _subprocess
import sys as _sys

if _sys.platform == "win32":
    # 采集、研究、工作台都在后台跑：它们调起的 curl.exe 等子进程一律不弹黑窗口
    _popen_init = _subprocess.Popen.__init__

    def _popen_no_window(self, *args, **kwargs):
        if not kwargs.get("creationflags"):
            kwargs["creationflags"] = _subprocess.CREATE_NO_WINDOW
        _popen_init(self, *args, **kwargs)

    _subprocess.Popen.__init__ = _popen_no_window

if _sys.stdout is None:  # pythonw 下没有控制台：进度条、print 写到空设备
    import os as _os
    _sys.stdout = _sys.stderr = open(_os.devnull, "w", encoding="utf-8")

from invest.platform.runtime import direct_dns as _direct_dns

_direct_dns.install()
