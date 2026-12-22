"""工作台守护：工作台进程一退出（崩溃、被关掉），5 秒后自动重启（用户 11-17 要求自动重启）。
由计划任务 InvestWorkbench 在登录时用 pythonw 启动；输出写 数据\\runlog\\工作台.log。
（计划任务自带的"失败时重启"只管启动失败，不管运行中退出，所以用这个循环。）"""
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from invest.platform.runtime.paths import DATA_ROOT, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
LOG = DATA_ROOT / "runlog" / "工作台.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

while True:
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"{datetime.now(BJ):%Y-%m-%d %H:%M:%S} 北京时间 启动工作台\n")
        log.flush()
        code = subprocess.run([sys.executable, "-X", "utf8", "-u", "-B", "run_workbench.py"],
                              cwd=SYSTEM_ROOT, stdout=log, stderr=log).returncode
        log.write(f"{datetime.now(BJ):%Y-%m-%d %H:%M:%S} 北京时间 工作台退出（代码 {code}），5 秒后重启\n")
    time.sleep(5)
