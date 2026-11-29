"""启动本地工作台：只监听本机 127.0.0.1:8870，浏览器打开 http://127.0.0.1:8870/ 。
用 pythonw 无窗口运行时没有控制台，输出写到 数据\runlog\工作台.log。"""
import os
import sys

# 台式机算力分配（门规 v3.99.2）：工作台轻查询封顶 2 线程，不与台式机计算作业抢核
_WB_THREADS = int(os.environ.get("INVEST_WORKBENCH_THREADS", "2"))
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(_env_key, str(_WB_THREADS))
import pyarrow as _pa
_pa.set_cpu_count(_WB_THREADS)
_pa.set_io_thread_count(_WB_THREADS)

import uvicorn

from invest.platform.runtime.paths import DATA_ROOT

if __name__ == "__main__":
    if sys.stderr is None:
        log = DATA_ROOT / "runlog" / "工作台.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
    uvicorn.run("invest.app.server:app", host="127.0.0.1", port=8870, log_level="warning")
