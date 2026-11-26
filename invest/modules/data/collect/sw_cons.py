"""申万一/二/三级行业清单与成分股采集（带连接重试退避）。

根因：申万宏源官网 `www.swsresearch.com` 偶发 RemoteDisconnected / SSLError 断连（501 次中约 5 次失败）。
增加指数退避重试，消除偶发断连导致的个别行业缺失。
"""
from __future__ import annotations

import time

import akshare as ak


def _retry(fn, attempts: int = 3, pause: float = 1.5):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if i + 1 < attempts:
                time.sleep(pause * (i + 1))
    raise last


def run(ctx) -> None:
    total = 0
    for level, info_fn in ((1, ak.index_first_info_sw), (2, ak.index_second_info_sw),
                           (3, ak.index_third_info_sw)):
        names = ctx.item(
            f"申万{level}级清单", "sw", f"index_level_{level}_info",
            lambda f=info_fn: _retry(f),
        )
        if names is None:
            continue
        total += len(names)
        chosen = names.head(ctx.sample) if ctx.sample is not None else names
        for raw_code in chosen["行业代码"]:
            code = str(raw_code).split(".")[0]
            use_legacy = level == 3 and ctx.config.sw_third_source == "legulegu"
            symbol = code + ".SI" if use_legacy else code
            fn = ak.index_third_cons_sw if use_legacy else ak.index_component_sw
            ctx.item(
                f"申万{level}:{symbol}", "sw", f"index_level_{level}_cons",
                lambda f=fn, s=symbol: _retry(lambda: f(symbol=s)),
                {"symbol": symbol},
            )
    ctx.detail["universe_count"] = total
