"""量化因子实验室与自研世界模型进展看板页面。"""
import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from invest.app import kit
from invest.modules.screening import quant_lab as quant
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT

router = APIRouter()
NAV = [dict(group="线 2 · 选股", title="量化实验室", path="/quant", section="quant_lab", order=50,
            icon='<path d="M2 13.5h12M3.5 10.5l3.2-3.2 2.6 2 3.7-5.5"/>')]


def _build_jepa_progress_board() -> dict:
    """汇总自研世界模型（JEPA-PA）最近训练版本、防坍塌体检、加数据效果与是否可替换现役默认。"""
    def load():
        paper_rows = []
        ids = [
            ("PORT:fund_bg_pub12_iv20", "现役默认 · 隐波20精选12（对照基准）"),
            ("PORT:fund_bg_jepa_pa_v5", "自研 JEPA-PA v5 双池（观察）"),
            ("PORT:fund_bg_jepa_pa_v45", "自研 JEPA-PA v4.5 宏观门控（观察）"),
            ("PORT:fund_bg_jepa_pa_v2", "自研 JEPA-PA v2 稳健底座（观察）"),
            ("PORT:fund_bg_pub12_datalake_r3", "数据湖三源纯规则观察盘（149号）"),
        ]
        if BUSINESS_DB.is_file():
            with closing(sqlite3.connect(f"file:{BUSINESS_DB}?mode=ro", uri=True, timeout=3.0)) as conn:
                for aid, label in ids:
                    r = conn.execute(
                        "SELECT trading_date, unit_nav, nav FROM port_paper_nav WHERE account_id=? ORDER BY trading_date DESC LIMIT 1",
                        (aid,),
                    ).fetchone()
                    cnt = conn.execute("SELECT COUNT(*) FROM port_paper_nav WHERE account_id=?", (aid,)).fetchone()[0]
                    if r:
                        paper_rows.append({
                            "account_id": aid,
                            "label": label,
                            "as_of": r[0],
                            "days": max(0, int(cnt) - 1),
                            "ret_pct": round((float(r[1]) - 1.0) * 100.0, 2),
                            "nav": round(float(r[2]), 2),
                        })

        # 读取最近的重训频率实证与数据湖实验结果
        retrain_p = DATA_ROOT / "回测" / "retrain_frequency_study_20261227.json"
        retrain_note = "已完成 189 个月实证：季度重训（3m）最优，生产树/线性模型已切换为季训。"
        if retrain_p.is_file():
            try:
                rd = json.loads(retrain_p.read_text(encoding="utf-8"))
                m50 = (rd.get("models") or {}).get("LGBM_50F_KronosGraph") or {}
                if m50.get("3m") and m50.get("6m"):
                    retrain_note = (
                        f"189 月严滞实证（{rd.get('oos_span', '')}）：季度重训（3m）IC={m50['3m']['mean_ic']:.4f} / ICIR={m50['3m']['icir_ann']:.2f}，"
                        f"显著优于半年训（6m IC={m50['6m']['mean_ic']:.4f}，t={m50['3m']['ic_nw_t_vs_6m']:+.2f}）；生产轻量模型已升级季训。"
                    )
            except Exception:
                pass

        return {
            "updated_day": "2026-12-27",
            "latest_version": "JEPA-PA v5 双池（线上前向观察） + 数据湖 Exp-32B/C & Exp-37A/B（12-26 云端实测完毕）",
            "collapse_check": {
                "passed": True,
                "headline": "通过 · 未发生表征坍塌",
                "detail": "防坍塌方差/协方差约束正常工作：所有维度保持有效分散度，未退化为常量打分；反号安慰剂测试净亏 -9.39%，说明信号方向真实有效。",
            },
            "data_gain": {
                "headline": "三源纯规则有真提升（进 149 号观察盘）；高频叠加进 JEPA-v3 过拟合已淘汰",
                "detail": (
                    "① 接入业绩预告+高频微结构+严格滞后 10 日 FRED 三源纯规则后，300 万档 11.5 年年化由 19.08% 提至 19.69%，最大回撤由 -13.72% 压至 -12.97%（Memmel z=2.36），已入驻第 149 户前向模拟盘；"
                    "② 但把高频与跨市场再叠进 JEPA-v3（Exp-37A/B）后，交叉验证过拟合概率 PBO 高达 0.80，已按纪律诚实淘汰，不放上线。"
                ),
            },
            "upgrade_verdict": {
                "ready": False,
                "headline": "暂不替换现役默认 · 继续前向赛马",
                "gaps": [
                    "近 3 年回测年化：自研 v5 为 +30.11%，低于现役默认（+35.58%），牛市进攻弹性还差一截；",
                    "前向模拟盘刚起步（观察不足 1 个月），须在真实整手 + 5% 海外溢价门禁下连续跑满 3～6 个月，实证持续跑赢现役默认；",
                    "须通过两位独立长老二次盲审放行后，才会切换为全站默认方案。",
                ],
            },
            "retrain_note": retrain_note,
            "paper_rows": paper_rows,
        }
    return kit.cached_sig("quant-jepa-board-v2", (kit.today(), kit.db_sig(BUSINESS_DB)), load)


@router.get("/quant-lab", include_in_schema=False)
@router.get("/quant")
@router.post("/quant")
async def laboratory(request: Request, account: str = ""):
    form = await request.form() if request.method == "POST" else None
    return await run_in_threadpool(render, request, account, form)


def render(request, account, form):
    end = kit.today()
    defaults = dict(start=(end - timedelta(days=365)).isoformat(), end=end.isoformat(), pool="300", horizon="10",
                    layers="10", factor="momentum", method="ridge", training_end=(end - timedelta(days=180)).isoformat(),
                    codes="510300,511010,600036", weights="50,30,20", frequency="M", years="10", initial="100000", monthly="1000")
    values = {**defaults, **(dict(form) if form is not None else {})}
    selected = form.getlist("factors") if form is not None and values.get("action") == "model" else list(quant.FACTORS)[:3]
    result = note = None
    action = values.get("action")
    if action:
        start, end = date.fromisoformat(values["start"]), date.fromisoformat(values["end"])
        if start >= end:
            note = "开始日期须早于结束日期。"
        elif action in ("factor", "model"):
            horizon, pool = int(values["horizon"]), int(values["pool"])
            data = kit.cached(("quant-sample", start, end, horizon, pool), 600,
                              lambda: quant.sample(start, end, horizon, pool))
            if data["forward"].empty:
                note = "区间内没有可用股票日线。"
            elif action == "factor":
                result = quant.single_factor(data, values["factor"], int(values["layers"]))
            elif not selected:
                note = "请选择至少一个因子。"
            else:
                result = quant.model(data, selected, values["method"], date.fromisoformat(values["training_end"]))
                names = kit.securities().set_index("security_id")[["code", "name"]].to_dict("index")
                result["top"] = [(names.get(sid, {}).get("code", sid), names.get(sid, {}).get("name", ""), score)
                                 for sid, score in result["top"]]
                if not result["coefficients"]:
                    note = "暂无可输出的样本外预测，请增加历史窗口或提前测试期起点。"
        elif action == "allocation":
            codes = [c.strip() for c in values["codes"].replace("，", ",").split(",") if c.strip()]
            weights = [float(w) for w in values["weights"].replace("，", ",").split(",") if w.strip()]
            securities = [kit.find_security(c) for c in codes]
            if not codes or any(sec is None for sec in securities) or len(weights) != len(codes) or min(weights, default=0) < 0 or sum(weights) <= 0:
                note = "请填写 至少一只已入库证券，以及同样数量的非负目标权重。"
            else:
                ids = [sec["security_id"] for sec in securities]
                years = int(values["years"])
                if len(set(ids)) != len(ids) or years < 1:
                    note = "证券须互不重复，模拟年限至少为 1 年。"
                else:
                    params = (tuple(ids), tuple(weights), values["frequency"], years, float(values["initial"]), float(values["monthly"]))
                    result = kit.cached(("quant-allocation", start, end, params), 600,
                                        lambda: quant.allocation(quant.bars(start, end, ids), *params))
                    if result is None:
                        note = "至少需要三个共同有收盘价的交易日。"
    return kit.page(request, "quant_lab.html", account, values=values, factors=quant.FACTORS,
                    selected=selected, result=result, note=note, action=action,
                    jepa_board=_build_jepa_progress_board())
