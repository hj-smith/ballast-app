"""量化因子实验室页面。"""
from datetime import date, timedelta

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from invest.app import kit
from invest.modules.screening import quant_lab as quant

router = APIRouter()
NAV = [dict(group="线 2 · 选股", title="量化实验室", path="/quant", section="quant_lab", order=50,
            icon='<path d="M2 13.5h12M3.5 10.5l3.2-3.2 2.6 2 3.7-5.5"/>')]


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
                    selected=selected, result=result, note=note, action=action)
