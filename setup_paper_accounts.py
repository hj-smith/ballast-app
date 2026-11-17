"""在正式业务库建立四条规则的前向模拟账户；重复执行复用原账户。"""
from datetime import date
from decimal import Decimal

from invest.modules.simulation.candidates import TURTLE_LOW10
from invest.modules.simulation.model import Scenario
from invest.modules.simulation.paper import paper_accounts
from invest.modules.simulation.strategy import Policy, paper_create
from invest.platform.runtime.paths import ACCOUNTS_DB

START_DAY = date(2026, 11, 17)
PLANS = (
    ("模拟·趋势突破", "trend_breakout@1", None),
    ("模拟·缩量回踩", "support_pullback@1", None),
    ("模拟·海龟通道", "turtle_breakout@1", TURTLE_LOW10),
    ("模拟·主升浪", "main_wave@1", None),
)


def setup_paper_accounts() -> list[dict]:
    existing = {row["name"]: row for row in paper_accounts()}
    for name, rule_id, exit_mode in PLANS:
        if name in existing:
            continue
        paper_create(name, Policy(opening_cash=Decimal("1000000"), max_positions=5,
                                  scenario=Scenario.OPEN_SCENARIO, benchmark="000300",
                                  exit_mode=exit_mode), [rule_id], START_DAY)
    names = {name for name, _, _ in PLANS}
    return [row for row in paper_accounts() if row["name"] in names]


if __name__ == "__main__":
    print(f"账户库：{ACCOUNTS_DB}")
    for account in setup_paper_accounts():
        policy = account["policy_json"]
        print(f"{account['name']} ｜ {account['account_id']} ｜ "
              f"规则 {', '.join(account['rule_ids'])} ｜ 起始日 {account['start_day']} ｜ "
              f"推进至 {account['current_day']} ｜ {account['scenario']} ｜ "
              f"初始资金 {policy['opening_cash']} ｜ 最多 {policy['max_positions']} 只 ｜ "
              f"基准 {policy['benchmark']} ｜ 退出 {policy['exit_mode'] or '规则默认'}")
