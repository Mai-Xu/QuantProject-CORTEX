# 实验归档数据与 LLM 思考轨迹说明（v3 与 v4.3）

本目录完整归档了本项目两代核心实验（**v3 双模型对照** 与 **v4.3 十二组全量控制变量实证**）的交易日志、机构与散户账本、策略决策、以及大模型的完整上下文与推理轨迹。所有文件均已清除本地机器路径、主机名与代理地址，并采用标准 `gzip` 压缩以满足 GitHub 托管规范。

---

## 目录总览

### 1. `experiments/v3/` — 同条件双模型对照（1,044 交易日，seed=42）

| 子目录 | 底层模型 | 核心文件 |
| :--- | :--- | :--- |
| `v3_deepseek_flash/` | DeepSeek-Flash (V4.1 API) | `daily.csv`, `agents.csv`, `liquidations.csv`, `usage.json`, `run_manifest.json`, `decisions.json.gz`, `events.jsonl.gz`, `llm_cache.jsonl.gz`, **`llm_trajectory.jsonl.gz`**（1,098 次唤醒） |
| `v3_deepseek_r1/` | DeepSeek-R1 | 同上完整文件集合，含 **`llm_trajectory.jsonl.gz`**（1,113 次唤醒） |

共享系统提示词见 `experiments/v3/system_prompt_v3.txt`。

### 2. `experiments/v4_3/` — 十二组全量 DeepSeek-R1 单变量对照 + 65 组五种子离线汇总

- **跨组汇总文件**：
  - `v4_3_master_12arm_summary.csv` / `.json`：12 组全量 LLM 实验的核心量化汇总表
  - `v4_3_multiseed_offline_matrix.json`：5 随机种子 × 13 机制臂 = 65 组离线稳健性矩阵
  - `system_prompt_v4_3.txt`：全部 12 组共享的 `masked_v4` 盲盒系统操作手册
- **12 个独立实验子目录**：
  - **全部 12 组**均包含完整的 `daily.csv`（1,044 日盘口/现货/期限/持仓/保险基金全字段）、`agents.csv`（84 个主体四年明细账本）、`cheap_talk.json`（战略放风与信誉演化）、`lifecycle.json`（企业准入/违约/救助/破产/赎回事件）、`liquidations.csv`、`usage.json`、`validation.json`、`run_manifest.json`、`decisions.json.gz`（全部唤醒的 16 维指令、中文/英文 `rationale` 与 `memory_lesson`）、`events.jsonl.gz` 与 `llm_cache.jsonl.gz`（可直接用于 `$0` 逐位重放）。
  - 其中覆盖 **DFB 与全部 M1–M5 核心机制的 8 组旗舰实验**（`baseline_dfb`、`nodfb`、`term_dense_monthly`、`warehouse_im_plus_vm_repo`、`cot_realtime`、`multigen_naive`、`manip_weak_gov`、`manip_cortex_gov`）还额外附带完整的 **`llm_trajectory.jsonl.gz`**——逐行保存每次唤醒的完整市场上下文（`prefix_user`）、机构私有账本与记忆（`suffix_user`）、结构化推理摘要（`rationale`）、写入的复盘教训（`memory_lesson`）、16 维决策参数以及精确的 `usage`（含 `reasoning` 思维链 token 消耗）。

---

## 快速读取示例（Python）

无需解压整份文件，直接流式读取任意一轮实验的 LLM 思考与决策轨迹：

```python
import gzip, json
import pandas as pd

# 1. 读取日频交易与盘口日志
daily = pd.read_csv("experiments/v4_3/baseline_dfb/daily.csv")
print(daily[["date", "spot_true", "M1_price", "total_volume", "total_oi", "insurance_fund"]].head())

# 2. 流式查看弱治理下云巨头主动发动砸盘的真实推理记录
with gzip.open("experiments/v4_3/manip_weak_gov/llm_trajectory.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        ga = rec.get("giant_action") or {}
        if rec["agent_id"] == "NC_GIANT_LOW" and abs(ga.get("spot_quote_skew", 0)) > 0:
            print(rec["date"], "reasoning_tokens=", rec.get("usage", {}).get("reasoning"), ga)
            print("  RATIONALE:", rec["rationale"])
            print("  MEMORY   :", rec["memory_lesson"])
            break
```

> 如需把 `llm_trajectory.jsonl.gz` 还原为包含重复系统提示词的原始 `decisions_transcript.jsonl`，请运行 `sim/scripts/reconstruct_transcript.py`。
