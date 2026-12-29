# CORTEX CX-SIM v4.3 复现与自定义大模型接入指南（BYOK）

本目录包含完整的 **CORTEX 算力期货交易所撮合引擎与 84 智能体多主体仿真系统**（已剥离所有私人凭证与本地代理脚本，仅保留标准 OpenAI 兼容接口）。

你可以按需选择两条路径：
- **路径 A（零 API 成本）**：直接用仓库里已归档的 `experiments/v4_3/` 决策日志做逐位重放校验（`ReplayOracle`），或运行五随机种子离线机制矩阵。
- **路径 B（接入你自己的大模型供应商与 API Key）**：只需复制 `.env.example` 为 `.env` 并填入自己的 API Key，即可在任意 OpenAI 兼容模型上运行 Pilot 冒烟测试或完整 1,044 交易日仿真。

---

## 一、环境准备与单元测试

要求 Python 3.10 及以上：

```bash
cd sim
pip install -e ".[llm,dev]"
pytest -q
```

如果全部单元测试通过，说明连续双边订单簿、原生跨期价差簿、微美元守恒账本、仓单回购、COT 延迟与四支柱预言机模块均已在本地就绪。

---

## 二、路径 A：零 API 成本复现（`$0`）

### 1. 逐位重放已归档的 12 组 v4.3 全量 DeepSeek-R1 实验

不需要任何 API Key。`replay_archived_run.py` 会读取 `experiments/v4_3/<arm>/decisions.json.gz`，重新驱动整套撮合引擎与 84 智能体跑完 1,044 个交易日，并与归档的 `daily.csv` 逐日核对现货、近月价格与微美元守恒误差：

```bash
# 重放单个实验组（本地磁盘约 30–60 秒）
python scripts/replay_archived_run.py --arm baseline_dfb
python scripts/replay_archived_run.py --arm manip_cortex_gov

# 一次性逐位校验全部 12 组全量实验
python scripts/replay_archived_run.py --all
```

### 2. 运行五随机种子离线机制矩阵

```bash
python scripts/run_v4_3_offline_matrix.py
```

### 3. 还原完整 Prompt + 思维轨迹日志

为了控制单文件体积，归档的 `llm_trajectory.jsonl.gz` 抽离了重复的系统手册前缀（存放在同级目录 `system_prompt_v4_3.txt`）。如需还原逐行包含完整系统提示词的原始流水，运行：

```bash
python scripts/reconstruct_transcript.py \
  --trajectory ../experiments/v4_3/baseline_dfb/llm_trajectory.jsonl.gz \
  --out baseline_full_transcript.jsonl
```

---

## 三、路径 B：接入你自己的大模型供应商与 API Key（BYOK）

`OpenAICompatibleOracle`（见 `src/cortex_sim/agents/oracle.py`）支持所有兼容 OpenAI `/v1/chat/completions` 协议的云端或本地模型，且 `scripts/run_v4_3_llm_simulation.py` 启动时会自动读取 `sim/.env`。

### 第 1 步：创建本地 `.env`（已被 `.gitignore` 保护，不会被提交）

```bash
cp .env.example .env
```

打开 `sim/.env`，填入你自己的三项配置：

```dotenv
CORTEX_LLM_API_KEY=你的API密钥
CORTEX_LLM_BASE_URL=供应商的兼容接口地址
CORTEX_LLM_MODEL=模型标识符
CORTEX_LLM_CONCURRENCY=4
```

> 环境变量兼容说明：代码按顺序自动读取 `CORTEX_LLM_API_KEY` → `DEEPSEEK_API_KEY` → `OPENAI_API_KEY` → `OPENROUTER_API_KEY`，以及 `CORTEX_LLM_BASE_URL` → `DEEPSEEK_BASE_URL` → `OPENAI_BASE_URL`。你也可以直接在终端导出环境变量，而不写 `.env`。

### 第 2 步：常见供应商参数速查

| 供应商 / 运行方式 | `CORTEX_LLM_BASE_URL` | 推荐 `CORTEX_LLM_MODEL` | 说明 |
| :--- | :--- | :--- | :--- |
| **DeepSeek 官方** | `https://api.deepseek.com/v1` | `deepseek-reasoner` 或 `deepseek-chat` | 与本文原实验同系模型，自带服务端 Prompt Cache |
| **OpenAI 官方** | `https://api.openai.com/v1` | `gpt-4.1` / `o3-mini` | 推理系列会自动适配无 `temperature` 与 `max_completion_tokens` |
| **OpenRouter** | `https://openrouter.ai/api/v1` | `deepseek/deepseek-r1` / `anthropic/claude-sonnet-4` | 一站切换多家前沿模型做异构对比 |
| **硅基流动 SiliconFlow** | `https://api.siliconflow.cn/v1` | `deepseek-ai/DeepSeek-R1` | 国内网络直连 |
| **本地 Ollama / vLLM / LM Studio** | `http://localhost:11434/v1`（LM Studio 为 `:1234/v1`） | `deepseek-r1:32b` / `qwen3:32b` | 零 API 费用；建议把 `CORTEX_LLM_CONCURRENCY` 设为 `1` 或 `2`，`CORTEX_LLM_API_KEY=local` |

### 第 3 步：先做干跑与低成本 Pilot 冒烟测试

```bash
# 1) 检查配置、系统提示词长度与脱敏模式（不发网络请求）
python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode pilot --dry-run

# 2) 运行 Pilot 冒烟测试（仅对 5 个关键压力日 × 7 个核心主体调用约 30 次 API，验证接口连通与 JSON 输出）
python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode pilot --concurrency 4 --save-transcript
```

### 第 4 步：运行完整 1,044 交易日（2023–2026）单变量实验

Pilot 跑通后，可对任意机制臂运行全量仿真（全程约 1,150 次慢层唤醒，支持断点续跑——已完成的决策会自动写入本地 `v4_3_runtime/llm_cache_*.jsonl`，中断重跑自动复用缓存）：

```bash
# 核心因果对照（开启 vs 关闭实体反馈）
python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode full --concurrency 4 --save-transcript
python scripts/run_v4_3_llm_simulation.py --arm nodfb --mode full --concurrency 4 --save-transcript

# M1–M5 制度实验臂（按需替换 --arm）
# 可选值：term_dense_monthly | warehouse_im_only | warehouse_im_plus_vm_repo | warehouse_loose
#         cot_realtime | cot_opaque | multigen_split | multigen_naive | manip_weak_gov | manip_cortex_gov
python scripts/run_v4_3_llm_simulation.py --arm manip_cortex_gov --mode full --concurrency 4 --save-transcript
```

命令行也可以直接覆盖 `.env` 中的模型与地址，例如临时改用某个本地模型：

```bash
python scripts/run_v4_3_llm_simulation.py \
  --arm baseline_dfb --mode pilot \
  --base-url http://localhost:11434/v1 \
  --model deepseek-r1:32b \
  --concurrency 1
```

---

## 四、关键源码导航

| 文件路径 | 职责说明 |
| :--- | :--- |
| `src/cortex_sim/engine.py` | 主仿真循环、`SimulationConfig.v4_3_preset()` 制度开关配置与 84 智能体装配 |
| `src/cortex_sim/exchange.py` | 交易所清算所、保证金/仓单回购引擎、保险基金、COT 延迟与微美元守恒审计 |
| `src/cortex_sim/orderbook.py` & `spread_book.py` | 连续双边限价簿与原生跨期价差组合簿撮合 |
| `src/cortex_sim/agents/oracle.py` | `OpenAICompatibleOracle`（并发、重试、校验、断点缓存）、`RuleBasedOracle` 与 `ReplayOracle` |
| `src/cortex_sim/agents/prompts.py` | `masked_v4` 盲盒脱敏、共享日频前缀（Prompt Cache）与 16 维 JSON 指令契约 |
| `src/cortex_sim/agents/retail_ecology.py` | 60 名行为金融散户六大原型、社交传染图与 3 位 LLM KOL |
| `src/cortex_sim/macro/world.py` & `info_bus.py` | GPU 实体供需出清、跨代演进、多跳新闻/谣言传播与四支柱现货预言机 |
