# CORTEX：GPU 算力期货的合约制度设计、实体稳定效应与控制变量实证研究（v4.3）

- **交互式项目展示页（GitHub Pages）**：https://mai-xu.github.io/QuantProject-CORTEX/
- **完整中文研究报告（PDF）**：[`report.pdf`](./report.pdf)（18 页完整版，含 Track 1 全球对标与规则书 + Track 2 v4.3 全量实证）
- **仿真交易所代码与复现指南**：[`sim/`](./sim/) · [`sim/REPRODUCE.md`](./sim/REPRODUCE.md)
- **v3 + v4.3 完整交易日志与 LLM 思考轨迹**：[`experiments/`](./experiments/) · [`experiments/README.md`](./experiments/README.md)

---

## 项目简介

AI 训练与推理集群已形成千亿美元级别的资本开支周期，但 GPU 算力叠加了**不可储存、18–24 个月高速折旧、集群拓扑与区域电价异质**三重特征，导致算力期货的合约设计远比传统大宗商品复杂。因此，我们希望设计CORTEX期货交易所（COmpute Resource Trade Exchange），使用GPU合约帮助厂商套期保值，同时借助LLM技术进行高度仿真的市场运行模拟。

本项目整合两条主线：
1. **Track 1 · 行业对标与机构级规则书**：拆解 CME `GPU1/GPU2`（CFTC 延审至 2027-01-08）、ICE `OCPI/COIL`、Bitnomial × Luxor 哈希率期货与永续架构的结构性短板，提出按经济学可替代性解耦的 **双基准合约体系（`CX-HGX8` 满配 8 卡训练节点 + `CX-CUI` 季度性能折算推理篮子）**、四支柱反操纵现货预言机、常规 21 日亚式纯现金 + 极端期 EFP/二分图最小迁移交割，以及永续合约三条红线。
2. **Track 2 · CORTEX CX-SIM v4.3 多智能体控制变量实证**：在包含 84 个异质主体（4 家算力云厂、4 家 AI 实验室、2 家宏观基金、2 家 CTA、1 家逼空猎手、3 家套利、3 家做市商、2 名危机风控官、3 位 LLM KOL 及 60 名行为散户）的 1,044 交易日（2023–2026）全匿名盲盒沙盒中，由 DeepSeek-R1 驱动全部战略决策，完成 **12 组全量 LLM 控制变量实验**（13,906 次唤醒、1.49 亿思维链 tokens、0 次规则降级、0 笔微美元守恒误差、**12/12 严格逐位重放审计通过**）与 **65 组五随机种子离线稳健性检验**，并附带 **v3 同条件双模型对照（DeepSeek-Flash V4.1 vs DeepSeek-R1）**。

---

## 核心实证结论一览

| 维度 / 编号 | 对照设计 | 核心量化实证结果（v4.3 LLM + 5 种子离线交叉验证） |
| :--- | :--- | :--- |
| **DFB 实体稳定** | `baseline_dfb` vs `nodfb` | 极度缺卡日（≥\$4.50）**-37.7%**（292→182 天），满载日 **-29.7%**，现货标准差 **-13.7%**；AI 实验室破产 **3/4 → 0/4**（盈余 +\$47.27M）；低费率（Maker -0.5 / Taker +2.0 bps）下 3 家做市商净盈 **+\$5.17M**，交易所费用池 \$400.4k，保险基金 \$5.10M（穿仓损耗 \$0） |
| **M1 期限节奏** | 2+8 季月 vs 36 连月 | 仿 CME 挂牌 36 连月使日均成交 **-50.1%**、跨期簿 **-70.9%**、12–24 月零成交率升至 **52.7%**（2.9×），逼空猎手由亏转盈（-\$1.20M → +\$2.49M） |
| **M2 仓单抵押** | 4 点非单调阶梯 | 仅抵 IM 仍致高杠杆云厂破产；**IM 折算 + 5.83% VM 回购池**实现 8 家实业 **0 破产**（5 种子 100%→0%）、价差 **-13.7%**、强平 **-75%**、清算所 \$0 损耗；95% 折扣率 `loose` 组触发道德风险反弹至 60% 破产 |
| **M3 持仓披露** | 实时 / T+3 / 黑箱 | T+0 实时使猎手夏普由 -0.64 跃至 **+1.84**（+\$3.57M）并抽血套保方 \$10.51M；完全黑箱虽冻住猎手却令做市商盈利 **-60.5%**；**T+3 滞后匿名披露**位于帕累托均衡 |
| **M4 跨代合约** | 折算统一 / 拆代 / 粗暴合并 | 拆代致成交 **-39.3%**、价差 +34.0%；无转换系数粗暴合并将跟踪误差放大 **8.0×**（\$0.064→\$0.513），导致 **2/4 云厂破产**（含稳健型云厂）且云厂盈亏恶化 -\$40.80M |
| **M5 反操纵治理** | 弱治理 vs CORTEX 四支柱 | 弱治理下 35% 份额云巨头自主发动 **15/78** 次报价砸盘（单日最大 **-895.7 bps**）；四支柱治理实现 **0/78 自主威慑（0.00 bps）**，5 种子强制对抗离线测试将偏离压降 **99.985%**（136.20→0.02 bps）；同时诚实披露隐蔽物理扣卡需靠 15% 近月限仓与链下功耗/利用率审计封堵 |
| **微生态与 CoT** | 155 放风 · 13,906 决策 | 4 家云厂高频喊话“暂停扩产”反被事后贝叶斯核验将信誉压低至 0.13–0.47；全 12 组决策 94.8% 输出算力用于内部推演，99.84% 写入永久复盘记忆；新口径匹配久期 IFRS 9 显示 Q1/Q2 解释度达 85.1%–87.2% |

---

## 快速上手与复现（支持零成本重放 + 自定义 API Key）

完整操作步骤请见 **[`sim/REPRODUCE.md`](./sim/REPRODUCE.md)**。

### 1. 安装仿真引擎与运行测试

```bash
cd sim
pip install -e ".[llm,dev]"
pytest -q
```

### 2. 零 API 成本逐位复现归档实验（\$0）

直接重放仓库内归档的 12 组 v4.3 决策，验证订单簿成交、现货价格与微美元零误差：

```bash
python scripts/replay_archived_run.py --arm baseline_dfb
python scripts/replay_archived_run.py --all
```

### 3. 接入你自己的大模型供应商与 API Key（BYOK）

复制 `sim/.env.example` 为 `sim/.env`（已被 `.gitignore` 忽略），填入任意 OpenAI 兼容供应商（DeepSeek / OpenAI / OpenRouter / SiliconFlow / 本地 Ollama / vLLM / LM Studio）的接口与密钥：

```dotenv
CORTEX_LLM_API_KEY=your-api-key-here
CORTEX_LLM_BASE_URL=https://api.deepseek.com/v1
CORTEX_LLM_MODEL=deepseek-reasoner
CORTEX_LLM_CONCURRENCY=4
```

先跑低成本 Pilot 冒烟测试（约 30 次调用），确认无误后再跑完整 1,044 交易日仿真：

```bash
python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode pilot --concurrency 4 --save-transcript
python scripts/run_v4_3_llm_simulation.py --arm manip_cortex_gov --mode full --concurrency 4 --save-transcript
```

---

## 仓库目录结构

```text
QuantProject-CORTEX/
├── index.html              # GitHub Pages 交互式展示页入口
├── report.pdf              # 18 页完整中文研究报告 PDF
├── assets/                 # 展示页静态样式、交互脚本、脱敏汇总数据与 Nano Banana 概念图
├── figures/                # 7 张 300-DPI 静态实证高清图表（fig1–fig7）
├── sim/                    # 完整脱敏版 CORTEX v4.3 交易所与多智能体仿真系统
│   ├── .env.example        # 自定义大模型供应商与 API Key 配置模板（BYOK）
│   ├── REPRODUCE.md        # 零成本重放与 BYOK 完整复现指南
│   ├── src/cortex_sim/     # 26 个核心引擎、撮合簿、84 智能体、宏观与预言机模块
│   ├── scripts/            # 仿真启动器、ReplayOracle 校验器与轨迹还原工具
│   └── tests/              # 12 套自动化单元测试
├── experiments/            # 归档实验数据与完整 LLM 轨迹（仅含 v3 与 v4.3）
│   ├── README.md           # 数据字典与 Python 读取示例
│   ├── v3/                 # v3 双模型对照（DeepSeek-Flash vs DeepSeek-R1 完整日志与轨迹）
│   └── v4_3/               # v4.3 全 12 组交易/账本/决策/重放缓存 + 8 组旗舰完整 LLM 轨迹 + 65 组离线矩阵
├── README.md
└── LICENSE
```

> **隐私与安全说明**：本公开仓库已剔除全部私密登录凭证、API Key、校园代理脚本与本机路径，所有归档实验均支持独立核验与自由复现。
