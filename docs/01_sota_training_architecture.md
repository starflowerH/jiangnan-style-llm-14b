# 作家文风高仿真 LLM 训练深度调研报告与 V2 顶配防过拟合架构方案

> **调研基准日期**：2026-12-22 ｜ **目标对象**：作家江南（杨治）全谱系高仿真中文文学模型
> **核心前提**：算力充足、追求文学仿真上限，同时严格控制**拟合程度（拒绝欠拟合“AI腔”与过拟合“背原文/串人名”）**。

---

## 一、2024–2026 顶会论文与开源工程核心结论（全部经实测检索核验）

### 1.1 为什么小语料（200万–500万字）不能盲目做全量微调（FFT）？
- **《LoRA Learns Less and Forgets Less》**（Biderman et al., arXiv）：在十亿级以上大规模领域知识注入中 FFT 强于 LoRA；但在**数百万 token 级单作者风格/指令微调**中，FFT 极易过拟合局部噪声并引发灾难性遗忘（写长文时逻辑坍塌、忽略提示词），而**覆盖全线性层（`all-linear` = 注意力 + MLP）的 LoRA**在保留基座智力与对齐风格间表现最优。
- **《Leaner Training, Lower Leakage: Revisiting Memorization in LLM Fine-Tuning with LoRA》**（arXiv 2025/2026）：系统证明低秩约束天然抑制逐字背诵（verbatim memorization），大幅降低“写新题却吐出原著原段”的过拟合泄密风险。
- **《LoRA vs. Full Fine-tuning: An Illusion of Equivalence》**（Shuttleworth et al., arXiv）：通过奇异值分解（SVD）揭示 LoRA 会在权重矩阵中引入原模型没有的**“入侵维度（Intruder Dimensions）”**，导致多阶段连续训练容易累积遗忘——**工程对策**：升级到 **DoRA（权重幅值/方向解耦）+ rsLoRA（$\alpha/\sqrt{r}$ 秩稳定缩放）**，并严控多阶段学习率衰减与通用数据锚定！

### 1.2 解决文风仿真的头号难题：风格与内容解耦（Style-Content Entanglement）
- **《EDITORS Know Your Style! Editing LoRA Subspaces for Stylistic Attribution and Imitation》**（Wang et al., **NeurIPS 2026**, `arXiv:2611.20846`）：首次指出“文风仿真失败”的本质是**风格子空间与内容子空间纠缠**——如果不做解耦，模型学到的不是“江南怎么写句子”，而是“提到雪夜就蹦出姬野和天启城”。
- **《StyleAdaptedLM》**（`arXiv:2507.18294`, 2025-07）：提出用无标签文风语料在 Base 模型上训风格 LoRA，再与 Instruct 指令模型融合（或低学习率两阶段衔接），可在保住复杂指令遵循的前提下干净迁移文风。
- **《Small Is Enough: Per-User Style Rewriting of AI-Edited Text via LoRA Adapters》**（arXiv 2026-09）：证实把任务设计为 **“将平白/AI润色稿改写为目标作者个人文风（Style Rewriting）”**，比纯自由发挥写长篇更容易剥离内容干扰、逼出纯粹的作者语言指纹！

### 1.3 2025–2026 创意写作微调的最大分水岭：为什么普通 DPO 会“杀光文采”，而 Antislop / 偏离度感知对齐 / GRPO 能破局？
- **《Antislop: A Comprehensive Framework for Identifying and Eliminating Repetitive Patterns in Language Models》**（Sam Paech et al., **arXiv:2510.15061**, 2025-10；开源项目 `github.com/sam-paech/auto-antislop`）：
  - 量化发现通用大模型输出高频 AI 套话（“slop”）的频率是人类作家的 **1,000 倍以上**（中文典型 AI 腔如：“仿佛在诉说着”“空气瞬间凝固”“命运的齿轮”“不仅如此”“总而言之”“内心涌起一股难以言喻的……”）。
  - **关键警示**：**普通序列级 Vanilla DPO 会引发模式坍塌（mode collapse），把文笔压扁变僵、反而加剧套话！**
  - **破局方案**：**FTPO（Final Token Preference Optimization）**——只在触发套话/AI 腔的那一个关键 token 位置做外科手术式 logit 惩罚，并严格早停（`early_stopping_wins ≈ 0.85`），在几乎零损伤逻辑能力的前提下彻底去 AI 味。
- **《Modifying Large Language Model Post-Training for Diverse Creative Writing》**（Chung et al., **arXiv:2503.17126**, 2025-03）：
  - 提出 **偏离度感知偏好优化（DDPO / DORPO）**：给训练样本按“与模型平庸常规输出之间的风格偏离度”加权，逼模型奖励**稀缺而有棱角的人类句式**，使 8B+ 模型写出媲美人类作家的句式多样性。
- **《Capturing Classic Authorial Style in Long-Form Story Generation with GRPO Fine-Tuning》**（Liu et al., **CoNLL / arXiv:2512.05747**, 2025-12）：
  - **两步范式**：先用作者真迹与非真迹微调一个**文风判别奖励模型（Authorship Verification Scorer, 输出 $[0,1]$）**，再用 **GRPO（组相对策略优化）** 直接优化长篇故事的作者神韵，避开传统人工偏好标注瓶颈。
- **正则化防死记硬背三件套（2025–2026 创意写作微调共识）**：
  - **NEFTune**（前向传播对 Embedding 注入均匀噪声 $\alpha = 5$）：大幅打破死记硬背，提升修辞丰富度；
  - **DoRA + rsLoRA**（`use_dora=True, use_rslora=True, r=64, alpha=128`）：在高秩下稳定捕捉复杂文学句法与微妙语气转折；
  - **严格控制轮次（1~2 epoch）+ 跨检查点实采盲测**：创意写作的 `train_loss` 持续下降往往伴随着文风僵化与复读，必须按**验证集多维指标拐点**选检查点，而不是选最后一个 step！

### 1.4 2025–2026 中文文学微调开源基座实测选型
| 开源基座 | 文学底蕴与中文语感 | 微调避坑要点 | 算力需求（BF16 DoRA/LoRA） | 推荐度 |
|---|---|---|---|---|
| **`Qwen2.5-32B-Instruct`** | 极佳：中文典故、长句韵律与对话自然度公认第一梯队，8K+ 长文稳 | 无 `<think>` 思维链干扰，生态工具（LLaMA-Factory / TRL / vLLM）零坑 | 单卡 H100/A100 80G 跑全精度 BF16（绝不用 4-bit 损精） | ⭐⭐⭐⭐⭐ **首选主力** |
| **`Qwen2.5-72B-Instruct`** | 天花板级：古今文化底蕴、暗线张力与复杂人物动机最接近前沿闭源 | 72B 参数体量需 2×H100 80G（FSDP/ZeRO-3）或 4×A100 80G | 2~4×80G GPU | ⭐⭐⭐⭐⭐ **算力无上限终极版** |
| **`Qwen3-32B`** | 推理与结构力更强 | **重大避坑**：自带 `<think>...</think>` 思考模式，用于纯文学微调**必须显式锁定 `enable_thinking=False`（`/no_think`）并清洗思维链模板**，否则会边写小说边输出“大纲自言自语” | 单卡 H100/A100 80G BF16 | ⭐⭐⭐⭐ （需严格封锁思考标签） |
| **`GLM-4-32B-0414`** | 中文语感与格式控制优秀 | 生态微调脚本略少于 Qwen | 单卡 80G BF16 | ⭐⭐⭐⭐ （可作对照实验） |

---

## 二、对当前 Kaggle 首轮 V1（7B）基线的严格审视 vs V2 顶配升级清单

正在 Kaggle 跑的 `<kaggle_user_a>/jn-style-train-7b-v1` 是极佳的**低成本冒烟基线**（帮我们验证数据链路、观察 12-gram 重合与初期江味），但对照上述论文，**算力不设限时的 V2 顶配版必须在 6 个关键环节彻底升级**：

| 维度 | 当前 Kaggle V1 基线（冒烟验证） | V2 顶配 SOTA 旗舰版（无算力上限） | 论文依据 |
|---|---|---|---|
| **基座与精度** | `Qwen2.5-7B-Instruct` + 4-bit QLoRA（有量化噪声） | **`Qwen2.5-32B-Instruct`（或 `72B`）全精度 BF16**（零量化损失） | 32B/72B 中文文采与长程逻辑跃升 |
| **PEFT 架构** | 标准 LoRA (`r=32`) | **`DoRA + rsLoRA (r=64, alpha=128)` + `NEFTune (alpha=5)` + `all-linear`** | DoRA 逼近 FFT 表达力；rsLoRA 稳高秩；NEFTune 防死背 |
| **上下文窗口** | `1280` tokens（受 T4 显存限制） | **`4096` tokens**（保留完整场景铺垫、长对白与情绪弧线） | 长文叙事连续性实证要求 |
| **任务构造（去内容纠缠）** | 单一反向指令（7B 合成） | **三合一多任务 SFT（前沿强模型合成中性提示）**：<br>① **平白大纲→江味创作**（45%）<br>② **AI平庸稿→江味风格改写**（35%，直接治 AI 腔！）<br>③ **前文续写接龙 + 访谈原话**（20%） | `Small Is Enough` (2026) + `EDITORS` (2026) 风格内容解耦 |
| **Stage 3 对齐（去AI腔）** | 无 Stage 3 | **偏离度加权 DPO / FTPO（或文风分类器奖励 GRPO）**：<br>`chosen = 江南原文` vs `rejected = 未微调 32B 同题生成稿` + 中文 Slop 惩罚 | `Antislop / FTPO` (`2510.15061`) + `DDPO` (`2503.17126`) + `GRPO` (`2512.05747`) |
| **拟合度控制** | 仅看 `val_loss` + 12-gram | **四维拟合度仪表盘 + 每 0.25 epoch 存盘自动择优**（见第三节） | `Mind the Style Gap` + 避免 loss 下降但文风僵化陷阱 |

---

## 三、如何科学把控“拟合程度”？（四维红线指标体系）

创意写作模型最危险的错觉是**只盯着 `train_loss` 降得越低越好**。我们用本地已写好的 [`06_eval_fitting_dashboard.py`](./06_eval_fitting_dashboard.py) 在**每个训练检查点（如 0.5 / 0.75 / 1.0 / 1.5 / 2.0 epoch）**自动计算以下 4 维指标，精准锁定**“神韵最像且零死背”的甜点检查点（Sweet-Spot Checkpoint）**：

### 维度 1：泛化曲线（防止欠拟合 & 经典过拟合）
- **监控**：`val_loss` 与 `train_loss` 差值（$\Delta = \text{val\_loss} - \text{train\_loss}$）。
- **判据**：
  - **欠拟合**：`val_loss` 仍在明显下降、且文风分类器得分 `< 60%`；
  - **最佳甜点区**：`val_loss` 触底趋平（拐点处），通常发生在 **CPT `0.8~1.2 epoch` + SFT `1.2~1.8 epoch`**；
  - **过拟合警报**：`train_loss` 继续骤降但 `val_loss` 连续 2 次评测回升（立即早停并回退最佳检查点！）。

### 维度 2：量化文体学指纹匹配（Stylometry Distance）
对照江南 220 万字纯亲笔真实统计基线（见 [`02_江南文风量化指纹与提示词手册.md`](./02_江南文风量化指纹与提示词手册.md)）：
- **短段节奏**：`≤25字` 独立短段占比目标 **`22% ~ 34%`**（江南真迹 `28.0%`；普通 AI 通常 `< 8%`，像砖头块）；
- **句长分布**：中位句长目标 `20 ~ 32 字`，90 分位长句 `48 ~ 68 字`（测 JS 散度越小越好）；
- **标志停顿**：省略号 `……` 密度接近每万字 `10 ~ 25` 次，破折号不过滥；
- **独立文风鉴伪分类器（Authorship Attribution Classifier）**：用**留出验证集江南真迹（正样本）vs 未微调基座同题生成稿（负样本）**训练字级 n-gram 风格判别器，给每个检查点打 **`0~100%` 江味置信分**（健康目标：`> 75%` 且未触及维度 3 过拟合红线）。

### 维度 3：防背诵与防内容串戏红线（Anti-Memorization & Disentanglement）
- **12-gram 训练集重合率**：必须 **`< 1.0%`**（超过 `2%` 即判定过拟合背诵）；
- **最长连续原文子串（LCS）**：任意生成稿与 220 万字训练集的最长逐字匹配必须 **`< 25 字`**；
- **跨题材人名串戏检测（Entity Leakage Rate）**：给模型出 5 道完全现代/无关命题（如“写上海冬夜地铁末班车”“写程序员通宵修 Bug”），检测是否非法蹦出训练书里的专有名词（`姬野/吕归尘/阿苏勒/羽然/息衍/天启/青阳/嬴无翳/苏晋安/天女葵/蚩尤/涿鹿`）——**目标严格 `0%`**！

### 维度 4：去“AI 腔”浓度（Chinese Anti-Slop Score）
- 统计 30+ 高频中文 LLM 套话（`总而言之 / 不仅如此 / 仿佛在诉说着 / 空气仿佛凝固 / 命运的齿轮 / 难以言喻 / 这一刻他明白了 / 宛如一幅 / 悄然无声 / 心头涌起` 等）的每千字出现频次：
- **目标**：相对未微调基座下降 **`> 75%`**，且不出现复读死循环（4-gram 自身重复率 `< 3%`）。

---

## 四、V2 顶配四阶段实施蓝图（确定算力环境后即可一键落码）

1. **阶段 0（数据精炼与反AI改写对构建）**：
   - 将现有 220.7 万字（及你后续若追加的《龙族》《上海堡垒》《此间的少年》）保留严格 95/5 整章切分；
   - 用强教师模型构造 **三合一 SFT 集（~4,500 条）**，特别是**“先让未微调 32B 按同一提纲写一版平庸 AI 稿 → 构造 `(AI平庸稿 -> 江南原文)` 的风格改写样本 + `(提纲, chosen=江南原文, rejected=32B平庸稿)` 的偏好对比样本”**！
   - *注*：所有偏好对 `rejected` 必须来自**你准备微调的那个 32B 基座自己的真实输出（On-Policy）**，这样 Stage 3 才能最精准地把基座骨子里的 AI 腔连根拔起！
2. **阶段 1（全精度 BF16 轻度 CPT · 语感底色注入）**：
   - `Qwen2.5-32B-Instruct`（BF16）+ `DoRA + rsLoRA (r=64, alpha=128)` + `all-linear` + `seq_len=4096` + `lr=3e-5` + `epochs=1.0`，每 `0.25 epoch` 存档并用 `06_eval_fitting_dashboard.py` 测 `val_loss` 拐点。
3. **阶段 2（三合一 SFT + NEFTune · 风格内容解耦与指令遵循）**：
   - 承接阶段 1 最佳检查点，开 `NEFTune (alpha=5.0)` + 仅 Assistant 端算 Loss + 混入 `15%` 高质量通用中文指令防遗忘，`lr=1.5e-5`、`epochs=1.5~2.0`，每 `0.25 epoch` 跑四维拟合仪表盘择优。
4. **阶段 3（去 AI 腔精修：偏离度加权 DPO / FTPO 或 分类器奖励 GRPO）**：
   - 在阶段 2 最佳检查点上，用 On-Policy `(chosen=江南原文, rejected=32B同题平庸稿)` 跑 **1 epoch 极低学习率（`5e-6`, `beta=0.1`）的偏离度加权 DPO / FTPO**（或接入独立文风分类器跑 GRPO），以 `early_stopping_wins ≈ 0.85` 刹车，彻底打掉残留 AI 腔。
5. **阶段 4（终极盲测验收与落地）**：
   - 固定 15 道覆盖全时期/全体裁的新题，输出 **未微调 32B vs V1 7B vs V2 32B(SFT) vs V2 32B(SFT+DPO/FTPO)** 四方匿名盲测报告 + 四维仪表盘雷达打分！
