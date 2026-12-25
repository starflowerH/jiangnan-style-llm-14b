# V2 顶配双人协同训练指南（2 账号 × Kaggle `GPU T4 x2` + 本地 RTX 4060 8GB）

> **硬件角色最优分工**：
> - **账号 A（你 · Kaggle `GPU T4 x2` 32GB）** + **账号 B（朋友 · Kaggle `GPU T4 x2` 32GB）**：
>   两个独立 32GB 节点组成**双路并行合成 + A/B 拟合度消融训练阵列**，主攻 **`Qwen2.5-14B-Instruct`**（32GB 显存吃满不 OOM，中文文采远超 7B；注意 32B 塞进双 T4 极其勉强且极慢，**14B 是双 T4 的物理黄金上限**）。
> - **本机 RTX 4060 8GB（本地节点）**：
>   1. 跑全量数据清洗、24-gram 去重与 [`06_eval_fitting_dashboard.py`](../06_eval_fitting_dashboard.py) **四维拟合度定量打分**；
>   2. 直接离线跑 **V1 7B**（4-bit 仅占 ~5.5 GB 显存，全速本地试写）；
>   3. 通过 `Ollama / llama.cpp` 跑合并量化后的 **V2 14B GGUF**（`Q3_K_M` ~6.9 GB 可全塞进 8GB 显存；`Q4_K_M` ~8.5 GB 自动把 ~38/48 层放 4060 显存 + 10 层放内存，照样流畅离线用！）。
> - **🔒 隐私铁律**：你和朋友两个账号上传的 Dataset、Notebook **一律保持 `Private`**，私有文本绝不公开、全程零外部 API 调用。

---

## 一、三步跑完 V2 顶配三阶段（CPT + 三合一 SFT/NEFTune + 偏离度 DDPO）

### Step 0：准备最新“位移不变 24-gram 去重版”私有数据包
本地 [`kaggle_upload_bundle.zip`](../kaggle_upload_bundle.zip)（**8.51 MB**）已经用 24-gram 去重清除了 24 篇跨版本重刊重复件（验证集 12-gram 重合率已压至 **`0.329%`**）。
- 你和朋友**各自**把它上传到自己 Kaggle 账号的 **Private Dataset**（例如都命名为 `jn-style-private-v2`）。

### Step 1：双人并行离线合成三合一数据（各跑 ~1.5~2 小时，效率翻倍！）
把 [`V2_Step1_DataSynth_T4x2.ipynb`](./V2_Step1_DataSynth_T4x2.ipynb) 分别导入你和朋友的 Private Notebook（均选 **`GPU T4 x2` + `Internet On`**，挂载 `jn-style-private-v2`）：
- **你（账号 A）**：Cell 1 保持 `SHARD_ID = 0, NUM_SHARDS = 2` → 跑完下载 `v2_synth_shard_0.zip`
- **朋友（账号 B）**：Cell 1 仅改一行 `SHARD_ID = 1, NUM_SHARDS = 2` → 跑完下载 `v2_synth_shard_1.zip`
- 这一步会自动用未微调的 **14B** 产出：
  1. `outline_to_prose`（中性提纲 → 江南原文）
  2. `style_rewrite`（**14B 平庸 AI 稿 → 江南原文**，强力风格内容解耦）
  3. `continuation`（自然续写接龙）
  4. **Stage 3 On-Policy 偏离度加权 DPO 样本**（`chosen=江南原文` vs `rejected=14B 自己的平庸稿`，自动附偏离度权重 `deviation_weight`）

### Step 2：双账号做 14B 三阶段 A/B 拟合度消融训练（各约 5~7 小时，远低于 12h 上限）
把 `v2_synth_shard_0.zip` 与 `v2_synth_shard_1.zip` 一起上传成私有 Dataset `jn-style-v2-synth-merged`（你和朋友各传一份私有），导入 [`V2_Step2_Train_14B_CPT_SFT_DDPO.ipynb`](./V2_Step2_Train_14B_CPT_SFT_DDPO.ipynb)（均选 **`GPU T4 x2` + `Internet On`**，**同时挂载** `jn-style-private-v2` 和 `jn-style-v2-synth-merged`）：

| 账号 | Cell 1 消融参数 | 实验目的 |
|---|---|---|
| **账号 A（稳健甜点组）** | `CPT_EPOCHS = 0.8`, `SFT_EPOCHS = 1.5`, `RUN_STAGE3_DDPO = True` | 重点检验 **轻 CPT + NEFTune 三合一 SFT + 反AI腔 DDPO（85%早停）** 是否达到“江味浓且零过拟合”的最佳甜点区 |
| **账号 B（强语感对照）** | `CPT_EPOCHS = 1.2`, `SFT_EPOCHS = 1.5`, `RUN_STAGE3_DDPO = True`（或 `False` 对比 DDPO 净收益） | 对比更高 CPT 轮次是否让文风更醇厚，还是开始触发 12-gram 背诵或现代题专名串戏 |

### Step 3：回本机用四维拟合仪表盘科学选冠军！
两人都跑完后，各自下载 `v2_14b_lora_bundle.zip`（里面自带 `v2_eval_report.md` 盲测文本、`v2_generations.jsonl` 与最终 LoRA 权重），在你本机跑一条命令直接给两份模型打量化分：
```powershell
python ./jn_style_lab\06_eval_fitting_dashboard.py --eval-jsonl path\to\v2_generations.jsonl
```
**冠军判据（四项全过才算真正拟合到位）**：
1. `≤25字短段占比` 落在 **`22% ~ 34%`**（靠近江南真迹 `28.4%`）；
2. `12-gram 重合率` **`< 1.0%`** 且最长连续原句 **`< 25 字`**（零死背）；
3. `现代题专名串戏率` **`= 0.0%`**（写上海地铁/候机楼绝不蹦出姬野/天启/蚩尤）；
4. `中文 AI-Slop 密度` 相对原版 14B 下降 **`> 75%`**，且肉眼盲测最有“活人呼吸感”。

---

## 二、怎么在你的本机 RTX 4060 8GB 上同时玩 V1 (7B) 和 V2 (14B)？
- **跑 V1 (7B)**：直接解压 V1 训好的 `jiangnan_lora_for_4060.zip`，运行 [`04_local_inference_4060.py`](../04_local_inference_4060.py)，4-bit 仅占约 5.5 GB 显存，全速本地跑。
- **跑 V2 (14B)**：PyTorch 4-bit 载入 14B 约需 9.5 GB 显存（略超 8GB），推荐用 `llama.cpp` 将 `Qwen2.5-14B-Instruct` + 冠军 LoRA 合并后转为 **GGUF**：
  - **`Q3_K_M`（约 6.9 GB）**：100% 塞进 RTX 4060 8GB 显存，生成飞快（20+ tok/s）；
  - **`Q4_K_M`（约 8.5 GB）**：用 Ollama 导入后自动把 ~38/48 层放 4060 GPU + 剩余层放系统内存，画质几乎无损且流畅可用！
  *(等你拿到 V2 冠军 LoRA 后告诉我一声，我可以直接再给你一份 5 分钟的 Kaggle GGUF 合并转码一键脚本！)*
