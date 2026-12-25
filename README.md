# JiangNan-Style-LLM-14B：作家文风高仿真微调、四层防串书解耦与双脑推理工程

> **声明**：本仓库**仅包含模型训练代码、四层防串书引擎、任务算术 `λ` 校准脚本、无损合并与量化流水线、四维拟合评测面板及本地/云端部署工具**；**严格不包含**任何版权训练语料、模型权重文件（`.safetensors` / `.gguf`）、API 密钥或商业生成文章内容。

---

## 一、项目简介与核心解决的工程难题

本项目基于 **`Qwen/Qwen2.5-14B-Instruct`** 基座，面向消费级免费算力（Kaggle 双 Tesla T4 15GB×2）与个人消费级显卡（本地 RTX 4060 8GB），打通了一套完整的**中文作家文风高仿真训练 → 防跨书串戏解耦 → 任务算术权重校准 → 无损 GGUF 量化 → 双脑协同推理**全链路工程方案。

针对文学文风微调中长期存在的四大顽疾，本项目逐一给出了可复现、可量化的工程解：
1. **文风模仿浮于表面 / 浓郁 AI 腔（AI-Slop）**：采用 **`CPT（继续预训练）→ SFT（时代×体裁标签指令微调）→ DDPO（去 AI 腔与文体偏好对齐）`** 三阶段训练范式，将中文 AI 套话密度压至 **`0.0 / 万字`**，句长分布 JS 散度从基座 `0.0624` 降至 **`0.0076`**。
2. **微调后“跨书串戏”（Entity Leakage）**：首创 **四层防串书解耦引擎（`anti_leakage_engine.py`）**：
   - Layer 1：CPT 阶段 50% 实体替身替换 + 字符级 `offset_mapping` 精准对既有专名 Token 施加 `-100` Loss Masking；
   - Layer 2：SFT 阶段 60% 同类型实体替身 + 40% 显式条件边界隔离；
   - Layer 3：DDPO 阶段构造 240 组“文风同分布、专名零泄漏”正交偏好对；
   - Layer 4：推理期动态实体护盾与 180 词扩展黑名单拦截。
3. **重度 CPT 导致的长细纲“指令遵循退化”**：通过 **6 档任务算术（Task Arithmetic）`λ` 缩放扫描实验**，量化揭示“文风强度 vs. 剧情忠实度”相变曲线，实证锁定黄金甜点 **`λ* = 0.52`（等效 rsLoRA 缩放 `8.32`）**，在不重新训练的前提下，将长细纲剧情锚点命中率从 `60.9%` 拉升至 **`~90%`**，同时完整保留江南式短段呼吸感与零 AI 腔。
4. **单卡/双卡低显存无损合并与本地部署**：
   - 训练期采用显式 `28 / 20` 层双 T4 均衡切分 + `expandable_segments`（实测零 OOM，峰值 `GPU0=9.62GB / GPU1=11.16GB`）；
   - 合并期采用**逐分片原位 Safetensors 合并**（336 个线性层精确 `rsLoRA` 合并，内存峰值仅 ~5 GB、耗时 25 秒）+ 乒乓磁盘调度 `Q8_0 → Q4_K_M`（`8.37 GiB`，579 张量，SHA-256 校验）；
   - 本地 **RTX 4060 Laptop (8 GB VRAM)** 通过 `llama.cpp` CUDA (`-ngl 34 -fa on --cache-type-k q8_0 --cache-type-v q8_0`) 实测冷启 **`11.1 秒`**、显存仅占 **`6.32 / 8.19 GB`**、流畅生成 **`12.81 tok/s`**。

---

## 二、核心技术架构

```mermaid
flowchart LR
    A["自备私有语料<br/>(时代×体裁分层清洗)"] --> B["四层防串书引擎<br/>CPT替身+Mask / SFT条件隔离 / DDPO正交对"]
    B --> C["双 T4 28/20 均衡训练<br/>Qwen2.5-14B-Instruct + rsLoRA (r=64, α=128)"]
    C --> D["6档任务算术 λ 校准<br/>实证锁定最优 λ*=0.52 (scaling=8.32)"]
    D --> E["逐分片原位合并 & Q4_K_M 量化<br/>8.37 GiB GGUF (579 tensors)"]
    E --> F1["本地 RTX 4060 8GB 部署<br/>llama.cpp CUDA · 12.8 tok/s"]
    E --> F2["云端双脑协同生产<br/>GPU0 架构师+审稿裁判 × GPU1 校准版江南代笔"]
```

---

## 三、关键实验与量化评测指标

### 1. 四维拟合评测（对比 220 万字原著基线）
| 模型版本 | 句长 JS 散度 (越低越像) | `≤25字` 短段占比 (真迹 `31.5%`) | 12-gram 原文重合率 (防背诵) | 中文 AI-Slop (/万字) | 现代题串戏率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-14B-Instruct` 原版基座 | `0.0624` | `4.2%` | `0.0%` | 偏高 | `0.0%` |
| `V1 7B` 基线版 | `~0.025` | `25%+` | `0.0%` | `0.0` | `50.0%`（未解耦） |
| **`V2 14B` 四层防串书旗舰 (`λ=1.00`)** | **`0.0076`** | **`36.0%`** | **`0.0%`** | **`0.0`** | **`0.0%`（短题）** |

### 2. 任务算术 `λ` 权重缩放相变实测（长细纲剧情忠实 vs. 文风保持）
| `λ` 系数 | 等效 rsLoRA 缩放 | 剧情核心锚点命中率 | 扩展专名违规 | 观察结论 |
| :---: | :---: | :---: | :---: | :--- |
| `0.00` (纯基座) | `0.00` | `82.6%` | `0` | 听话但僵硬，充满 AI 播音腔 |
| `0.35` | `5.60` | `73.9%` | `0` | 轻度风格化 |
| **`0.45`** | **`7.20`** | **`91.3%`（峰值）** | **`0`** | 指令遵循反超基座，细节自然 |
| **`0.55`** | **`8.80`** | **`87.0%`** | **`0`** | 随笔短段达 `30.8%`，文风浓郁零跑偏 |
| `0.65` | `10.40` | `78.3%` | `1` | 原著次级专名开始回流 |
| `0.80` | `12.80` | `60.9%` | `0` | 长细纲剧情开始脱轨 |

> **工程定型**：合并系数锁定 **`λ* = 0.52`（`scaling = 8.32`）**，并在长篇生产中升级为 **GPU 0 架构骨架师+独立事实裁判 × GPU 1 校准版江南代笔** 的双脑协同范式，结合金圣叹文法（草蛇灰线、背面敷粉、横云断山）与 ICLR 2026 *Antislop* 结构过滤门禁，彻底消除长文剧情漂移与机器套话。

---

## 四、仓库目录结构

```text
jiangnan-style-llm-14b/
├── README.md                                  # 本说明文档
├── .gitignore                                 # 严格过滤数据集、权重、生成内容与密钥
├── docs/                                      # 技术架构、量化指纹与写作研究文档
│   ├── 01_sota_training_architecture.md       # 三阶段 CPT+SFT+DDPO SOTA 训练方案
│   ├── 02_stylometry_fingerprint_guide.md     # 文体量化指纹与提示词规范
│   ├── 03_dual_t4_and_4060_workflow.md        # 双 T4 云端与 4060 本地协同指南
│   └── 04_literary_craft_papers_and_skills.md # 中外写作典籍、2024–2026 前沿论文与 AI Writing Skills 研究宝典
├── training/                                  # 数据处理、四层防串书引擎与云端训练 Notebook
│   ├── 01_build_dataset.py                    # 语料清洗与时代/体裁分层构建
│   ├── 02_generate_sft_prompts.py             # SFT 指令构造脚本
│   ├── anti_leakage_engine.py                 # 四层防串书解耦核心模块
│   ├── patch_v2_entity_conditioning.py        # 实体替身与条件边界数据补丁
│   ├── blend_lora_weights.py                  # Stage2 SFT / Stage3 DDPO LoRA 权重融合
│   ├── 03_kaggle_train_7b_v1.ipynb            # V1 7B 基线微调
│   ├── V2_Step1_DataSynth_T4x2.ipynb          # V2 指令与正交偏好对合成
│   ├── V2_Step2_Train_14B_CPT_SFT_DDPO.ipynb  # V2 14B 旗舰三阶段训练（28/20 双 T4 切分）
│   └── V2_Essay_Specialist_14B_T4x2.ipynb     # V2 14B 纯随笔专精训练
├── calibration_and_merge/                     # 任务算术校准与无损合并量化
│   ├── V2_Lambda_Calibration.ipynb            # 6 档 λ 缩放科学扫描实验
│   ├── V2_Merge_Calibrated_L052.ipynb         # λ=0.52 逐分片原位合并 + Q4_K_M GGUF 打包
│   └── V2_Step3_Merge_GGUF_Q4KM.ipynb         # λ=1.00 原版云端合并打包
├── evaluation/                                # 四维量化拟合审计工具
│   └── 06_eval_fitting_dashboard.py           # 文体 JS 散度 / 12-gram 防背诵 / 串戏 / AI-Slop 评测面板
└── deployment/                                # 本地 RTX 4060 与云端双脑推理部署模板
    ├── 04_local_inference_4060.py             # 本地 4060 推理与防串书守卫
    ├── V4_DualBrain_Commercial_Rework_L052.ipynb # 双脑协同 + 四层质量门禁生产引擎
    ├── Modelfile.example                      # Ollama ChatML 模板
    ├── start_local_14b_webui.example.ps1      # 本地 llama.cpp CUDA 12.4 一键启动脚本模板
    └── register_local_ollama.example.ps1      # Ollama 导入脚本模板
```

---

## 五、快速复现流程

1. **准备个人合法私有语料**：按 `training/01_build_dataset.py` 规范将本地私有文本构建为分时代/体裁的 CPT 与 SFT 数据集，并经 `training/anti_leakage_engine.py` 执行四层防串书处理。
2. **云端双 T4 三阶段微调**：按顺序运行 `V2_Step1_DataSynth_T4x2.ipynb` → `V2_Step2_Train_14B_CPT_SFT_DDPO.ipynb`。
3. **任务算术校准与 GGUF 打包**：运行 `calibration_and_merge/V2_Lambda_Calibration.ipynb` 定位最优 `λ*`，再用 `V2_Merge_Calibrated_L052.ipynb` 逐分片原位合并并量化为 `Q4_K_M GGUF`。
4. **本地 RTX 4060 (8 GB) 离线启动**：
   ```powershell
   .\deployment\start_local_14b_webui.example.ps1
   # 打开浏览器访问 http://127.0.0.1:8080 即可离线写作
   ```
5. **四维量化质检**：
   ```bash
   python evaluation/06_eval_fitting_dashboard.py --eval-jsonl path/to/your_outputs.jsonl
   ```

---

## 六、合规与版权说明

- 本项目仅用于大语言模型风格迁移、防实体泄漏与长文本架构控制的学术与技术研究；
- 仓库内**不包含任何受版权保护的文学作品原文、训练数据集、预训练/微调模型权重及任何 AI 生成文章成品**；请使用者严格遵守相关著作权法及开源基座模型（Qwen2.5）许可协议。
