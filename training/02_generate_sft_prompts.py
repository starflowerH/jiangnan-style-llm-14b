"""
可选高速步骤：用外部兼容 OpenAI 格式的大模型 API，在本地 3~5 分钟内把
data/sft_seed_chunks.jsonl 反向合成为高质量的 Stage 2 指令微调集 data/sft_train.jsonl。

注意：
  - 如果你不想花一分钱调 API，可以**完全跳过本脚本**！
    Kaggle 训练本 (03_kaggle_train_jiangnan_style.ipynb) 的 Cell 4 内置了
    【免费零成本 Kaggle GPU 离线反向合成】模式，会直接用未微调的 Qwen2.5 基座帮你合成！
  - 如果你有 DeepSeek / 阿里云百炼 Qwen / Gemini OpenAI 兼容端点等 API Key，
    用本脚本合成提示词质量会更高、速度更快，合成完重打包上传 Kaggle 即可直接跳过 Kaggle 合成步骤。

使用示例（Windows PowerShell）：
  $env:OPENAI_API_KEY="你的Key"
  $env:OPENAI_BASE_URL="https://api.deepseek.com/v1"
  $env:MODEL_NAME="deepseek-chat"
  python 02_generate_sft_prompts.py --max-samples 1800 --workers 8
"""

import argparse
import concurrent.futures
import json
import os
import threading
import urllib.request
import zipfile
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
DATA_DIR = LAB_DIR / "data"
SEED_FILE = DATA_DIR / "sft_seed_chunks.jsonl"
OUT_FILE = DATA_DIR / "sft_train.jsonl"
BUNDLE_ZIP = LAB_DIR / "kaggle_upload_bundle.zip"

SYSTEM_PROMPT = (
    "你是一位深谙作家江南（杨治）各时期文风与叙事美学的中文写作仿真模型。"
    "请严格依据用户指定的【时期】与【体裁】标签，结合给定的主题、场景或提纲进行原创写作。"
    "写作时自然融入其语言节奏、长短句错落、古今意象对照、克制而深沉的孤独感、"
    "以及恰到好处的冷幽默与留白；严禁照搬或复述任何既有作品原文段落。"
)

REVERSE_SYSTEM = (
    "你是严谨的写作编辑。你的任务是把给定的文学/随笔选段，反向提炼为一条【平白、中性、客观】的写作任务提示词。"
    "核心纪律：\n"
    "1. 只描述这段文字要写什么（人物关系、核心情节/论点、场景氛围、情绪转折与大致字数），绝不要照抄原文中的优美比喻、金句或修辞！\n"
    "2. 语气保持平实直白，像甲方或编辑给作者下需求（例如“写一段约600字的雪夜对峙场景，交代……”），这样训练时才能逼迫模型自己学会“把平白提纲转化为江南文笔”。\n"
    "3. 控制在 80~160 字以内，只输出提示词正文，不要加任何前言、解释或标题。"
)


def call_openai_compatible(base_url: str, api_key: str, model: str, genre: str, era: str, target_text: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    user_msg = (
        f"请将下面这段【体裁:{genre}】【时期:{era}】的选段（约{len(target_text)}字），"
        f"反向提炼为一条 80~160 字的平白中性写作需求：\n\n{target_text}"
    )
    payload = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 260,
        "messages": [
            {"role": "system", "content": REVERSE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def repack_bundle():
    if not BUNDLE_ZIP.exists():
        return
    with zipfile.ZipFile(BUNDLE_ZIP, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        if "sft_train.jsonl" not in zf.namelist():
            zf.write(OUT_FILE, arcname="sft_train.jsonl")
        else:
            # 重建 zip 避免重复条目
            existing = {}
            with zipfile.ZipFile(BUNDLE_ZIP, "r") as zr:
                for name in zr.namelist():
                    if name != "sft_train.jsonl":
                        existing[name] = zr.read(name)
            with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zw:
                for k, v in existing.items():
                    zw.writestr(k, v)
                zw.write(OUT_FILE, arcname="sft_train.jsonl")
    print(f"[PACKED] 已将 sft_train.jsonl 并入 {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / 1024 / 1024:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=1800, help="最多合成多少条（默认1800，足以出强江味）")
    parser.add_argument("--workers", type=int, default=6, help="并发线程数")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip()
    model = os.environ.get("MODEL_NAME", "deepseek-chat").strip()
    if not api_key:
        raise SystemExit("未检测到环境变量 OPENAI_API_KEY。如不想使用外部 API，请直接跳到 Kaggle 笔记本内零成本离线合成！")

    seeds = [json.loads(ln) for ln in SEED_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seeds = seeds[: args.max_samples]

    done_ids = set()
    if OUT_FILE.exists():
        for ln in OUT_FILE.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
    todo = [s for s in seeds if s["id"] not in done_ids]
    print(f"目标 {len(seeds)} 条，已完成 {len(done_ids)} 条，本次待合成 {len(todo)} 条（model={model}）...")

    lock = threading.Lock()
    ok, fail = 0, 0

    def worker(item):
        prompt = call_openai_compatible(base_url, api_key, model, item["genre"], item["era"], item["output"])
        user_content = f"[体裁:{item['genre']}][时期:{item['era']}]\n{prompt}"
        return {
            "id": item["id"],
            "genre": item["genre"],
            "era": item["era"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                # 关键：assistant 端一字不改保留江南原文，杜绝被提示词模型“洗淡”语感！
                {"role": "assistant", "content": item["output"]},
            ],
        }

    with OUT_FILE.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(worker, it): it for it in todo}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    rec = fut.result()
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        ok += 1
                        if ok % 50 == 0 or ok == len(todo):
                            print(f"  进度: {ok}/{len(todo)} (失败 {fail})")
                except Exception as e:
                    with lock:
                        fail += 1
                        print(f"  [WARN] 合成失败: {e}")

    print(f"完成！成功新增 {ok} 条，失败 {fail} 条 -> {OUT_FILE}")
    repack_bundle()


if __name__ == "__main__":
    main()
