"""
本地 RTX 4060 8GB 离线推理脚本（支持对比“原版 Qwen2.5-7B” vs “江南文风 LoRA 仿真版”）
================================================================================
前提：
  1. 在 Kaggle 跑完 03_kaggle_train_jiangnan_style.ipynb，下载 jiangnan_lora_for_4060.zip
  2. 解压到本目录，使 ./jiangnan_style_lora_final/adapter_config.json 存在
  3. 推荐在 WSL2 Ubuntu（Python 3.10~3.12 + PyTorch CUDA + bitsandbytes + peft）中运行：
     python 04_local_inference_4060.py
"""

import argparse
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR / "v2_14b_t4x2"))
from anti_leakage_engine import BOUNDARY_CLAUSE, get_unprompted_entities

DEFAULT_LORA = LAB_DIR / "jiangnan_style_lora_final"

SYSTEM_PROMPT = (
    "你是一位深谙作家江南（杨治）各时期文风与叙事美学的中文写作仿真模型。"
    "请严格依据用户指定的【时期】与【体裁】标签，结合给定的主题、场景或提纲进行原创写作。"
    "写作时自然融入其语言节奏、长短句错落、古今意象对照、克制而深沉的孤独感、"
    "以及恰到好处的冷幽默与留白；严禁照搬或复述任何既有作品原文段落。"
    + BOUNDARY_CLAUSE
)

PRESETS = {
    "1": ("小说·九州史诗", "中期2005-2010"),
    "2": ("小说·九州刺客", "中期2009"),
    "3": ("随笔", "早期1996-2003"),
    "4": ("随笔", "中期盛2008-2011"),
    "5": ("刊首语", "中期盛2008-2011"),
    "6": ("序跋", "中晚期2012-2016"),
    "7": ("影评剧评", "中期盛2008-2011"),
    "8": ("访谈观点", "晚期2017-2026"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct", help="必须与 Kaggle 训练时的基座一致")
    parser.add_argument("--lora-dir", default=str(DEFAULT_LORA), help="下载解压后的 LoRA 文件夹路径")
    parser.add_argument("--max-tokens", type=int, default=750)
    parser.add_argument("--temperature", type=float, default=0.78)
    parser.add_argument("--no-anti-leak", action="store_true", help="关闭推理期原书专名防串戏锁（默认开启）")
    args = parser.parse_args()

    lora_path = Path(args.lora_dir)
    if not (lora_path / "adapter_config.json").exists():
        raise SystemExit(
            f"未找到 LoRA 权重：{lora_path}\\adapter_config.json\n"
            "请先将 Kaggle 下载的 jiangnan_lora_for_4060.zip 解压到 jn_style_lab 目录。"
        )

    print(f"正在以 4-bit NF4 加载基座模型（适配 RTX 4060 8GB）: {args.base_model}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(lora_path))
    model.eval()
    print("加载完成！进入本地离线“江味”试写台（输入 q 退出，输入 compare 可同时对照原版与微调版）。\n")

    while True:
        print("可选风格预设：")
        for k, (g, e) in PRESETS.items():
            print(f"  [{k}] {g} | {e}")
        choice = input("\n选风格编号（默认 4=中期随笔，q=退出）: ").strip() or "4"
        if choice.lower() == "q":
            break
        genre, era = PRESETS.get(choice, ("随笔", "中期盛2008-2011"))
        compare = input("是否同时对照原版基座？(y/N): ").strip().lower() == "y"
        prompt = input("请输入写作命题/场景提纲: ").strip()
        if not prompt:
            continue

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"[体裁:{genre}][时期:{era}]\n{prompt}"},
        ]
        text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(text_in, return_tensors="pt").to(model.device)
        bad_words_ids = None
        if not args.no_anti_leak:
            blocked_ents = get_unprompted_entities(prompt)
            bw = [tokenizer.encode(e, add_special_tokens=False) for e in blocked_ents]
            bad_words_ids = [ids for ids in bw if ids]

        gen_cfg = dict(
            max_new_tokens=args.max_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=0.9,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )
        if bad_words_ids:
            gen_cfg["bad_words_ids"] = bad_words_ids

        if compare:
            print("\n--- [原版基座（未微调）] ---")
            with torch.no_grad(), model.disable_adapter():
                out0 = model.generate(**inp, **gen_cfg)
            print(tokenizer.decode(out0[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip())

        print(f"\n--- [江南仿真版：{genre} | {era}] ---")
        with torch.no_grad():
            out1 = model.generate(**inp, **gen_cfg)
        print(tokenizer.decode(out1[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip())
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
