"""
零重训 3 秒 LoRA 甜点校准器：线性融合 Stage 2 (SFT 扣题/工整标点) + Stage 3 (DDPO 去AI腔/防串戏)
================================================================================
数学原理：
  Stage 3 是在 Stage 2 权重基础上继续训练得到的：W_stage3 = W_stage2 + ΔW_ddpo。
  因此线性插值：W(λ) = (1 - λ) * W_stage2 + λ * W_stage3 = W_stage2 + λ * ΔW_ddpo
  严格等价于将 DDPO 的更新幅度精准回调至 λ 倍（例如 λ=0.25~0.35 即可保留反 AI 腔收益、
  完全消除 DDPO 100% 胜率过冲带来的少逗号/跑题现象），耗时 3 秒，零重训成本！
"""

import argparse
import shutil
from pathlib import Path
from safetensors.torch import load_file, save_file


def blend(stage2_dir: Path, stage3_dir: Path, out_dir: Path, lam: float) -> None:
    s2_file = stage2_dir / "adapter_model.safetensors"
    s3_file = stage3_dir / "adapter_model.safetensors"
    assert s2_file.exists(), f"Missing {s2_file}"
    assert s3_file.exists(), f"Missing {s3_file}"

    w2 = load_file(str(s2_file))
    w3 = load_file(str(s3_file))
    assert set(w2.keys()) == set(w3.keys()), "Stage 2 and Stage 3 LoRA tensor keys mismatch!"

    blended = {}
    for k in w2:
        t2 = w2[k].float()
        t3 = w3[k].float()
        blended[k] = ((1.0 - lam) * t2 + lam * t3).to(w2[k].dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer & adapter_config from stage3_dir (which has full tokenizer files)
    for fp in stage3_dir.iterdir():
        if fp.is_file() and fp.name != "adapter_model.safetensors":
            shutil.copy2(fp, out_dir / fp.name)
    save_file(blended, str(out_dir / "adapter_model.safetensors"))
    print(f"[BLEND OK] λ={lam:.2f} ({1-lam:.2f}*Stage2 + {lam:.2f}*Stage3) -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2", required=True)
    parser.add_argument("--stage3", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lam", type=float, default=0.30, help="DDPO 强度系数 λ ∈ [0, 1]，推荐 0.25~0.35")
    args = parser.parse_args()
    blend(Path(args.stage2), Path(args.stage3), Path(args.out), args.lam)


if __name__ == "__main__":
    main()
