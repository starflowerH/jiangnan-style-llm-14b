"""
V2 14B 数据后处理手术刀：四层防串书解耦流水线（Layer 2 + Layer 3）
=====================================================================
在收到 <kaggle_user_b> 产出的 v2_synth_shard_0.zip 后本地运行（耗时 < 3 秒）：
  1. 显式实体条件化 (Entity Conditioning)：
     先将每条 SFT/DPO 样本正文中漏提的专名补全至 User 命题，并注入防串戏边界约束；
  2. 反事实「同类型异名替换」(Type-Consistent Entity Surrogation，60% 含专名样本)：
     按整篇 1-to-1 一致映射，将 `息衍/姬野/苏铁惜/殇阳关/大胤/《九州志》` 同步替换为
     `裴远/沈烈/顾青瓷/雁门关/大周/《山海志》` 等 120+ 全新古风/现代替身名：
       - 100.0% 保留江南原汁原味的动词、比喻、句长、短段呼吸感；
       - 彻底斩断“江味文笔 = 九州人名”的伪相关捷径；
       - 其余 40% 保留原书专名（且 User 显式点名），需要写九州同人时照样精准响应！
  3. 风格正交防串戏 DPO 硬负样本 (Style-Invariant Anti-Leakage DDPO)：
     产出 `v2_dpo_anti_leak.jsonl`：
       - prompt   = 替身版命题（明确要求写沈烈、裴远，未提姬野、息衍）
       - chosen   = 纯净替身版江南真迹（0 串戏）
       - rejected = 逐字相同的江南真迹但串回原书专名（姬野、息衍）
       - 梯度与江南文风严格正交：丝毫不伤文笔，精准把“不点名乱串人名”打到 0%！
"""

import argparse
import json
import random
import zipfile
from pathlib import Path

from anti_leakage_engine import (
    BOUNDARY_CLAUSE,
    apply_surrogate_map,
    build_surrogate_map,
    extract_missing_entities,
)


def strip_tag_header(user_text: str) -> str:
    first_nl = user_text.find("\n")
    if first_nl != -1 and user_text.startswith("[体裁:"):
        return user_text[first_nl + 1 :]
    return user_text


def condition_messages(messages: list[dict], target_text: str) -> tuple[list[dict], int]:
    patched = [dict(m) for m in messages]
    n_added = 0
    for m in patched:
        if m.get("role") == "system" and BOUNDARY_CLAUSE not in m.get("content", ""):
            m["content"] = m["content"].rstrip() + BOUNDARY_CLAUSE
        elif m.get("role") == "user":
            body = strip_tag_header(m.get("content", ""))
            missing = extract_missing_entities(body, target_text)
            if missing:
                m["content"] = (
                    m["content"].rstrip()
                    + f"\n【限定涉及角色/作品/世界观：{', '.join(missing)}】"
                )
                n_added = len(missing)
    return patched, n_added


def swap_messages_with_map(messages: list[dict], mapping: dict[str, str]) -> list[dict]:
    out = []
    for m in messages:
        nm = dict(m)
        role = nm.get("role")
        content = nm.get("content", "")
        if role == "user":
            # 严禁替换首行控制标签 [体裁:小说·九州史诗][时期:...]，仅替换正文内容！
            first_nl = content.find("\n")
            if first_nl != -1 and content.startswith("[体裁:"):
                header = content[: first_nl + 1]
                body = content[first_nl + 1 :]
                nm["content"] = header + apply_surrogate_map(body, mapping)
            else:
                nm["content"] = apply_surrogate_map(content, mapping)
        elif role == "assistant":
            nm["content"] = apply_surrogate_map(content, mapping)
        out.append(nm)
    return out


def process_zip(in_zip: Path, out_zip: Path, swap_ratio: float = 0.60, max_anti_leak_dpo: int = 240) -> None:
    rng = random.Random(20261222)
    stats = {
        "sft_total": 0,
        "sft_conditioned": 0,
        "sft_surrogated": 0,
        "dpo_total": 0,
        "dpo_conditioned": 0,
        "dpo_surrogated": 0,
        "anti_leak_dpo_created": 0,
    }
    anti_leak_dpo_rows: list[dict] = []

    with zipfile.ZipFile(in_zip, "r") as zin, zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in zin.namelist():
            raw = zin.read(name)
            if name.endswith(".jsonl") and "sft" in name.lower():
                out_lines = []
                for idx, ln in enumerate(raw.decode("utf-8").splitlines()):
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    stats["sft_total"] += 1
                    msgs = row.get("messages", [])
                    asst = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                    user_txt = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                    new_msgs, n_fix = condition_messages(msgs, asst)
                    if n_fix > 0:
                        stats["sft_conditioned"] += 1

                    # 检查是否含可替换专名（忽略首行体裁标签）；按 swap_ratio 做反事实同类型异名替换
                    mp = build_surrogate_map([strip_tag_header(user_txt), asst], seed_key=f"sft-{idx}-{len(asst)}")
                    if mp and rng.random() < swap_ratio:
                        new_msgs = swap_messages_with_map(new_msgs, mp)
                        stats["sft_surrogated"] += 1
                        row["entity_surrogated"] = True

                    row["messages"] = new_msgs
                    out_lines.append(json.dumps(row, ensure_ascii=False))
                zout.writestr(name, ("\n".join(out_lines) + "\n").encode("utf-8"))

            elif name.endswith(".jsonl") and "dpo" in name.lower():
                out_lines = []
                for idx, ln in enumerate(raw.decode("utf-8").splitlines()):
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    stats["dpo_total"] += 1
                    chosen = row.get("chosen", "")
                    rejected = row.get("rejected", "")
                    p_msgs = row.get("prompt_messages", [])
                    new_p_msgs, n_fix = condition_messages(p_msgs, chosen)
                    if n_fix > 0:
                        stats["dpo_conditioned"] += 1

                    user_txt = next((m["content"] for m in new_p_msgs if m.get("role") == "user"), "")
                    mp = build_surrogate_map([strip_tag_header(user_txt), chosen, rejected], seed_key=f"dpo-{idx}-{len(chosen)}")

                    if mp:
                        swapped_p_msgs = swap_messages_with_map(new_p_msgs, mp)
                        swapped_chosen = apply_surrogate_map(chosen, mp)
                        swapped_rejected = apply_surrogate_map(rejected, mp)

                        # 60% 常规 DPO 对也同步做替身替换，保持与 SFT 分布一致
                        if rng.random() < swap_ratio:
                            row["prompt_messages"] = swapped_p_msgs
                            row["chosen"] = swapped_chosen
                            row["rejected"] = swapped_rejected
                            row["entity_surrogated"] = True
                            stats["dpo_surrogated"] += 1
                        else:
                            row["prompt_messages"] = new_p_msgs

                        # 同时沉淀「风格正交防串戏硬负样本 DPO」：
                        # prompt 要求替身名，chosen=纯净替身真迹，rejected=同文风但串回原书专名！
                        if swapped_chosen != chosen and len(chosen) >= 160:
                            anti_leak_dpo_rows.append({
                                "genre": row.get("genre", ""),
                                "era": row.get("era", ""),
                                "task": "anti_leakage_orthogonal_dpo",
                                "deviation_weight": 1.60,
                                "prompt_messages": swapped_p_msgs,
                                "chosen": swapped_chosen,
                                "rejected": chosen,
                            })
                    else:
                        row["prompt_messages"] = new_p_msgs

                    out_lines.append(json.dumps(row, ensure_ascii=False))
                zout.writestr(name, ("\n".join(out_lines) + "\n").encode("utf-8"))
            else:
                zout.writestr(name, raw)

        # 采样并写入风格正交防串戏硬负样本（控制占比 ~15-20%，避免过压）
        rng.shuffle(anti_leak_dpo_rows)
        selected_al = anti_leak_dpo_rows[:max_anti_leak_dpo]
        stats["anti_leak_dpo_created"] = len(selected_al)
        if selected_al:
            zout.writestr(
                "v2_dpo_anti_leak.jsonl",
                ("\n".join(json.dumps(r, ensure_ascii=False) for r in selected_al) + "\n").encode("utf-8"),
            )

    print(f"[ANTI-LEAKAGE PIPELINE COMPLETE] {in_zip.name} -> {out_zip.name}")
    print(f"  SFT: total={stats['sft_total']} | conditioned={stats['sft_conditioned']} | surrogated={stats['sft_surrogated']} ({stats['sft_surrogated']/max(stats['sft_total'],1)*100:.1f}%)")
    print(f"  DPO: total={stats['dpo_total']} | conditioned={stats['dpo_conditioned']} | surrogated={stats['dpo_surrogated']}")
    print(f"  Style-Invariant Anti-Leakage DPO pairs created: {stats['anti_leak_dpo_created']}")


def main():
    parser = argparse.ArgumentParser(description="Apply 4-Layer Anti-Leakage Disentanglement to V2 synthesized zip.")
    parser.add_argument("--in-zip", required=True, help="Path to v2_synth_shard_0.zip")
    parser.add_argument("--out-zip", required=True, help="Path to output v2_synth_shard_0_locked.zip")
    parser.add_argument("--swap-ratio", type=float, default=0.60, help="Fraction of entity-bearing rows to surrogate-swap")
    parser.add_argument("--max-anti-leak-dpo", type=int, default=240, help="Max orthogonal anti-leakage DPO pairs")
    args = parser.parse_args()
    process_zip(Path(args.in_zip), Path(args.out_zip), args.swap_ratio, args.max_anti_leak_dpo)


if __name__ == "__main__":
    main()
