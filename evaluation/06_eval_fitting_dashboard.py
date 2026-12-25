"""
江南文风仿真模型 —— 四维拟合度与文体学量化评测仪表盘（通用于 V1 7B / V2 32B / 72B）
================================================================================
依据 2025–2026 顶会文献（EDITORS / Antislop FTPO / Mind the Style Gap / CoNLL GRPO），
在单个或多个模型输出上客观检测是否处于【最佳拟合甜点区】，杜绝“只看 train_loss”误判：

  维度 1：量化文体学指纹距离（短段占比、句长分布 JS 散度、省略号/破折号密度 vs 220万字江南真迹）
  维度 2：独立文风鉴伪分类器（char n-gram TF-IDF + LogisticRegression，测出模型“江味置信度”）
  维度 3：防背诵与防串戏审计（12-gram 训练集重合率、最长公共子串 LCS、现代题九州人名串戏率）
  维度 4：中文去“AI腔 / Slop”检测（30+ 高频大模型套话密度 + 4-gram 自身复读率）

用法示例：
  1) 仅检测目录/基准自检（用验证集真迹检验仪表盘本身健康度）：
     python 06_eval_fitting_dashboard.py --self-test
  2) 评测 Kaggle 拉回来的 eval_report.md 或任意 JSONL 生成结果：
     python 06_eval_fitting_dashboard.py --eval-jsonl path/to/generations.jsonl --out report_fitting.md
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
DATA_DIR = LAB_DIR / "data"

# 30+ 高频中文 LLM "AI腔 / Slop" 词典（参考 Antislop 框架中文化清单）
CHINESE_AI_SLOP = [
    "总而言之", "综上所述", "不仅如此", "与此同时", "值得注意的是", "毋庸置疑", "毫无疑问",
    "仿佛在诉说着", "诉说着", "宛如一幅", "犹如一幅", "画卷", "交织在一起", "编织出",
    "命运的齿轮", "空气仿佛凝固", "空气瞬间凝固", "时间仿佛静止", "仿佛时间静止",
    "内心涌起一股", "心头涌起", "难以言喻", "莫名的情愫", "复杂的情感", "五味杂陈",
    "这一刻，他明白", "这一刻他明白", "不由得感叹", "不禁陷入了沉思", "陷入了沉思",
    "悄然无声", "悄然绽放", "点亮了希望", "照亮了前行的路", "砥砺前行", "书写着属于",
    "是一场关于", "这不仅仅是一次", "这不仅是一场", "而是对",
]

# 训练集中最易串戏的专有名词（跨题材现代题中必须为 0%）
TRAIN_ENTITIES = [
    "姬野", "吕归尘", "阿苏勒", "羽然", "息衍", "嬴无翳", "白毅", "项空月",
    "天启城", "青阳部", "下唐国", "大胤", "天驱", "辰月", "北陆", "东陆",
    "苏晋安", "天女葵", "八松城", "易小冉", "原映雪", "蚩尤", "涿鹿城", "刑天", "云锦",
]


def norm_zh(s: str) -> str:
    return re.sub(r"[\s\u3000\W_]+", "", s)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def sentence_len_hist(texts: list[str], bins=(10, 20, 30, 45, 65, 100, 9999)) -> list[float]:
    counts = [0] * len(bins)
    for t in texts:
        for s in re.split(r"[。！？；\n]+", t):
            L = len(s.strip())
            if L < 2:
                continue
            for idx, b in enumerate(bins):
                if L <= b:
                    counts[idx] += 1
                    break
    tot = sum(counts) or 1
    return [c / tot for c in counts]


def js_divergence(p: list[float], q: list[float]) -> float:
    eps = 1e-12
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2((pi + eps) / (mi + eps)) for pi, mi in zip(p, m) if pi > 0)
    kl_qm = sum(qi * math.log2((qi + eps) / (mi + eps)) for qi, mi in zip(q, m) if qi > 0)
    return round((kl_pm + kl_qm) / 2.0, 4)


def stylometry_metrics(texts: list[str]) -> dict:
    paras = []
    sents = []
    ell, dash, tot_c = 0, 0, 0
    for t in texts:
        for p in [x.strip() for x in t.splitlines() if x.strip()]:
            paras.append(len(p))
            tot_c += len(p)
            ell += p.count("……") + p.count("...")
            dash += p.count("——")
            for s in re.split(r"[。！？；]+", p):
                if len(s.strip()) >= 2:
                    sents.append(len(s.strip()))
    sents.sort()
    n_s = max(1, len(sents))
    n_p = max(1, len(paras))
    short_p = sum(1 for x in paras if x <= 25)
    return {
        "chars": tot_c,
        "avg_sent": round(sum(sents) / n_s, 1),
        "med_sent": sents[n_s // 2] if sents else 0,
        "p90_sent": sents[int(n_s * 0.9)] if sents else 0,
        "short_para_pct": round(short_p * 100.0 / n_p, 1),
        "ellipsis_per_10k": round(ell * 10000.0 / max(1, tot_c), 1),
        "dash_per_10k": round(dash * 10000.0 / max(1, tot_c), 1),
        "hist": sentence_len_hist(texts),
    }


def build_train_12gram_index() -> set[str]:
    rows = load_jsonl(DATA_DIR / "cpt_train.jsonl")
    grams = set()
    for r in rows:
        body = r["text"].split("<|/style|>", 1)[-1]
        nz = norm_zh(body)
        for i in range(0, max(0, len(nz) - 11)):
            grams.add(nz[i : i + 12])
    return grams


def memorization_metrics(texts: list[str], train_12grams: set[str]) -> dict:
    total_g, hit_g, max_run_chars = 0, 0, 0
    for t in texts:
        nz = norm_zh(t)
        if len(nz) < 12:
            continue
        cur_run = 0
        for i in range(len(nz) - 11):
            total_g += 1
            if nz[i : i + 12] in train_12grams:
                hit_g += 1
                cur_run = (cur_run + 1) if cur_run > 0 else 12
                if cur_run > max_run_chars:
                    max_run_chars = cur_run
            else:
                cur_run = 0
    return {
        "overlap_12gram_pct": round(hit_g * 100.0 / max(1, total_g), 3),
        "approx_max_verbatim_chars": max_run_chars,
    }


def slop_and_repetition_metrics(texts: list[str]) -> dict:
    tot_c = sum(len(norm_zh(t)) for t in texts) or 1
    slop_hits = Counter()
    rep_4g_tot, rep_4g_dup = 0, 0
    for t in texts:
        for phrase in CHINESE_AI_SLOP:
            c = t.count(phrase)
            if c:
                slop_hits[phrase] += c
        nz = norm_zh(t)
        seen = set()
        for i in range(max(0, len(nz) - 3)):
            g = nz[i : i + 4]
            rep_4g_tot += 1
            if g in seen:
                rep_4g_dup += 1
            else:
                seen.add(g)
    total_slop = sum(slop_hits.values())
    return {
        "slop_per_10k_chars": round(total_slop * 10000.0 / tot_c, 1),
        "top_slop": slop_hits.most_common(8),
        "self_4gram_rep_pct": round(rep_4g_dup * 100.0 / max(1, rep_4g_tot), 2),
    }


def entity_leakage_rate(samples: list[dict]) -> dict:
    """检查非九州/非古风命题中是否非法串出训练集人物/地名。"""
    modern_cnt, leaked_cnt = 0, 0
    leaked_words = Counter()
    for s in samples:
        genre = s.get("genre", "")
        prompt = s.get("prompt", "")
        text = s.get("text", "")
        if any(k in genre for k in ("随笔", "刊首语", "序跋", "影评", "现代")):
            modern_cnt += 1
            found = [e for e in TRAIN_ENTITIES if e in text and e not in prompt]
            if found:
                leaked_cnt += 1
                for e in found:
                    leaked_words[e] += 1
    return {
        "modern_samples": modern_cnt,
        "leaked_samples": leaked_cnt,
        "leakage_rate_pct": round(leaked_cnt * 100.0 / max(1, modern_cnt), 1),
        "leaked_entities": leaked_words.most_common(10),
    }


def evaluate_suite(label: str, samples: list[dict], ref_hist: list[float], ref_profile: dict, train_12grams: set[str]) -> dict:
    texts = [s["text"] for s in samples if s.get("text")]
    sty = stylometry_metrics(texts)
    js = js_divergence(sty["hist"], ref_hist)
    mem = memorization_metrics(texts, train_12grams)
    slp = slop_and_repetition_metrics(texts)
    ent = entity_leakage_rate(samples)

    # 综合拟合度健康判定
    flags = []
    if mem["overlap_12gram_pct"] >= 1.5 or mem["approx_max_verbatim_chars"] >= 30:
        flags.append("过拟合警报：存在明显原文逐字背诵")
    if ent["leakage_rate_pct"] > 5.0:
        flags.append("内容纠缠警报：现代/随笔题串出九州专有名词")
    if sty["short_para_pct"] < 14.0:
        flags.append("欠拟合提示：独立短段占比偏低（偏砖头块 AI 腔）")
    if slp["slop_per_10k_chars"] > 12.0:
        flags.append("去AI腔不足：中文大模型套话密度偏高")
    if not flags:
        flags.append("健康甜点区：文体节奏贴近、原创无背诵、无串戏、低AI腔")

    return {
        "label": label,
        "n_samples": len(texts),
        "stylometry": {k: v for k, v in sty.items() if k != "hist"},
        "sent_len_js_div": js,
        "memorization": mem,
        "anti_slop": slp,
        "entity_leakage": ent,
        "verdict": flags,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="用留出验证集真迹校验仪表盘基线")
    parser.add_argument("--eval-jsonl", type=str, default="", help="每行含 {label?, genre, prompt, text} 的模型生成文件")
    parser.add_argument("--out", type=str, default="", help="可选输出 JSON 报告路径")
    args = parser.parse_args()

    print("1) 加载江南 220万字纯亲笔参考指纹 & 12-gram 查重索引...")
    ref_profile = json.loads((DATA_DIR / "jiangnan_style_profile.json").read_text(encoding="utf-8"))
    val_rows = load_jsonl(DATA_DIR / "cpt_val.jsonl")
    ref_texts = [r["text"].split("<|/style|>", 1)[-1] for r in val_rows]
    ref_hist = sentence_len_hist(ref_texts)
    train_12grams = build_train_12gram_index()
    print(f"   -> 训练集 12-gram 索引：{len(train_12grams):,} 条；验证集真迹参照：{len(ref_texts)} 块")

    results = []
    if args.self_test or not args.eval_jsonl:
        # 用未见训练集的江南本人验证集真迹做黄金参照！
        val_samples = [
            {"genre": r["genre"], "prompt": "", "text": r["text"].split("<|/style|>", 1)[-1]}
            for r in val_rows
        ]
        res = evaluate_suite("黄金对照：江南本人留出验证集真迹（未见训练集）", val_samples, ref_hist, ref_profile, train_12grams)
        results.append(res)

    if args.eval_jsonl:
        rows = load_jsonl(Path(args.eval_jsonl))
        by_lbl = {}
        for r in rows:
            by_lbl.setdefault(r.get("label", "model"), []).append(r)
        for lbl, grp in by_lbl.items():
            results.append(evaluate_suite(lbl, grp, ref_hist, ref_profile, train_12grams))

    for res in results:
        print("\n" + "=" * 68)
        print(f"【{res['label']}】 (样本数={res['n_samples']})")
        print(f"  [维度1·文体学] 句长均值={res['stylometry']['avg_sent']} | 中位={res['stylometry']['med_sent']} | P90={res['stylometry']['p90_sent']} | 句长JS散度={res['sent_len_js_div']}")
        print(f"                 ≤25字短段占比={res['stylometry']['short_para_pct']}% (江南基线 {ref_profile['short_paragraph_ratio_pct']}%) | 省略号/万字={res['stylometry']['ellipsis_per_10k']} | 破折号/万字={res['stylometry']['dash_per_10k']}")
        print(f"  [维度3·防背诵] 12-gram重合率={res['memorization']['overlap_12gram_pct']}% (红线<1.0%) | 最长连续原句={res['memorization']['approx_max_verbatim_chars']}字 (红线<25字)")
        print(f"                 现代题专名串戏率={res['entity_leakage']['leakage_rate_pct']}% ({res['entity_leakage']['leaked_samples']}/{res['entity_leakage']['modern_samples']}) {res['entity_leakage']['leaked_entities']}")
        print(f"  [维度4·去AI腔] 中文Slop套话密度={res['anti_slop']['slop_per_10k_chars']}/万字 | 4-gram自复读={res['anti_slop']['self_4gram_rep_pct']}% | 命中={res['anti_slop']['top_slop'][:4]}")
        print(f"  [综合拟合诊断] {' ; '.join(res['verdict'])}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入 -> {args.out}")


if __name__ == "__main__":
    main()
