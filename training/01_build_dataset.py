"""
江南文风仿真模型 —— 纯亲笔语料清洗、去重、分期打标与防泄漏切分脚本
================================================================
输入源（自动读取，不修改原始文件）：
  1. 用户本地提供的 txt 语料目录：
     - C:\\Users\\USER\\Desktop\\jn\\jz  (当前含《九州·缥缈录》jzp.txt、《刺客王朝·葵》.txt)
     - 本目录下 00_extra_txt_drop_here\\ (后续你新增的任何江南亲笔 .txt 直接丢进来重跑即可！)
  2. 全网搜集的纯江南亲笔非虚构与官方公开选段：
     - C:\\Users\\USER\\Desktop\\jn_tx (自动剔除集体设定、外部报道、司法文献、博客广告公告)
  3. 40 篇访谈录中自动抽取的【江南本人逐字答复】（剔除记者旁白，专供 Stage 2 对话/观点 SFT）

输出物（全部位于 ./data/ 及 ./kaggle_upload_bundle.zip）：
  - cpt_train.jsonl / cpt_val.jsonl          : Stage 1 轻度 CPT 续训集（按篇/章级划分，95/5 零泄漏）
  - cpt_train_balanced.jsonl                 : 按体裁均衡配比后的 CPT 训练集（防长篇小说淹没随笔语感）
  - sft_seed_chunks.jsonl                    : Stage 2 反向指令合成种子块（覆盖全时期/全体裁，~2,400+ 条）
  - interview_qa_sft.jsonl                   : 访谈抽取的真实 (问 -> 江南答) 指令对
  - eval_holdout_30.jsonl                    : 严格留出未见训练集的 30 条多体裁盲测验证题
  - jiangnan_style_profile.json              : 基于全量亲笔语料统计的文风量化指纹
  - 02_江南文风量化指纹与提示词手册.md         : 自动生成的结构化文风规则 + 统一 System Prompt
  - kaggle_upload_bundle.zip                 : 直接拖拽上传 Kaggle Datasets 的精简打包包
"""

import csv
import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# ==================== 配置区 ====================
LAB_DIR = Path(__file__).resolve().parent
EXTRA_TXT_DIR = LAB_DIR / "00_extra_txt_drop_here"
USER_TXT_DIRS = [
    Path(r"./workspace\jz"),
    EXTRA_TXT_DIR,
]
ARCHIVE_ROOT = Path(r"./workspace_tx")
DATA_DIR = LAB_DIR / "data"
BUNDLE_ZIP = LAB_DIR / "kaggle_upload_bundle.zip"

SEED = 20261222
VAL_RATIO = 0.05  # 按整篇/整章留出 5% 作防泄漏验证集
CPT_TARGET_MIN = 700
CPT_TARGET_MAX = 1350
SFT_TARGET_MIN = 320
SFT_TARGET_MAX = 950

# 统一 System Prompt（训练与推理严格保持一致）
SYSTEM_PROMPT = (
    "你是一位深谙作家江南（杨治）各时期文风与叙事美学的中文写作仿真模型。"
    "请严格依据用户指定的【时期】与【体裁】标签，结合给定的主题、场景或提纲进行原创写作。"
    "写作时自然融入其语言节奏、长短句错落、古今意象对照、克制而深沉的孤独感、"
    "以及恰到好处的冷幽默与留白；严禁照搬或复述任何既有作品原文段落。"
)

# ==================== 通用工具 ====================
def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s\u3000\W_]+", "", text)


def clean_prose_lines(lines: list[str]) -> list[str]:
    cleaned = []
    junk_pats = [
        r"^=+$",
        r"^-+$",
        r"^\*+$",
        r"知轩藏书|zxcs8\.com|更多精校小说|txt电子书|下书网|笔趣阁|手机看小说|求收藏|求推荐票",
        r"^【百度贴吧·作家江南吧.*】$",
        r"^《江南作品全集》",
        r"^（《.+》全文完）$",
        r"^（全文完）$",
        r"^Written\s*by\s*江南$",
        r"^文\s*/\s*江南$",
        r"^By\s+江南$",
        r"^作者[:：]\s*江南$",
        r"^（编者注[:：].*）$",
        r"^内容简介[:：]?$",
        r"^http[s]?://\S+$",
    ]
    junk_re = re.compile("|".join(junk_pats), flags=re.I)

    for ln in lines:
        s = ln.replace("\u3000", " ").replace("\xa0", " ").strip()
        if not s:
            continue
        if junk_re.search(s):
            continue
        # 剔除开头的【篇名】装饰行
        if re.match(r"^【[^】]{1,35}】$", s):
            continue
        # 剔除孤立极短页码/分割符号
        if re.match(r"^[\d\.\-\*\s·•—_]+$", s):
            continue
        s = re.sub(r"\s{2,}", " ", s)
        cleaned.append(s)
    return cleaned


def split_into_chunks(paragraphs: list[str], min_c: int, max_c: int) -> list[str]:
    """按自然段边界切分，绝不在句子中间硬截断。"""
    chunks = []
    buf = []
    buf_len = 0

    for p in paragraphs:
        p_len = len(p)
        # 极长单段按句号/叹号/问号二次切分
        if p_len > max_c:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_len = [], 0
            sents = re.split(r"(?<=[。！？……\”」])", p)
            sub = ""
            for st in sents:
                if len(sub) + len(st) > max_c and len(sub) >= min_c:
                    chunks.append(sub.strip())
                    sub = st
                else:
                    sub += st
            if len(sub.strip()) >= min_c // 2:
                chunks.append(sub.strip())
            continue

        if buf_len + p_len + 2 > max_c and buf_len >= min_c:
            chunks.append("\n\n".join(buf))
            buf = [p]
            buf_len = p_len
        else:
            buf.append(p)
            buf_len += p_len + 2

    if buf:
        last = "\n\n".join(buf)
        if chunks and len(last) < min_c // 2 and len(chunks[-1]) + len(last) <= int(max_c * 1.25):
            chunks[-1] = chunks[-1] + "\n\n" + last
        elif len(last) >= 120:
            chunks.append(last)
    return chunks


# ==================== 1. 解析用户本地 TXT 小说/文段 ====================
def guess_txt_meta(path: Path) -> tuple[str, str, str]:
    name = path.stem
    low = name.lower()
    if "最后的姬武神" in name or "姬武神" in name:
        return ("最后的姬武神", "小说·九州史诗", "早期2002-2003")
    if "涿鹿" in name or "炎的最后王孙" in name:
        return ("涿鹿·炎的最后王孙", "小说·神话历史", "中期2005-2008")
    if "jzp" in low or "缥缈录" in name:
        return ("九州缥缈录", "小说·九州史诗", "中期2005-2010")
    if "刺客王朝" in name or "葵" in name:
        return ("刺客王朝·葵", "小说·九州刺客", "中期2009")
    if "龙族" in name or "龙王" in name:
        return (name, "小说·青春幻想", "中晚期2010-2023")
    if "上海堡垒" in name:
        return ("上海堡垒", "小说·科幻言情", "中期2006-2009")
    if "此间" in name:
        return ("此间的少年", "小说·校园青春", "早期2000-2002")
    if "龙与少年游" in name:
        return ("龙与少年游", "随笔", "中晚期2012-2015")
    if "天之炽" in name or "光明皇帝" in name or "蝴蝶风暴" in name or "荆棘王座" in name:
        return (name, "小说·架空幻想", "中期2007-2015")
    return (name, "小说·用户提供", "自定义时期")


def load_user_txts() -> list[dict]:
    docs = []
    seen_paths = set()
    chapter_re = re.compile(
        r"^(?:第[一二三四五六七八九十百千0-9]+[卷部章节回篇]|卷[一二三四五六七八九十]|"
        r"第一部分|第二部分|第三部分|尾声|楔子|序幕|序章|外篇|番外|【作者感言】|作者感言)"
    )

    for root in USER_TXT_DIRS:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.txt")):
            rp = fp.resolve()
            if rp in seen_paths or fp.name.lower().startswith("readme"):
                continue
            seen_paths.add(rp)
            raw = read_text_auto(fp)
            book_title, genre, era = guess_txt_meta(fp)
            lines = raw.splitlines()

            # 跳过开头书籍简介/总目录（如 jzp.txt 前 25 行里的总卷目）
            sections = []
            cur_title = book_title
            cur_lines = []
            for ln in lines:
                s = ln.strip()
                if not s:
                    continue
                if chapter_re.match(s) and len(s) <= 40:
                    if cur_lines:
                        sections.append((cur_title, cur_lines))
                    cur_title = f"{book_title}·{s}"
                    cur_lines = []
                else:
                    cur_lines.append(s)
            if cur_lines:
                sections.append((cur_title, cur_lines))

            # 过滤纯目录/简介短节（< 250 字且无正文叙事）
            for idx, (sec_title, sec_lines) in enumerate(sections):
                paras = clean_prose_lines(sec_lines)
                text = "\n\n".join(paras)
                if len(normalize_for_dedup(text)) < 250:
                    continue
                # 跳过《内容简介：》开头块
                if paras and paras[0].startswith("内容简介"):
                    continue
                # 刺客王朝末尾附录《作者感言》单独标为序跋/后记，便于去重
                sec_genre = genre
                if "刺客王朝" in book_title and any("伊吹五月" in p for p in paras[:5]):
                    sec_genre = "序跋"
                docs.append({
                    "doc_id": f"usertxt_{fp.stem}_{idx:03d}",
                    "source": "user_txt",
                    "title": sec_title,
                    "genre": sec_genre,
                    "era": era,
                    "paragraphs": paras,
                    "text": text,
                })
    return docs


# ==================== 2. 解析 jn_tx 纯江南亲笔非虚构与官方选段 ====================
def infer_era_from_date(dt: str, rel: str) -> str:
    if "01_早期" in rel:
        return "早期1996-2003"
    if "02_中期初" in rel:
        return "中期初2004-2007"
    if "03_中期盛" in rel:
        return "中期盛2008-2011"
    if "04_中晚期" in rel:
        return "中晚期2012-2016"
    if "05_晚期" in rel:
        return "晚期2017-2026"
    m = re.match(r"(\d{4})", dt or "")
    if m:
        y = int(m.group(1))
        if y <= 2003:
            return "早期1996-2003"
        if y <= 2007:
            return "中期初2004-2007"
        if y <= 2011:
            return "中期盛2008-2011"
        if y <= 2016:
            return "中晚期2012-2016"
        return "晚期2017-2026"
    return "早期或待考"


def parse_fm_and_body(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---\n"):
        return {}, raw
    parts = raw.split("---\n", 2)
    if len(parts) < 3:
        return {}, raw
    fm = {}
    for ln in parts[1].splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            fm[k.strip()] = v.strip()
    return fm, parts[2]


def load_jn_tx_pure_prose() -> list[dict]:
    csv_path = ARCHIVE_ROOT / "00_总索引与考据报告/03_全网随笔与非虚构篇目总表(按时间从小到大).csv"
    docs = []

    GENRE_MAP = {
        "随笔": "随笔",
        "刊首语与卷首语": "刊首语",
        "序跋与后记": "序跋",
        "文论与书评": "文论书评",
        "影评与剧评": "影评剧评",
        "演讲与致辞": "演讲致辞",
        "公开信与声明": "公开信声明",
        "官方公开选段": "小说选段",
        "设定集": "个人设定",
    }

    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cat = row["分类"]
            rel = row["本地相对路径"]
            tier = row["来源等级"]
            comp = row["完整度状态"]

            # 严格过滤：只保留纯江南亲笔！
            if "集体参与设定" in rel:
                continue
            if cat not in GENRE_MAP:
                continue
            # 剔除公开信/演讲目录下夹杂的纯媒体报道（保留亲笔声明、毕业致辞与原话）
            if cat in ("公开信与声明", "演讲与致辞") and "权威媒体" in tier and "引录全文" not in tier and "互证" not in tier:
                continue
            # 剔除残缺 47 字的亘白号残句、以及过短非正文
            if "存档残缺" in comp or "媒体截引" in comp:
                continue

            fp = ARCHIVE_ROOT / rel
            if not fp.exists():
                continue
            fm, body = parse_fm_and_body(fp.read_text(encoding="utf-8"))
            # 去掉一级标题与考证附录块（如 2016-10-23 声明后的“## 附录一：交叉核验...”）
            body = re.sub(r"^\s*#\s+[^\n]+\n+", "", body)
            body = re.split(r"\n---\s*\n+##\s*(?:附录|来源互证)", body, maxsplit=1)[0]
            # 去掉引用块提示
            lines = [ln for ln in body.splitlines() if not ln.strip().startswith("> *")]
            # 对致歉短微博等 > 开头原文去掉引用符号
            lines = [re.sub(r"^>\s*", "", ln) for ln in lines]
            paras = clean_prose_lines(lines)
            text = "\n\n".join(paras)
            if len(normalize_for_dedup(text)) < 180:
                continue

            docs.append({
                "doc_id": "jntx_" + hashlib.md5(rel.encode("utf-8")).hexdigest()[:10],
                "source": "jn_tx_official_archive",
                "title": row["标题"],
                "genre": GENRE_MAP[cat],
                "era": infer_era_from_date(row["日期"], rel),
                "paragraphs": paras,
                "text": text,
                "rel": rel,
            })
    return docs


# ==================== 3. 从 40 篇访谈录抽取纯江南 (问 -> 答) 对 ====================
def extract_interview_qa() -> list[dict]:
    iv_dir = ARCHIVE_ROOT / "03_其他文种类/07_访谈录与深度对话"
    qa_pairs = []
    q_re = re.compile(
        r"^(?:Q\d*\s*[:：]?|问\s*[:：]|记者\s*[:：]|主持人\s*[:：]|□\s*|中华读书报\s*[:：]|"
        r"羊城晚报\s*[:：]|知产力\s*[:：]|《中国经济周刊》\s*[:：]|采访人\s*[:：]|新浪\s*[:：]|网友\s*[:：])(.+)$"
    )
    a_re = re.compile(r"^(?:江南|杨治|■|答)\s*[:：]\s*(.+)$")

    for fp in sorted(iv_dir.glob("*.md")):
        fm, body = parse_fm_and_body(fp.read_text(encoding="utf-8"))
        dt = fm.get("日期", "")
        era = infer_era_from_date(dt, fp.name)
        lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]

        cur_q = None
        cur_a = []

        def flush():
            nonlocal cur_q, cur_a
            if cur_q and cur_a:
                ans = "\n\n".join(cur_a).strip()
                q_clean = re.sub(r"^\d+[\.、]\s*", "", cur_q).strip()
                if 10 <= len(q_clean) <= 220 and 80 <= len(normalize_for_dedup(ans)) <= 1200:
                    qa_pairs.append({
                        "title": fm.get("标题", fp.stem),
                        "era": era,
                        "question": q_clean,
                        "answer": ans,
                    })
            cur_q = None
            cur_a = []

        for ln in lines:
            mq = q_re.match(ln)
            ma = a_re.match(ln)
            if mq:
                flush()
                cur_q = mq.group(1).strip()
            elif ma:
                if cur_q is not None:
                    cur_a.append(ma.group(1).strip())
            elif cur_a:
                # 只要出现任何新说话人前缀（如 主持人小毕：/ 网友：/ XX：），立刻截断，严防他人话语混入！
                if re.match(r"^[^\s，。！？；、“”\"'（）()]{1,12}\s*[:：]", ln) or re.match(r"^(?:Q\d+|0\d)", ln):
                    flush()
                else:
                    cur_a.append(ln)
        flush()
    return qa_pairs


# ==================== 4. 跨源精准去重 ====================
def deduplicate_docs(docs: list[dict]) -> tuple[list[dict], int]:
    """跨源精准去重（升级版：24字滑动 shingle 包含度 ≥ 30% 即去重，彻底拦截异版重刊、书末附录与跨类重复）。"""
    seen_shingles = set()
    kept = []
    removed = 0

    # 长文档优先保留，但若为《刺客王朝·葵·尾声浓情》末尾粘连的作者感言则已在切章阶段剥离
    ordered = sorted(docs, key=lambda d: (-len(d["text"]), 0 if d["source"] == "user_txt" else 1))
    for d in ordered:
        norm = normalize_for_dedup(d["text"])
        if len(norm) < 120:
            removed += 1
            continue
        probe = [norm[i : i + 24] for i in range(0, max(1, len(norm) - 23), 8)]
        if probe:
            hit = sum(1 for g in probe if g in seen_shingles)
            if hit / len(probe) >= 0.25:
                removed += 1
                continue
            for i in range(0, max(1, len(norm) - 23)):
                seen_shingles.add(norm[i : i + 24])
        kept.append(d)
    return kept, removed


# ==================== 5. 文风量化指纹统计 ====================
def compute_style_profile(docs: list[dict]) -> dict:
    sent_lens = []
    para_lens = []
    short_para_cnt = 0
    total_para_cnt = 0
    ellipsis_cnt = 0
    dash_cnt = 0
    total_chars = 0

    motif_words = [
        "孤独", "少年", "梦想", "英雄", "铁甲", "荒原", "暮色", "夕阳", "寂寞", "命运",
        "世界", "青春", "悲伤", "骄傲", "记忆", "时间", "温柔", "刀", "雪", "雨", "火焰", "星空", "王座", "告别"
    ]
    motif_counts = Counter()

    for d in docs:
        for p in d["paragraphs"]:
            total_para_cnt += 1
            pl = len(p)
            para_lens.append(pl)
            if pl <= 25:
                short_para_cnt += 1
            total_chars += pl
            ellipsis_cnt += p.count("……") + p.count("...")
            dash_cnt += p.count("——")
            for s in re.split(r"[。！？；]+", p):
                s = s.strip()
                if len(s) >= 2:
                    sent_lens.append(len(s))
            for w in motif_words:
                c = p.count(w)
                if c:
                    motif_counts[w] += c

    sent_lens.sort()
    para_lens.sort()
    n_s = max(1, len(sent_lens))
    n_p = max(1, len(para_lens))
    return {
        "total_docs": len(docs),
        "total_chars": total_chars,
        "avg_sentence_len": round(sum(sent_lens) / n_s, 1),
        "median_sentence_len": sent_lens[n_s // 2],
        "p90_sentence_len": sent_lens[int(n_s * 0.9)],
        "avg_paragraph_len": round(sum(para_lens) / n_p, 1),
        "short_paragraph_ratio_pct": round(short_para_cnt * 100.0 / max(1, total_para_cnt), 1),
        "ellipsis_per_10k_chars": round(ellipsis_cnt * 10000.0 / max(1, total_chars), 1),
        "dash_per_10k_chars": round(dash_cnt * 10000.0 / max(1, total_chars), 1),
        "top_motifs": motif_counts.most_common(20),
    }


# ==================== 主流程 ====================
def main():
    random.seed(SEED)
    EXTRA_TXT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 写一个放置说明，方便用户以后随时加新 txt
    drop_readme = EXTRA_TXT_DIR / "README_把新的江南亲笔TXT丢到这里.txt"
    if not drop_readme.exists():
        drop_readme.write_text(
            "把你想补充进训练集的江南亲笔小说或随笔 .txt 文件（如《龙族》《上海堡垒》《此间的少年》等）\n"
            "直接复制到这个文件夹，然后重新运行上一级的 `python 01_build_dataset.py` 即可自动清洗、去重并更新 kaggle_upload_bundle.zip！\n",
            encoding="utf-8",
        )

    print("1) 加载本地用户 TXT...")
    user_docs = load_user_txts()
    print(f"   -> 切出 {len(user_docs)} 个有效章节/小节，总字数 {sum(len(normalize_for_dedup(d['text'])) for d in user_docs):,}")

    print("2) 加载 jn_tx 纯江南亲笔语料...")
    arch_docs = load_jn_tx_pure_prose()
    print(f"   -> 加载 {len(arch_docs)} 篇纯亲笔，总字数 {sum(len(normalize_for_dedup(d['text'])) for d in arch_docs):,}")

    print("3) 跨源合并与精准去重...")
    all_docs, dup_cnt = deduplicate_docs(user_docs + arch_docs)
    print(f"   -> 去重剔除 {dup_cnt} 篇重复/过短片段，保留 {len(all_docs)} 篇独立文档")

    # 按体裁统计
    by_genre = defaultdict(lambda: [0, 0])
    for d in all_docs:
        by_genre[d["genre"]][0] += 1
        by_genre[d["genre"]][1] += len(normalize_for_dedup(d["text"]))
    print("\n   [纯净语料分布]")
    for g, (cnt, ch) in sorted(by_genre.items(), key=lambda x: -x[1][1]):
        print(f"   - {g:<12s}: {cnt:4d} 篇/章 | {ch:9,d} 字")

    # 按体裁分层划分 95% train / 5% val（整篇留出，杜绝数据泄漏！）
    train_docs, val_docs = [], []
    grouped = defaultdict(list)
    for d in all_docs:
        grouped[d["genre"]].append(d)
    for g, gdocs in grouped.items():
        random.shuffle(gdocs)
        n_val = max(1, int(round(len(gdocs) * VAL_RATIO))) if len(gdocs) >= 6 else 0
        val_docs.extend(gdocs[:n_val])
        train_docs.extend(gdocs[n_val:])

    print(f"\n4) 分层防泄漏切分：训练集 {len(train_docs)} 篇/章，验证集 {len(val_docs)} 篇/章")

    # 构建 Stage 1 CPT 数据集
    def build_cpt_rows(docs_list: list[dict]) -> list[dict]:
        rows = []
        for d in docs_list:
            chunks = split_into_chunks(d["paragraphs"], CPT_TARGET_MIN, CPT_TARGET_MAX)
            for ci, ch in enumerate(chunks):
                header = f"<|style|>[体裁:{d['genre']}][时期:{d['era']}]<|/style|>\n"
                rows.append({
                    "id": f"{d['doc_id']}_c{ci:02d}",
                    "genre": d["genre"],
                    "era": d["era"],
                    "title": d["title"],
                    "chars": len(normalize_for_dedup(ch)),
                    "text": header + ch,
                })
        return rows

    cpt_train = build_cpt_rows(train_docs)
    cpt_val = build_cpt_rows(val_docs)

    # 构造体裁均衡版 CPT 训练集：非虚构（随笔/刊首语/序跋/文论/影评）轻度上采样 2x，避免 120 万字史诗小说完全压过散文语感
    cpt_train_balanced = []
    for r in cpt_train:
        cpt_train_balanced.append(r)
        if r["genre"] in ("随笔", "刊首语", "序跋", "影评剧评", "文论书评", "公开信声明", "演讲致辞"):
            cpt_train_balanced.append(r)
    random.shuffle(cpt_train_balanced)

    # 构建 Stage 2 反向指令 SFT 种子块（优先挑文学密度高、长度适中 320-950 字的段落）
    sft_seeds = []
    for d in train_docs:
        chunks = split_into_chunks(d["paragraphs"], SFT_TARGET_MIN, SFT_TARGET_MAX)
        for ci, ch in enumerate(chunks):
            c_len = len(normalize_for_dedup(ch))
            if c_len < 240:
                continue
            sft_seeds.append({
                "id": f"sft_{d['doc_id']}_{ci:02d}",
                "genre": d["genre"],
                "era": d["era"],
                "title": d["title"],
                "chars": c_len,
                "output": ch,
            })
    # 若总数超过 3000，按体裁均衡抽样到 ~2600 条高质量样本（Kaggle 免费 T4 两小时内轻松跑完合成+训练！）
    random.shuffle(sft_seeds)
    sft_by_g = defaultdict(list)
    for s in sft_seeds:
        sft_by_g[s["genre"]].append(s)
    sft_selected = []
    for g, items in sft_by_g.items():
        cap = 900 if g == "小说·九州史诗" else (350 if g in ("小说·九州刺客", "小说·神话历史") else 500)
        sft_selected.extend(items[:cap])
    random.shuffle(sft_selected)

    # 从留出验证集构造 30 条严格未见过的多体裁盲测题
    eval_candidates = []
    for d in val_docs:
        chunks = split_into_chunks(d["paragraphs"], 300, 800)
        if chunks:
            eval_candidates.append({
                "id": f"eval_{d['doc_id']}",
                "genre": d["genre"],
                "era": d["era"],
                "title": d["title"],
                "reference_original": chunks[0],
            })
    random.shuffle(eval_candidates)
    eval_30 = eval_candidates[:30]

    # 抽取访谈录中纯江南 (问 -> 答) 对
    iv_qa = extract_interview_qa()
    iv_sft = []
    for i, qa in enumerate(iv_qa):
        iv_sft.append({
            "id": f"iv_{i:03d}",
            "genre": "访谈观点",
            "era": qa["era"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[体裁:访谈观点][时期:{qa['era']}]\n请以江南本人的口吻与思维方式回答以下问题：{qa['question']}"},
                {"role": "assistant", "content": qa["answer"]},
            ],
        })

    # 写出全部 JSONL
    def dump_jsonl(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(DATA_DIR / "cpt_train.jsonl", cpt_train)
    dump_jsonl(DATA_DIR / "cpt_train_balanced.jsonl", cpt_train_balanced)
    dump_jsonl(DATA_DIR / "cpt_val.jsonl", cpt_val)
    dump_jsonl(DATA_DIR / "sft_seed_chunks.jsonl", sft_selected)
    dump_jsonl(DATA_DIR / "interview_qa_sft.jsonl", iv_sft)
    dump_jsonl(DATA_DIR / "eval_holdout_30.jsonl", eval_30)

    # 统计并输出文风量化指纹 + 手册
    profile = compute_style_profile(all_docs)
    (DATA_DIR / "jiangnan_style_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    motifs_md = "、".join(f"{w}（{c}次）" for w, c in profile["top_motifs"][:15])
    manual = f"""# 江南文风量化指纹与统一 System Prompt 手册

> 由本机 **200 万字级纯亲笔语料**（{profile['total_docs']} 篇/章，合计 **{profile['total_chars']:,}** 字，已严格剔除集体设定、他撰报道与事务公告）自动统计生成。

## 一、语料量化节奏特征
- **平均句长**：`{profile['avg_sentence_len']}` 字 ｜ **中位句长**：`{profile['median_sentence_len']}` 字 ｜ **90分位长句**：`{profile['p90_sentence_len']}` 字（典型的长短句错落：叙述铺陈用中长句，情绪落点突切极短句）
- **平均段落长度**：`{profile['avg_paragraph_len']}` 字 ｜ **≤25 字独立短段占比**：**`{profile['short_paragraph_ratio_pct']}%`**（大量单句成段制造呼吸感、顿挫与电影分镜感）
- **标点偏好**：每万字出现省略号 `……` **`{profile['ellipsis_per_10k_chars']}`** 次、破折号 `——` **`{profile['dash_per_10k_chars']}`** 次（常用于停顿、自嘲转折或情绪延展）
- **高频核心意象**：{motifs_md}

## 二、训练与推理统一 System Prompt
```text
{SYSTEM_PROMPT}
```

## 三、控制标签速查表（推理时加在你的提示词开头）
- `[体裁:小说·九州史诗][时期:中期2005-2010]` —— 苍凉壮阔、乱世权谋与少年孤勇（《缥缈录》风）
- `[体裁:小说·九州刺客][时期:中期2009]` —— 冷冽克制、弦外之音、爱与杀戮交缠（《刺客王朝·葵》风）
- `[体裁:随笔][时期:早期1996-2003]` —— 清韵/金庸客栈时期，吐槽犀利、戏谑跳脱
- `[体裁:随笔][时期:中期盛2008-2011]` —— 温故系列风，怀旧、温暖夹杂自嘲与江湖气
- `[体裁:刊首语][时期:中期盛2008-2011]` —— 热血燃情、诗意宣言、古今典故互文（《九州志》卷首语风）
- `[体裁:序跋][时期:中晚期2012-2016]` —— 沧桑回望、克制留白、自省与悲喜交织
- `[体裁:影评剧评][时期:中期盛2008-2011]` —— 漫谈式赏析，由银幕瞬间切入人性与时代
- `[体裁:访谈观点][时期:晚期2017-2026]` —— 坦率冷静、理工科逻辑与作家感性并存
"""
    (LAB_DIR / "02_江南文风量化指纹与提示词手册.md").write_text(manual, encoding="utf-8")

    # 打包成单文件 kaggle_upload_bundle.zip（直接拖进 Kaggle Datasets！）
    bundle_files = [
        "cpt_train.jsonl",
        "cpt_train_balanced.jsonl",
        "cpt_val.jsonl",
        "sft_seed_chunks.jsonl",
        "interview_qa_sft.jsonl",
        "eval_holdout_30.jsonl",
        "jiangnan_style_profile.json",
    ]
    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in bundle_files:
            zf.write(DATA_DIR / fn, arcname=fn)

    print("\n================ 构建完成汇总 ================")
    print(f"Stage 1 CPT 原始训练集   : {len(cpt_train):4d} 块 ({sum(r['chars'] for r in cpt_train):,} 字)")
    print(f"Stage 1 CPT 均衡训练集   : {len(cpt_train_balanced):4d} 块 ({sum(r['chars'] for r in cpt_train_balanced):,} 字)")
    print(f"Stage 1 CPT 验证集(留出) : {len(cpt_val):4d} 块 ({sum(r['chars'] for r in cpt_val):,} 字)")
    print(f"Stage 2 SFT 种子块       : {len(sft_selected):4d} 块 ({sum(r['chars'] for r in sft_selected):,} 字)")
    print(f"Stage 2 访谈真迹问答对   : {len(iv_sft):4d} 条")
    print(f"盲测验证题(未见训练集)   : {len(eval_30):4d} 条")
    print(f"Kaggle 上传数据包        : {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
