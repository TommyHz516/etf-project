#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pathlib, subprocess, shutil, tempfile, json, os, re
from concurrent.futures import ProcessPoolExecutor, as_completed

# ========== 基本配置 ==========
ROOT = pathlib.Path(__file__).resolve().parent
COMMONCACHE = pathlib.Path('/dfs/dataset/414-1715069392069/data/LargeCache')
TEMPLATE_DIR = ROOT
OPERATORS_FILE = 'operators_largecache_t1.txt'
VALID_JSON = ROOT / 'valid_factors_t1.json'
PROCESSED_FILE = ROOT / 'processed_t1.txt'

MAX_WORKERS = 32
FORCE_RERUN = True  # True=完全不跳过，False=恢复跑

# ========== 工具函数 ==========
_backup_done = False

def backup_once(path: pathlib.Path):
    """首次写回前做一次备份（非原子写也留个保险）"""
    global _backup_done
    if not _backup_done and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + '.bak'))
        print(f"📦 已备份旧文件 -> {path.with_suffix(path.suffix + '.bak')}")
        _backup_done = True


def load_operators():
    p = ROOT / OPERATORS_FILE
    if not p.exists():
        print(f"❌ 找不到 {OPERATORS_FILE}")
        return []
    ops = [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    print(f"📄 加载 {len(ops)} 条公式")
    return ops


def load_valid_store():
    """启动时读取旧 valid，返回 (list, set(formula))"""
    lst, s = [], set()
    if VALID_JSON.exists():
        try:
            data = json.loads(VALID_JSON.read_text())
            if isinstance(data, list):
                lst = data
                s = {r.get('formula') for r in lst if isinstance(r, dict) and r.get('formula')}
                print(f"📚 读取旧 valid: {len(lst)} 条")
        except Exception as e:
            print(f"⚠️ 读取旧 valid 失败: {e}")
    return lst, s


def load_skip_set(known_valid):
    if FORCE_RERUN:
        print("🔥 FORCE_RERUN=True: skip-set 强制清空")
        return set()

    skip = set(known_valid)
    if PROCESSED_FILE.exists():
        for ln in PROCESSED_FILE.read_text().splitlines():
            ln = ln.strip()
            if ln:
                skip.add(ln)
    print(f"📦 跳过集合: {len(skip)} 条")
    return skip


def pick_resume_formula(formulas):
    """
    继续起点优先级：
    1) valid_factors_5min.json 的最后一条；
    2) processed_os.txt 的最后一条（且存在于 operators）；
    3) operators 第一条。
    """
    if VALID_JSON.exists():
        try:
            data = json.loads(VALID_JSON.read_text())
            if isinstance(data, list) and data:
                last = data[-1].get('formula')
                if last in formulas:
                    return last
        except:
            pass

    if PROCESSED_FILE.exists():
        lines = [ln.strip() for ln in PROCESSED_FILE.read_text().splitlines() if ln.strip()]
        if lines:
            lastp = lines[-1]
            if lastp in formulas:
                return lastp

    return formulas[0]


def update_valid_if_new(result, valid_list, known_set):
    """
    仅当出现“新合格”时，把结果**追加到 JSON 末尾**（保持历史顺序）。
    不做重排；如已存在则不重复写入。非原子写。
    """
    print("[MAIN] update_valid_if_new called:", result.get("meets_criteria"), result.get("sr"), result.get("ret"))

    if not result or not result.get('meets_criteria'):
        return False

    fml = result.get('formula')
    if not fml:
        return False

    # 读取磁盘旧值（保持顺序）
    disk_list = []
    if VALID_JSON.exists():
        try:
            d = json.loads(VALID_JSON.read_text())
            if isinstance(d, list):
                disk_list = d
        except:
            pass

    existing = {r.get('formula') for r in disk_list if isinstance(r, dict)}
    if fml in existing or fml in known_set:
        return False  # 已存在就不重复

    # 末尾追加
    disk_list.append(result)

    # 首次写之前做备份，然后覆盖写入
    try:
        backup_once(VALID_JSON)
    except Exception as e:
        print(f"⚠️ backup_once 失败（忽略）: {e}")

    try:
        with open(VALID_JSON, 'w', encoding='utf-8') as f:
            json.dump(disk_list, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"❌ 写入 {VALID_JSON} 失败: {e}")
        return False

    # 同步更新内存状态
    valid_list.append(result)
    known_set.add(fml)

    print(f"✅ 新增合格（已**追加到末尾**）：{fml}（当前总 {len(disk_list)} 条）")
    return True


# ========== 日志解析 ==========
import re

def extract_pnl_from_log(content: str):
    """
    从整份 run.log 里独立提取两类信息：

    1) PNL Table / Partial 末尾统计行：
       - sr
       - ret
       - date_range

    2) Profit Analysis 行：
       - annual_ret
       - long_side_ret
       - short_side_ret

    注意：
    - Profit Analysis 不一定在最后
    - PNL Table 通常在最后
    - 两者要分开扫描整个日志
    """

    lines = content.splitlines()

    # =========================
    # 1) 提取 Profit Analysis（从后往前找最后一条）
    # =========================
    annual_ret = None
    long_side_ret = None
    short_side_ret = None
    profit_line = None

    for line in reversed(lines):
        low = line.lower()
        if (
            "profit analysis" in low
            and "average annual returns" in low
            and "long side returns" in low
            and "short side returns" in low
        ):
            profit_line = line.strip()
            break

    if profit_line is not None:
        m_annual = re.search(
            r"average annual returns\s*=\s*([-+]?\d*\.\d+)%",
            profit_line,
            flags=re.IGNORECASE,
        )
        m_long = re.search(
            r"long side returns\s*=\s*([-+]?\d*\.\d+)%",
            profit_line,
            flags=re.IGNORECASE,
        )
        m_short = re.search(
            r"short side returns\s*=\s*([-+]?\d*\.\d+)%",
            profit_line,
            flags=re.IGNORECASE,
        )

        if m_annual:
            annual_ret = float(m_annual.group(1))
        if m_long:
            long_side_ret = float(m_long.group(1))
        if m_short:
            short_side_ret = float(m_short.group(1))

    # =========================
    # 2) 提取 PNL Table / Partial 的最后一条统计行
    # =========================
    sr = None
    ret = None
    date_range = None

    for line in reversed(lines):
        clean = line.replace("|", " ")
        p = clean.strip().split()

        # 粗略格式：
        # 20240102 20241231 10.0 -10.0 0.29 121.29 0.045 5.52 ...
        if len(p) >= 7 and p[0].isdigit() and len(p[0]) == 8 and p[1].isdigit():
            try:
                ret = float(p[4]) / 100.0
                sr = float(p[6])
                date_range = f"{p[0]}->{p[1]}"
                break
            except Exception:
                continue

    # =========================
    # 3) 没拿到 PNL 主指标就返回 None
    # =========================
    if sr is None or ret is None:
        return None

    # 先别用 long/short 做筛选，先确保能跑通
    meets_criteria = (
        sr is not None and
        ret is not None and
        abs(sr) > 1 and
        abs(ret) > 0.1
    )

    return {
        "sr": sr,
        "ret": ret,
        "annual_ret": annual_ret,
        "long_side_ret": long_side_ret,
        "short_side_ret": short_side_ret,
        "meets_criteria": meets_criteria,
        "date_range": date_range,
    }


# ========== 单个公式 ==========
def test_formula(formula: str):
    print(f"\n🧪 测试公式: {formula}")
    if not COMMONCACHE.exists():
        return {'formula': formula, 'status': 'no_data'}

    with tempfile.TemporaryDirectory() as d:
        tp = pathlib.Path(d)

        # 注意：模板文件使用 alphapobshow.py
        for fn in ['alpha_fnode.pyx.tpl', 'config.xml.tpl', 'run.sh.tpl', 'setup.py', 'alphapobshow.py']:
            src = TEMPLATE_DIR / fn
            if not src.exists():
                return {'formula': formula, 'status': 'missing_template'}
            shutil.copy2(src, tp/fn)

        # 渲染
        cfg = (tp/'config.xml.tpl').read_text() \
            .replace('{{FML}}', formula) \
            .replace('{{DATA_DIR}}', str(COMMONCACHE))
        (tp/'config.xml').write_text(cfg)
        (tp/'alpha_fnode.pyx').write_text((tp/'alpha_fnode.pyx.tpl').read_text().replace('{{FML}}', formula))
        (tp/'run.sh.tpl').rename(tp/'run.sh'); (tp/'run.sh').chmod(0o755)

        # 运行
        logf = tp/'run.log'
        _proc = subprocess.run(['./run.sh'], cwd=tp,
                               stdout=open(logf, 'w'), stderr=subprocess.STDOUT,
                               check=False, timeout=12000)

        if not logf.exists():
            print(f"❌ no_log: {formula}")
            return {'formula': formula, 'status': 'no_log'}

        txt = logf.read_text(errors="ignore")
        pnl = extract_pnl_from_log(txt)

        if pnl:
            print(
                f"✔ 提取成功 "
                f"SR={pnl.get('sr', 0):.3f} "
                f"Ret={pnl.get('ret', 0):.3f} "
                f"Meet={pnl.get('meets_criteria')} "
                f"Formula={formula}"
            )
            return {**pnl, 'formula': formula, 'status': 'success'}


# ========== 主流程 ==========
def main():
    print("ROOT =", ROOT)
    print("PROCESSED_FILE =", PROCESSED_FILE.resolve())
    print("VALID_JSON =", VALID_JSON.resolve())
    print("🚀 启动 batch run\n")

    formulas = load_operators()
    if not formulas:
        return

    # 读取 valid / 构建跳过策略
    valid_results, known_valid = load_valid_store()
    skip_set = load_skip_set(known_valid)

    # 起点：valid 最后一条 -> processed 最后一条 -> operators 第一条
    # resume = None
    resume = pick_resume_formula(formulas)
    print(f"🔥 从这里继续: {resume}")

    ordered, seen = [], set()
    for f in [resume] + formulas:
        if f in seen:
            continue
        seen.add(f)

        # ❌ 取消跳过逻辑
        # if f in skip_set and f != resume:
        #     continue

        ordered.append(f)

    print(f"🎯 本轮需运行 {len(ordered)} 条公式\n")

    all_results = []

    # === 先跑 resume（单条预热/校验） ===
    print(f"🧪 Warmup / Resume [{resume}]")
    try:
        r = test_formula(resume)
        if r:
            all_results.append(r)
            # 记录 processed（每条都写，断点续跑用）
            with open(PROCESSED_FILE, 'a', encoding='utf-8') as f:
                f.write(r['formula'] + '\n'); f.flush(); os.fsync(f.fileno())
            # 如为新合格则**追加到 JSON 尾部**
            update_valid_if_new(r, valid_results, known_valid)
    except Exception as e:
        print(f"❌ Warmup 异常: {e}")

    # === 并发跑其余 ===
    rest = [f for f in ordered if f != resume]
    print(f"\n🧵 并发 {MAX_WORKERS}，剩余 {len(rest)} 条\n")
    if rest:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(test_formula, f): f for f in rest}
            for i, fu in enumerate(as_completed(futures), start=2):
                fml = futures[fu]
                try:
                    res = fu.result(timeout=36000000)
                    print(f"[MAIN] got result: status={res.get('status')} meets={res.get('meets_criteria')} sr={res.get('sr')} ret={res.get('ret')}")
                except Exception as e:
                    print(f"[{i}] ❌ {fml} 出错: {e}")
                    continue

                if not res:
                    continue

                all_results.append(res)

                # 写 processed（每条都保护写）
                try:
                    with open(PROCESSED_FILE, 'a', encoding='utf-8') as f:
                        f.write(res['formula'] + '\n')
                        f.flush()
                        os.fsync(f.fileno())
                except Exception as e:
                    print(f"[{i}] ⚠ 写 processed 失败: {e}")

                # 写 valid JSON（仅新增合格时追加）
                try:
                    update_valid_if_new(res, valid_results, known_valid)
                except Exception as e:
                    print(f"[{i}] ⚠ update_valid_if_new 异常: {e}")

    print(f"\n✅ 完成：共运行 {len(all_results)} 条；合格 {len(valid_results)} 条")
    if valid_results:
        print("合格因子示例（最近5条）：")
        for r in valid_results[-5:]:
            print(f"  SR={r.get('sr',0):.3f}  Ret={r.get('ret',0):.3f}  {r.get('formula')}")


if __name__ == '__main__':
    main()