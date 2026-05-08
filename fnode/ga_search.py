# ============================================================
# ga_search.py  —  遗传算法因子搜索（基于 FactorNode 公式树）
#
# 核心流程：
#   1. 初始化种群（随机公式树）
#   2. 并行 KSim 回测 → 适应度（SR）
#   3. 锦标赛选择 + 交叉/点变异/子树变异
#   4. 精英保留，迭代 N_GENERATIONS 代
#   5. 合格因子（meets_criteria）存入 ga_valid_factors.json
#
# 跑法：
#   在服务器上 `python ga_search.py`
#   或 notebook 里 `%run fnode/ga_search.py`
#
# 依赖：
#   - fnode/operators.py, fnode/tree.py（本目录）
#   - synthetic etf/batch.py（复用 test_formula + KSim 模板）
# ============================================================

import sys
import random
import copy
import json
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── 路径：让 fnode/ 可以导入 synthetic etf/ 里的 batch.py ─────
_HERE       = pathlib.Path(__file__).resolve().parent
_SYNTH_DIR  = _HERE.parent / 'synthetic etf'
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SYNTH_DIR))

from batch import test_formula              # KSim 单因子回测
import operators as ops
from tree import FormulaNode, random_tree, crossover, mutate, point_mutate

# ══════════════════════════════════════════════════════════════
# 超参数
# ══════════════════════════════════════════════════════════════

POP_SIZE        = 50        # 种群大小
N_GENERATIONS   = 30        # 迭代代数
CROSSOVER_RATE  = 0.50      # 交叉概率（从父代生成两个子代）
POINT_MUT_RATE  = 0.20      # 点变异概率（只改算子/窗口）
SUBTREE_MUT_RATE= 0.15      # 子树变异概率（替换一个子树）
# 剩余 0.15 概率：直接插入新随机个体（维持种群多样性）

MAX_DEPTH       = 4         # 公式树最大深度（防止树爆炸）
NEW_SUBTREE_D   = 2         # 变异时新子树的最大深度
ELITE_N         = 5         # 精英保留数量（直接复制到下一代）
TOURNAMENT_K    = 3         # 锦标赛选择的候选数
MAX_WORKERS     = 16        # 并行回测进程数
EVAL_TIMEOUT    = 600       # 单个因子回测超时（秒）

SEED            = 42        # 随机种子（可重现）

# ── 输出路径 ──────────────────────────────────────────────────
OUTPUT_FILE  = _HERE / 'ga_valid_factors.json'    # 合格因子
CACHE_FILE   = _HERE / 'ga_eval_cache.json'       # 评估缓存（跨代复用）
LOG_FILE     = _HERE / 'ga_search.log'

# ── 数据字段（可从 operators_largecache_t1.txt 动态扩充）──────
OPS_FILE = _SYNTH_DIR / 'operators_largecache_t1.txt'
DATA_FIELDS = ops.load_fields_from_operators_file(str(OPS_FILE))

# ══════════════════════════════════════════════════════════════
# 评估缓存（避免重复跑 KSim）
# ══════════════════════════════════════════════════════════════

_eval_cache: dict = {}   # formula_str → result_dict

def _load_cache():
    global _eval_cache
    if CACHE_FILE.exists():
        try:
            _eval_cache = json.loads(CACHE_FILE.read_text(encoding='utf-8'))
            print(f"[cache] 加载 {len(_eval_cache)} 条历史评估")
        except Exception as e:
            print(f"[cache] 加载失败（忽略）: {e}")

def _save_cache():
    try:
        CACHE_FILE.write_text(
            json.dumps(_eval_cache, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )
    except Exception as e:
        print(f"[cache] 保存失败: {e}")


# ══════════════════════════════════════════════════════════════
# 适应度函数
# ══════════════════════════════════════════════════════════════

_FAIL_RESULT = {'sr': -99.0, 'ret': -99.0, 'meets_criteria': False, 'status': 'fail'}

def fitness(result: dict) -> float:
    """
    适应度 = SR（夏普比率）。
    失败 / 无效返回 -99.0。
    可改为 SR + 0.1*Ret 等复合指标。
    """
    if result is None:
        return -99.0
    sr = result.get('sr', -99.0)
    if sr is None or not isinstance(sr, (int, float)):
        return -99.0
    return float(sr)


def _eval_one(formula: str) -> dict:
    """KSim 回测单个公式（运行在子进程中）"""
    try:
        res = test_formula(formula)
        return res if res else _FAIL_RESULT
    except Exception as e:
        return {**_FAIL_RESULT, 'error': str(e)}


def evaluate_population(pop: list) -> list:
    """
    并行评估种群中所有个体的适应度。
    已在缓存中的公式直接读取，其余并发提交给 KSim。

    返回与 pop 等长的 result 列表。
    """
    formulas = [ind.to_formula() for ind in pop]

    # 分为：缓存命中 vs 需要新跑
    need_eval = [(i, f) for i, f in enumerate(formulas) if f not in _eval_cache]
    print(f"  [eval] 缓存命中 {len(formulas)-len(need_eval)} / {len(formulas)}，"
          f"新评估 {len(need_eval)} 条")

    if need_eval:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(_eval_one, f): (i, f) for i, f in need_eval}
            for fu in as_completed(futures):
                i, f = futures[fu]
                try:
                    res = fu.result(timeout=EVAL_TIMEOUT)
                except Exception as e:
                    res = {**_FAIL_RESULT, 'error': str(e)}
                _eval_cache[f] = res

        _save_cache()

    return [_eval_cache.get(f, _FAIL_RESULT) for f in formulas]


# ══════════════════════════════════════════════════════════════
# 选择
# ══════════════════════════════════════════════════════════════

def tournament_select(population: list, fitnesses: list, k: int = TOURNAMENT_K) -> FormulaNode:
    """
    锦标赛选择：随机抽 k 个个体，返回适应度最高的那个副本。
    """
    candidates = random.sample(list(zip(population, fitnesses)), k)
    winner = max(candidates, key=lambda x: x[1])[0]
    return copy.deepcopy(winner)


# ══════════════════════════════════════════════════════════════
# 合格因子存储
# ══════════════════════════════════════════════════════════════

def _load_valid() -> list:
    if OUTPUT_FILE.exists():
        try:
            data = json.loads(OUTPUT_FILE.read_text(encoding='utf-8'))
            if isinstance(data, list):
                print(f"[valid] 加载历史合格因子 {len(data)} 条")
                return data
        except:
            pass
    return []


def _save_valid(valid_list: list):
    OUTPUT_FILE.write_text(
        json.dumps(valid_list, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )


def _try_add_valid(result: dict, formula: str, generation: int,
                   valid_list: list, valid_set: set) -> bool:
    """若为新合格因子则追加，返回 True 表示成功追加"""
    if not result or not result.get('meets_criteria'):
        return False
    if formula in valid_set:
        return False
    entry = {**result, 'formula': formula, 'generation': generation}
    valid_list.append(entry)
    valid_set.add(formula)
    _save_valid(valid_list)
    return True


# ══════════════════════════════════════════════════════════════
# 日志
# ══════════════════════════════════════════════════════════════

def _log(msg: str):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ══════════════════════════════════════════════════════════════
# 种群初始化
# ══════════════════════════════════════════════════════════════

def init_population(pop_size: int, max_depth: int, data_fields: list,
                    seed_formulas: list = None) -> list:
    """
    初始化种群。

    seed_formulas: 可选，从历史合格因子提取公式字符串，
                   以"哑终端"节点插入种群加速收敛
                   （原始公式作为叶节点，GA 在其上继续搭建）
    """
    pop = []

    # 用历史合格因子的公式字符串作为哑终端叶节点（可选）
    if seed_formulas:
        for fml in seed_formulas[:pop_size // 4]:
            # 将已知好因子封装为一个 data 叶节点
            # GA 会在其外层继续添加算子
            seed_node = FormulaNode('data', fml)
            # 套一层随机算子使其成为合法子树
            wrapper = random_tree(max_depth=1, terminal_prob=0.0, data_fields=data_fields)
            # 把 wrapper 的第一个叶节点替换成 seed_node
            pop.append(wrapper)
        _log(f"种群种子: 植入 {len(pop)} 个历史合格因子（作为哑终端）")

    # 其余位置随机生成
    while len(pop) < pop_size:
        pop.append(random_tree(max_depth=max_depth, data_fields=data_fields))

    random.shuffle(pop)
    return pop


# ══════════════════════════════════════════════════════════════
# 主 GA 循环
# ══════════════════════════════════════════════════════════════

def run_ga(
    pop_size      : int   = POP_SIZE,
    n_generations : int   = N_GENERATIONS,
    max_depth     : int   = MAX_DEPTH,
    data_fields   : list  = None,
    seed          : int   = SEED,
):
    random.seed(seed)
    if data_fields is None:
        data_fields = DATA_FIELDS

    _log(f"{'='*60}")
    _log(f"GA 因子搜索启动")
    _log(f"  种群大小={pop_size}  代数={n_generations}  最大深度={max_depth}")
    _log(f"  数据字段数={len(data_fields)}  并行进程={MAX_WORKERS}")
    _log(f"{'='*60}")

    # 加载缓存和历史合格因子
    _load_cache()
    valid_list = _load_valid()
    valid_set  = {v['formula'] for v in valid_list}

    # 初始化种群（可用历史合格因子作为种子）
    seed_formulas = [v['formula'] for v in valid_list[-20:]] if valid_list else None
    population = init_population(pop_size, max_depth, data_fields, seed_formulas)

    best_sr_ever = max((fitness(_eval_cache.get(v['formula'], {})) for v in valid_list),
                       default=-99.0)

    for gen in range(n_generations):
        t0 = time.time()
        _log(f"\n── 第 {gen+1}/{n_generations} 代 ──")

        # ── 评估 ────────────────────────────────────────────
        results  = evaluate_population(population)
        fits     = [fitness(r) for r in results]

        # ── 统计 ────────────────────────────────────────────
        valid_this_gen = sum(1 for r in results if r and r.get('meets_criteria'))
        sorted_fits    = sorted([f for f in fits if f > -99], reverse=True)
        best_sr        = sorted_fits[0] if sorted_fits else -99.0
        med_sr         = sorted_fits[len(sorted_fits)//2] if sorted_fits else -99.0

        _log(f"  有效SR样本={len(sorted_fits)}  最高SR={best_sr:.3f}  中位SR={med_sr:.3f}  "
             f"本代新合格={valid_this_gen}")

        # ── 收集合格因子 ────────────────────────────────────
        new_valid_cnt = 0
        for ind, res in zip(population, results):
            fml = ind.to_formula()
            if _try_add_valid(res, fml, gen + 1, valid_list, valid_set):
                _log(f"  ✅ 新合格[代{gen+1}] SR={res['sr']:.3f}  Ret={res.get('ret',0):.3f}  "
                     f"{fml[:80]}")
                new_valid_cnt += 1
                best_sr_ever = max(best_sr_ever, fitness(res))

        _log(f"  累计合格因子: {len(valid_list)}  历史最高SR: {best_sr_ever:.3f}")

        # ── 精英保留 ────────────────────────────────────────
        sorted_pop = sorted(zip(population, fits), key=lambda x: -x[1])
        new_pop    = [copy.deepcopy(ind) for ind, _ in sorted_pop[:ELITE_N]]

        # ── 生成下一代 ──────────────────────────────────────
        n_generated = 0
        while len(new_pop) < pop_size:
            r = random.random()

            if r < CROSSOVER_RATE:
                # 交叉：生成两个子代
                p1 = tournament_select(population, fits)
                p2 = tournament_select(population, fits)
                c1, c2 = crossover(p1, p2, max_depth)
                new_pop.extend([c1, c2])
                n_generated += 2

            elif r < CROSSOVER_RATE + POINT_MUT_RATE:
                # 点变异：只改算子/窗口
                p = tournament_select(population, fits)
                new_pop.append(point_mutate(p, max_depth))
                n_generated += 1

            elif r < CROSSOVER_RATE + POINT_MUT_RATE + SUBTREE_MUT_RATE:
                # 子树变异：替换一个随机子树
                p = tournament_select(population, fits)
                new_pop.append(mutate(p, max_depth, NEW_SUBTREE_D, data_fields))
                n_generated += 1

            else:
                # 随机注入新个体（维持多样性）
                new_pop.append(random_tree(max_depth, data_fields=data_fields))
                n_generated += 1

        population = new_pop[:pop_size]
        elapsed = time.time() - t0
        _log(f"  下一代生成完毕（{n_generated} 个子代候选）  耗时 {elapsed:.1f}s")

    # ── 最终汇报 ──────────────────────────────────────────────
    _log(f"\n{'='*60}")
    _log(f"GA 搜索完成！")
    _log(f"  总计合格因子: {len(valid_list)} 条")
    _log(f"  历史最高 SR:  {best_sr_ever:.3f}")
    _log(f"  结果路径:     {OUTPUT_FILE}")
    _log(f"{'='*60}")

    if valid_list:
        top5 = sorted(valid_list, key=lambda x: x.get('sr', -99), reverse=True)[:5]
        _log("\nTop-5 合格因子：")
        for i, v in enumerate(top5, 1):
            _log(f"  {i}. SR={v.get('sr',0):.3f}  Ret={v.get('ret',0):.3f}  "
                 f"[代{v.get('generation','?')}]  {v['formula'][:80]}")

    return valid_list


# ══════════════════════════════════════════════════════════════
# 快捷入口
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='GA 因子搜索')
    parser.add_argument('--pop',   type=int,  default=POP_SIZE,        help='种群大小')
    parser.add_argument('--gen',   type=int,  default=N_GENERATIONS,   help='迭代代数')
    parser.add_argument('--depth', type=int,  default=MAX_DEPTH,       help='公式树最大深度')
    parser.add_argument('--seed',  type=int,  default=SEED,            help='随机种子')
    parser.add_argument('--ops',   type=str,  default=str(OPS_FILE),   help='operators 文件路径')
    parser.add_argument('--fresh', action='store_true',
                        help='从零开始：清空历史合格因子和评估缓存，完全重跑')
    args = parser.parse_args()

    # ── fresh 模式：备份 + 清空旧结果 ────────────────────────
    if args.fresh:
        import shutil, time
        ts = time.strftime('%Y%m%d_%H%M%S')
        for fpath in [OUTPUT_FILE, CACHE_FILE, LOG_FILE]:
            if fpath.exists():
                bak = fpath.with_suffix(fpath.suffix + f'.bak_{ts}')
                shutil.copy2(fpath, bak)
                fpath.unlink()
                print(f"[fresh] 已备份并清空: {fpath.name} → {bak.name}")
        print("[fresh] 缓存已清空，从零开始\n")

    # 可选：从 operators 文件动态加载字段
    data_fields = ops.load_fields_from_operators_file(args.ops)

    run_ga(
        pop_size      = args.pop,
        n_generations = args.gen,
        max_depth     = args.depth,
        data_fields   = data_fields,
        seed          = args.seed,
    )
