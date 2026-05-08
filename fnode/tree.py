# ============================================================
# tree.py  —  FactorNode 公式树
#
# 核心数据结构：FormulaNode
#   - 叶节点 (data)       : 数据字段，如 cs_industry_mean(@close, @basket)
#   - 内部节点 (ts_unary) : 一元时序算子，如 ts_mean(child, 20)
#   - 内部节点 (cs_unary) : 一元截面算子，如 cs_rank(child)
#   - 内部节点 (binary)   : 二元算子，如 divide(child1, child2)
#   - 内部节点 (binary_ts): 二元时序算子，如 ts_corr(child1, child2, 20)
#   - 内部节点 (float_unary): 数据+常数算子，如 multiply_float(child, 2.0)
#
# 遗传操作：
#   - random_tree  : 随机生成公式树
#   - crossover    : 子树交叉（交换两棵树中随机选取的子树）
#   - mutate       : 子树变异（将随机节点替换为新随机子树）
#   - point_mutate : 点变异（只改算子/窗口，不改结构）
# ============================================================

import random
import copy
from dataclasses import dataclass, field as dc_field
from typing import List, Optional

import operators as ops


# ── 节点定义 ──────────────────────────────────────────────────

@dataclass
class FormulaNode:
    """
    公式树节点。

    node_type : 'data' | 'ts_unary' | 'cs_unary' | 'binary' | 'binary_ts' | 'float_unary'
    op        : 算子名称（data 节点存放数据字段字符串）
    window    : 时序窗口（ts_unary / binary_ts 用）
    const     : float 常数（float_unary 用）
    children  : 子节点列表
    """
    node_type : str
    op        : str
    window    : int   = 0
    const     : float = 0.0
    children  : List  = dc_field(default_factory=list)

    # ── 转换为公式字符串 ───────────────────────────────────────
    def to_formula(self) -> str:
        if self.node_type == 'data':
            return self.op

        c = [ch.to_formula() for ch in self.children]

        if self.node_type == 'ts_unary':
            return f"{self.op}({c[0]}, {self.window})"
        elif self.node_type == 'cs_unary':
            return f"{self.op}({c[0]})"
        elif self.node_type == 'binary':
            return f"{self.op}({c[0]}, {c[1]})"
        elif self.node_type == 'binary_ts':
            return f"{self.op}({c[0]}, {c[1]}, {self.window})"
        elif self.node_type == 'float_unary':
            return f"{self.op}({c[0]}, {self.const})"
        else:
            raise ValueError(f"Unknown node_type: {self.node_type}")

    # ── 树深度 ────────────────────────────────────────────────
    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(ch.depth() for ch in self.children)

    # ── 节点总数 ──────────────────────────────────────────────
    def size(self) -> int:
        return 1 + sum(ch.size() for ch in self.children)


# ── 路径操作（避免 id() 失效问题）────────────────────────────

def _all_paths(tree: FormulaNode, cur: list = None) -> List[list]:
    """返回树中所有节点的路径（从根到该节点的子节点索引列表）"""
    if cur is None:
        cur = []
    paths = [cur[:]]
    for i, ch in enumerate(tree.children):
        paths.extend(_all_paths(ch, cur + [i]))
    return paths


def _get_at(tree: FormulaNode, path: list) -> FormulaNode:
    """按路径取节点"""
    node = tree
    for i in path:
        node = node.children[i]
    return node


def _replace_at(tree: FormulaNode, path: list, new_node: FormulaNode) -> FormulaNode:
    """
    返回一棵新树，将 path 指向的节点替换为 new_node。
    原树不可变（函数式风格，自动做必要的浅复制）。
    """
    if not path:
        return copy.deepcopy(new_node)
    new_children = list(tree.children)
    new_children[path[0]] = _replace_at(tree.children[path[0]], path[1:], new_node)
    return FormulaNode(tree.node_type, tree.op, tree.window, tree.const, new_children)


# ── 随机树生成 ────────────────────────────────────────────────

def random_tree(
    max_depth: int = 3,
    terminal_prob: float = 0.25,
    data_fields: list = None,
) -> FormulaNode:
    """
    递归生成随机公式树。

    max_depth     : 剩余允许深度（递归时递减）
    terminal_prob : 非叶节点提前终止为叶节点的概率（控制树大小）
    data_fields   : 可用数据字段列表（None 时用 operators.DATA_FIELDS）
    """
    if data_fields is None:
        data_fields = ops.DATA_FIELDS

    # 到达最大深度或随机提前终止 → 叶节点
    if max_depth == 0 or (max_depth < 2 and random.random() < terminal_prob):
        return FormulaNode('data', random.choice(data_fields))

    # 随机选算子类型（加权）
    op_type = random.choices(ops.OP_TYPES, weights=ops.OP_TYPE_WEIGHTS, k=1)[0]

    if op_type == 'ts_unary':
        op, windows = random.choice(ops.TS_UNARY)
        window = random.choice(windows)
        child = random_tree(max_depth - 1, terminal_prob, data_fields)
        return FormulaNode('ts_unary', op, window=window, children=[child])

    elif op_type == 'cs_unary':
        op = random.choice(ops.CS_UNARY)
        child = random_tree(max_depth - 1, terminal_prob, data_fields)
        return FormulaNode('cs_unary', op, children=[child])

    elif op_type == 'binary':
        op = random.choice(ops.BINARY)
        c1 = random_tree(max_depth - 1, terminal_prob, data_fields)
        c2 = random_tree(max_depth - 1, terminal_prob, data_fields)
        return FormulaNode('binary', op, children=[c1, c2])

    elif op_type == 'binary_ts':
        op, windows = random.choice(ops.BINARY_TS)
        window = random.choice(windows)
        c1 = random_tree(max_depth - 1, terminal_prob, data_fields)
        c2 = random_tree(max_depth - 1, terminal_prob, data_fields)
        return FormulaNode('binary_ts', op, window=window, children=[c1, c2])

    else:  # float_unary
        op, consts = random.choice(ops.FLOAT_UNARY)
        const = random.choice(consts)
        child = random_tree(max_depth - 1, terminal_prob, data_fields)
        return FormulaNode('float_unary', op, const=const, children=[child])


# ── 遗传操作 ──────────────────────────────────────────────────

def crossover(
    tree1: FormulaNode,
    tree2: FormulaNode,
    max_depth: int = 4,
    n_tries: int = 5,
) -> tuple:
    """
    子树交叉（Subtree Crossover）。

    随机在 tree1 和 tree2 各选一个节点，互换对应子树。
    若交叉后深度超限则回退到原树（最多重试 n_tries 次）。

    返回 (child1, child2)。
    """
    for _ in range(n_tries):
        paths1 = _all_paths(tree1)
        paths2 = _all_paths(tree2)

        p1 = random.choice(paths1)
        p2 = random.choice(paths2)

        sub1 = _get_at(tree1, p1)
        sub2 = _get_at(tree2, p2)

        c1 = _replace_at(tree1, p1, sub2)
        c2 = _replace_at(tree2, p2, sub1)

        if c1.depth() <= max_depth and c2.depth() <= max_depth:
            return c1, c2

    # 所有尝试都超深 → 回退
    return copy.deepcopy(tree1), copy.deepcopy(tree2)


def mutate(
    tree: FormulaNode,
    max_depth: int = 4,
    new_subtree_depth: int = 2,
    data_fields: list = None,
    n_tries: int = 5,
) -> FormulaNode:
    """
    子树变异（Subtree Mutation）。

    随机选一个节点，替换为新生成的随机子树。
    若变异后深度超限则重试（最多 n_tries 次）。
    """
    for _ in range(n_tries):
        paths = _all_paths(tree)
        path  = random.choice(paths)

        new_sub = random_tree(max_depth=new_subtree_depth, data_fields=data_fields)
        result  = _replace_at(tree, path, new_sub)

        if result.depth() <= max_depth:
            return result

    return copy.deepcopy(tree)


def point_mutate(tree: FormulaNode, max_depth: int = 4) -> FormulaNode:
    """
    点变异（Point Mutation）。

    只改变随机节点的算子名称或窗口/常数参数，不改变树结构。
    叶节点 → 换一个数据字段。
    内部节点 → 换同类算子（保持子节点数不变）。
    """
    paths = _all_paths(tree)
    path  = random.choice(paths)
    node  = _get_at(tree, path)

    if node.node_type == 'data':
        new_node = FormulaNode('data', random.choice(ops.DATA_FIELDS))

    elif node.node_type == 'ts_unary':
        op, windows = random.choice(ops.TS_UNARY)
        new_node = FormulaNode('ts_unary', op,
                               window=random.choice(windows),
                               children=node.children)

    elif node.node_type == 'cs_unary':
        new_node = FormulaNode('cs_unary', random.choice(ops.CS_UNARY),
                               children=node.children)

    elif node.node_type == 'binary':
        new_node = FormulaNode('binary', random.choice(ops.BINARY),
                               children=node.children)

    elif node.node_type == 'binary_ts':
        op, windows = random.choice(ops.BINARY_TS)
        new_node = FormulaNode('binary_ts', op,
                               window=random.choice(windows),
                               children=node.children)

    elif node.node_type == 'float_unary':
        op, consts = random.choice(ops.FLOAT_UNARY)
        new_node = FormulaNode('float_unary', op,
                               const=random.choice(consts),
                               children=node.children)
    else:
        return copy.deepcopy(tree)

    return _replace_at(tree, path, new_node)
