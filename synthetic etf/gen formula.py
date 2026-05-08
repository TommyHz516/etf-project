import os
from collections import defaultdict

# ===== 配置部分 =====
DATA_DIR = "/dfs/dataset/414-1715069392069/data/LargeCache"
ETF_BASKET = "@ETF_industry_xyz_filter.basket"
WINDOWS = [1, 5, 10, 20, 49, 343]
OUTPUT_FILE = "operators_largecache_t1.txt"

# 只保留文件名包含这个标记的字段
REQUIRED_TOKEN = "5760"

# ===== 公式模板 =====
FORMULA_TEMPLATES = [
    "ts_diff(instant_1,number_1)",
    "cs_power(instant_1)",
    "exp(instant_1)",
    "ts_linear_decay(instant_1,number_1)",
    "ts_delay(instant_1,number_1)",
    "ts_mean(instant_1,number_1)",
    "ts_slope(instant_1,number_1)",
    "ts_std(instant_1,number_1)",
    "ts_skew(instant_1,number_1)",
    "ts_kurt(instant_1,number_1)",
    "ts_max(instant_1,number_1)",
    "ts_rank(instant_1,number_1)",
    "cs_rank(instant_1)",
    "sign(instant_1)",
    "inverse(instant_1)",
    "ts_min(instant_1,number_1)",
    "instant_1/(instant_1+0.000001)",
    "log(instant_1/(instant_2+0.000001))",
    "ts_corr(instant_1,instant_2,number_1)",
    "ts_beta(instant_1,instant_2,number_1)",
    "ts_ols(instant_1,instant_2,number_1)",
]

# ===== 扫描 LargeCache =====
# 每个元素保存成: (字段名, 是否N49)
fields_by_subdir = defaultdict(list)

for subdir in os.listdir(DATA_DIR):
    subdir_path = os.path.join(DATA_DIR, subdir)
    if not os.path.isdir(subdir_path):
        continue

    for fname in os.listdir(subdir_path):
        if ".N" not in fname:
            continue
        if REQUIRED_TOKEN not in fname:
            continue

        base = fname.split(".N")[0]

        # 要求类似 IntervalFull.close
        if "." not in base:
            continue

        full_field = "@" + base
        is_n49 = ".N49," in fname

        fields_by_subdir[subdir].append((full_field, is_n49))

# 去重 + 排序
for subdir in fields_by_subdir:
    fields_by_subdir[subdir] = sorted(set(fields_by_subdir[subdir]), key=lambda x: x[0])

all_fields = sorted(
    {item for lst in fields_by_subdir.values() for item in lst},
    key=lambda x: x[0]
)

print(f"共找到 {len(all_fields)} 个字段（仅保留文件名包含 {REQUIRED_TOKEN} 的）")
print("示例字段：", [x[0] for x in all_fields[:10]])

print("各文件夹字段数量：")
for subdir, lst in sorted(fields_by_subdir.items()):
    print(f"  {subdir}: {len(lst)}")

# ===== 工具函数 =====
def wrap_field(field_info) -> str:
    """
    field_info: (field_name, is_n49)
    只对 N49 字段先做 49 点聚合；
    非 N49 字段直接做行业截面聚合，不再套 ts_mean(...,49)
    """
    field, is_n49 = field_info
    base = f"cs_industry_mean({field}, {ETF_BASKET})"
    if is_n49:
        return f"ts_mean({base},49)"
    return base

def detect_template_type(template: str):
    has_i1 = "instant_1" in template
    has_i2 = "instant_2" in template
    has_n1 = "number_1" in template

    if has_i1 and not has_i2 and not has_n1:
        return "unary"
    elif has_i1 and not has_i2 and has_n1:
        return "unary_ts"
    elif has_i1 and has_i2 and not has_n1:
        return "binary"
    elif has_i1 and has_i2 and has_n1:
        return "binary_ts"
    else:
        return "unknown"

def instantiate_formula(template: str, x: str, y: str = None, win: int = None):
    formula = template.replace("instant_1", x)
    if y is not None:
        formula = formula.replace("instant_2", y)
    if win is not None:
        formula = formula.replace("number_1", str(win))
    return formula

# ===== 生成公式 =====
formulas = []
count_by_template = {}

for template in FORMULA_TEMPLATES:
    ttype = detect_template_type(template)
    before = len(formulas)

    if ttype == "unary":
        for field_info in all_fields:
            x = wrap_field(field_info)
            formulas.append(instantiate_formula(template, x))

    elif ttype == "unary_ts":
        for field_info in all_fields:
            x = wrap_field(field_info)
            for win in WINDOWS:
                formulas.append(instantiate_formula(template, x, win=win))

    elif ttype == "binary":
        # 同文件夹内配对，互删对称重复
        for subdir, fields in fields_by_subdir.items():
            n = len(fields)
            for i in range(n):
                for j in range(i + 1, n):
                    x = wrap_field(fields[i])
                    y = wrap_field(fields[j])
                    formulas.append(instantiate_formula(template, x, y=y))

    elif ttype == "binary_ts":
        # 同文件夹内配对，互删对称重复
        for subdir, fields in fields_by_subdir.items():
            n = len(fields)
            for i in range(n):
                for j in range(i + 1, n):
                    x = wrap_field(fields[i])
                    y = wrap_field(fields[j])
                    for win in WINDOWS:
                        formulas.append(instantiate_formula(template, x, y=y, win=win))

    else:
        print(f"[跳过] 无法识别模板类型: {template}")

    after = len(formulas)
    count_by_template[template] = after - before

# ===== 关键修改：IntervalFull 排序优先 =====
def sort_key(f):
    if "@IntervalFull" in f:
        return (0, f)
    else:
        return (1, f)

formulas = sorted(set(formulas), key=sort_key)

print(f"\n总共生成 {len(formulas)} 条公式")
print("\n各模板生成数量：")
for tpl, cnt in count_by_template.items():
    print(f"{tpl}: {cnt}")

print("\n前20个公式（检查排序是否生效）：")
print("\n".join(formulas[:20]))

# ===== 写入文件 =====
with open(OUTPUT_FILE, "w") as f:
    for formula in formulas:
        f.write(formula + "\n")

print(f"\n✅ 已写入 {OUTPUT_FILE}")