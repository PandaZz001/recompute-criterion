# -*- coding: utf-8 -*-
"""M1 智能自适应标定面（2026-12-09，论文 v0.3 新增实验）。

问题：E1 的 Θ*(D,f) = g(D)·(f/500) 只有水深一个环境变量，logistic
台阶在过渡带覆盖 87.8%（差 2.2 个百分点不到 90%）。E3 定位缺口来源
= 冲绳海槽/日本南岸等跃层结构站点对扰动的极敏感性——纯水深特征无法
区分这类站点（同水深 1450 m 的澳西陆坡 Θ* 达 2.96 rad，是 1300 m
日本南岸 0.99 rad 的 3 倍）。

本实验：把 g(D) 升级为环境自适应标定面。两级：
  M1a 站点级：g(x) = g_E1(D) · m(x)，m = 实测 Θ*/g_E1(D) 的残差乘法
      非对称岭回归（高估=危险方向，权重 5×），LOO + 独立审计
  M1b 样本级：站点特征 + 扰动特征（|δc| 质心、最大位置、与跃层重叠）
      → 每样本阈值；地板形状（α=0.02 即 ρ<0.9）用 Θ_min 审查目标 +
      高估权重 15× 压向保守侧

训练目标（500 Hz 等价值，全部来自 E3 实测 ρ=0.9 反解）：
  站点级：E3 8 站点 th_min（S1/S2/S3 有限形状间最小值；巴西 inf 排除）
  样本级：E3 17 个有限 (站点,形状) th_star + 4 个地板形状审查目标
  锚点：SWellEx 212.5 m → 0.758；Munk 5000 m → 3.335（W3/W9 口径）

评估：
  ① E3 192 样本 LOO 覆盖率（M1a/M1b，全样本/浅海/过渡带/深水）
  ② E3 in-sample（部署协议 = 站点已标定：M1a 站点标定 + M1b 样本级）
  ③ 历史 449 样本独立审计（16 真实站点未见训练）vs E1 95.0%
  ④ 安全因子 c（各段覆盖率 ≥90% 的最大 c）

输出：work/m1_adaptive_surface.json + figures/m1_adaptive_surface.png
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr
from scipy.special import expit as sigmoid

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("RECOMPUTE_DATA_DIR",
                 r"D:\0_Research\声传播工具箱验证")
WORK = os.path.join(DATA, "work")
FIG = os.path.join(DATA, "figures")
NAVY, TEAL, ORANGE, RED, GRAY = ("#1F3A5F", "#2A9D8F", "#E86A17",
                                 "#C12C2C", "#8A8F98")
os.makedirs(FIG, exist_ok=True)

WOA_DIR = os.environ.get("WOA23_DIR", r"E:\AI_Codes\水声")
SSP_S5 = (r"D:\0_Research\SWellEx96\env\bach2geo\bach2geo"
          r"\KRAKENexample\ssp_S5.txt")
RHO_REQ = 0.9
G_SH, G_DP, D_C, W_STEP = 0.779, 3.335, 1500.0, 300.0   # E1 基线
EPS = 0.005          # 梯度特征 log 地板（m/s per m）
UP = 5.0             # 高估（危险方向）权重
UP_FLOOR = 15.0      # 地板形状高估权重（审查目标）
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
SHAPES = ["S1表层", "S2跃层", "S3深层", "S4全域"]
SHAPE_FN = {
    "S1表层": lambda zeta: np.exp(-zeta / 0.15),
    "S2跃层": lambda zeta: np.tanh((zeta - 0.25) / 0.05),
    "S3深层": lambda zeta: (1 + np.tanh((zeta - 0.6) / 0.1)) / 2,
    "S4全域": lambda zeta: np.ones_like(zeta),
}

E3_COORDS = [dict(name="标准120m", lon=None, lat=None),
             dict(name="黄海", lon=123.0, lat=36.0),
             dict(name="东海陆坡上", lon=126.5, lat=28.5),
             dict(name="南海北坡", lon=117.0, lat=20.5),
             dict(name="冲绳海槽", lon=127.5, lat=27.0),
             dict(name="日本南岸", lon=140.5, lat=33.0),
             dict(name="澳西陆坡", lon=112.0, lat=-21.0),
             dict(name="巴西陆坡", lon=320.0, lat=-24.5)]
AUDIT_COORDS = {"南海北部陆架": (113.0, 20.0), "黄海": (123.0, 35.0),
                "东海陆架": (124.0, 30.0), "西太": (135.0, 15.0),
                "北大西洋": (330.0, 40.0), "北海": (3.0, 56.0),
                "波斯湾": (51.0, 26.5), "白令海陆架": (190.0, 62.0),
                "鄂霍次克海": (144.0, 53.0), "英吉利海峡": (0.5, 50.5),
                "阿拉弗拉海": (135.0, -10.0), "孟加拉湾北部": (89.0, 21.0),
                "巽他陆架": (108.0, -2.0), "印度洋": (60.0, -10.0),
                "南大洋": (160.0, -55.0), "东太": (250.0, 10.0)}


# ================= 剖面与特征 =================

def ssp_from_woa(lon, lat, season=13):
    fn = os.path.join(WOA_DIR, f"woa23_ssp_s{season}.nc")
    with xr.open_dataset(fn, engine="h5netcdf") as ds:
        p = ds["ssp"].sel(lon=lon, lat=lat, method="nearest")
        dep, vals = ds["depth"].values, p.values
    valid = ~np.isnan(vals)
    dep, vals = dep[valid], vals[valid]
    z = np.arange(0.0, dep[-1] + 0.5, 1.0)
    c = np.interp(z, dep, vals, left=vals[0], right=vals[-1])
    return z, c


def ssp_munk(D=5000.0, z_axis=1300.0):
    zs = np.arange(0.0, D + 0.5, 1.0)
    eta = 2.0 * (zs - z_axis) / z_axis
    return zs, 1500.0 * (1.0 + 0.00737 * (eta - 1.0 + np.exp(-eta)))


def ssp_shelf(D=120.0, h_ml=20.0, h_thermo=30.0, c_surf=1530.0,
              c_bot=1480.0):
    zs = np.arange(0.0, D + 0.5, 0.5)
    c = np.where(zs <= h_ml, c_surf, c_bot)
    in_th = (zs > h_ml) & (zs <= h_ml + h_thermo)
    c[in_th] = c_surf + (c_bot - c_surf) * ((zs[in_th] - h_ml) / h_thermo)
    c[zs > h_ml + h_thermo] = c_bot
    return zs, c


def ssp_isovelocity(D=120.0):
    z = np.arange(0.0, D + 0.5, 1.0)
    return z, np.full_like(z, 1500.0)


def site_features(z, c):
    """站点级环境特征：logD、跃层强度、跃层深度、表底声速差、深层分层。"""
    D = float(z[-1])
    dc = np.gradient(c, z)
    g = np.abs(dc)
    i_max = int(np.argmax(g))
    deep = g[i_max:] if i_max < len(g) - 1 else g[-1:]
    return np.array([
        np.log10(D),
        np.log(float(g[i_max]) + EPS),
        float(z[i_max]) / D,
        float(c[0] - c[-1]),
        np.log(float(np.mean(deep)) + EPS),
    ])


def perturb_features(z, x_site, shape):
    """扰动特征：|δc| 质心、最大位置、与站点跃层深度的重叠。"""
    zeta = z / z[-1]
    dc = np.abs(SHAPE_FN[shape](zeta))
    zc_norm = float(np.trapezoid(dc * z, z) /
                    max(np.trapezoid(dc, z), 1e-30)) / z[-1]
    zmax_norm = float(z[int(np.argmax(dc))]) / z[-1]
    return np.array([zc_norm, zmax_norm, zc_norm - x_site[2]])


def g_e1(D):
    return G_SH + (G_DP - G_SH) * sigmoid((D - D_C) / W_STEP)


# ================= 模型 =================

def ridge_solve(X, y, alpha=0.3, sample_w=None):
    n, d = X.shape
    w = np.ones(n) if sample_w is None else np.asarray(sample_w, float)
    w = w / w.mean()
    Xm, Xs = X.mean(axis=0), X.std(axis=0)
    Xs[Xs == 0] = 1.0
    Xs_ = (X - Xm) / Xs
    A = (Xs_ * w[:, None]).T @ Xs_ + alpha * np.eye(d)
    b = (Xs_ * w[:, None]).T @ (y - np.average(y, weights=w))
    coef = np.linalg.solve(A, b) / Xs
    intercept = np.average(y, weights=w) - coef @ Xm
    return dict(w=coef, b=intercept)


def ridge_pred(m, X):
    return X @ m["w"] + m["b"]


def fit_asym(X, y, up_w=UP, n_iter=15, up_vec=None):
    """非对称 IRLS：高估残差（危险方向）权重 up_w（或逐行 up_vec）。"""
    w = np.ones(len(y))
    m = ridge_solve(X, y, sample_w=w)
    for _ in range(n_iter):
        pred = ridge_pred(m, X)
        over = pred > y
        w = np.where(over, up_vec if up_vec is not None else up_w, 1.0)
        m = ridge_solve(X, y, sample_w=w)
    return m


# ================= 数据装配 =================

def load_e3_sites():
    e3 = json.load(open(os.path.join(WORK,
                                     "e3_synthetic_perturbation.json"),
                        encoding="utf-8"))
    cache = json.load(open(os.path.join(WORK, "e3", "e3_cache.json"),
                           encoding="utf-8"))
    sites = {}
    for cd in E3_COORDS:
        name = cd["name"]
        v = e3["sites"][name]
        if cd["lon"] is None:
            z, c = ssp_isovelocity(v["D"])
        else:
            z, c = ssp_from_woa(cd["lon"], cd["lat"])
        x_site = site_features(z, c)
        ths3 = np.array([v["shapes"][k]["th_star"]
                         for k in ["S1表层", "S2跃层", "S3深层"]])
        fin = ths3[np.isfinite(ths3)]
        shapes = {}
        for sh in SHAPES:
            d = v["shapes"][sh]
            ths = [float(cache[f"{name}|{sh}|{al}"][0]) for al in ALPHAS]
            # 地板形状：α=0.02 即 ρ<0.9（th_star=nan）→ 审查目标=Θ_min
            floor = not np.isfinite(d["th_star"]) and d["th_star"] != float("inf")
            shapes[sh] = dict(th_star=d["th_star"], ths=ths,
                              floor=floor,
                              th_min=float(np.min(ths)) if floor else None,
                              x_pert=perturb_features(z, x_site, sh))
        sites[name] = dict(name=name, D=v["D"], x_site=x_site, shapes=shapes,
                           g=float(np.min(fin)) if len(fin) else float("inf"))
    z, c = np.loadtxt(SSP_S5).T
    sites["SWellEx-212m"] = dict(name="SWellEx-212m",
                                 D=float(z[-1]), x_site=site_features(z, c),
                                 shapes={}, g=0.758)
    z, c = ssp_munk()
    sites["Munk-5000m"] = dict(name="Munk-5000m", D=5000.0,
                               x_site=site_features(z, c), shapes={},
                               g=3.335)
    return sites, cache


def site_train_pool(sites, drop=None):
    """M1a 训练集：(x_site, log m)。"""
    X, y = [], []
    for s in sites.values():
        if s["name"] == drop:
            continue
        if s.get("g") is None or not np.isfinite(s["g"]):
            continue
        X.append(s["x_site"])
        y.append(np.log(s["g"] / g_e1(s["D"])))
    return np.array(X), np.array(y)


def sample_train_pool(sites, drop=None):
    """M1b 训练集：(x_site+x_pert, log m_sample, 高估权重)。地板形状用
    审查目标（Θ_min 处 m）并按 UP_FLOOR 权重压高估。"""
    X, y, upv = [], [], []
    for s in sites.values():
        if s["name"] == drop:
            continue
        for sh in s.get("shapes", {}).values():
            if np.isfinite(sh["th_star"]) and sh["th_star"] > 0:
                X.append(np.concatenate([s["x_site"], sh["x_pert"]]))
                y.append(np.log(sh["th_star"] / g_e1(s["D"])))
                upv.append(UP)
            elif sh["floor"]:
                X.append(np.concatenate([s["x_site"], sh["x_pert"]]))
                y.append(np.log(sh["th_min"] / g_e1(s["D"])))
                upv.append(UP_FLOOR)
    return np.array(X), np.array(y), np.array(upv)


def cov_of(rows, key, lo=0, hi=1e5):
    seg = [r for r in rows if lo <= r["D"] < hi]
    if not seg:
        return float("nan"), 0.0, 0
    u = np.array([r[key] for r in seg])
    rho = np.array([r["rho"] for r in seg])
    m = u <= 1.0
    fr = int(((rho < RHO_REQ) & m).sum())
    if m.sum() == 0:
        return float("nan"), 0.0, fr
    return float((rho[m] >= RHO_REQ).mean()), float(m.mean()), fr


def audit_rows():
    """历史审计样本（口径与 E1/E3 collect_all 完全一致）。"""
    out = []
    sw3 = json.load(open(os.path.join(WORK, "sw3e2_gray_zone.json"),
                         encoding="utf-8"))
    for r in sw3["rows"]:
        out.append(dict(site="SW3e2", D=212.5, f=500.0, th=r["th"],
                        rho=r["rho"]))
    for fn in ["w2_woa_env.json", "w2b_seasons.json", "w5_global_shelf.json",
               "w7_deep_global.json"]:
        d = json.load(open(os.path.join(WORK, fn), encoding="utf-8"))
        for r in d["rows"]:
            D = float(r["D"])
            f = 500.0 if D < 300 else 100.0
            out.append(dict(site=r["site"], D=D, f=f, th=r["th"],
                            rho=r["rho"]))
    d = json.load(open(os.path.join(WORK, "w9_deep_500hz.json"),
                       encoding="utf-8"))
    for r in d["rows"]:
        out.append(dict(site="西太", D=4527.0, f=500.0, th=r["th"],
                        rho=r["rho"]))
    w1 = json.load(open(os.path.join(WORK, "w1_second_env.json"),
                        encoding="utf-8"))
    for r in w1["rows"]:
        deep = "Munk" in r["wg"]
        site = ("Munk-5000m" if deep else
                ("W1Pekeris-100m" if "Pekeris" in r["wg"]
                 else "W1强分层-120m"))
        out.append(dict(site=site, D=5000.0 if deep else 120.0,
                        f=100.0 if deep else 500.0, th=r["th"],
                        rho=r["rho"]))
    return out


# ================= 主流程 =================

print("== M1 智能自适应标定面（M1a 站点级 + M1b 样本级）==\n")
sites, cache = load_e3_sites()
e3_names = set(cd["name"] for cd in E3_COORDS)
train_names = [s["name"] for s in sites.values()
               if s.get("g") is not None and np.isfinite(s["g"])]
print(f"训练站点 {len(train_names)}：{'、'.join(train_names)}")
Xa, ya = site_train_pool(sites)
Xb_all, yb_all, wb_all = sample_train_pool(sites)
print(f"M1a 训练点 {len(ya)} | M1b 训练点 {len(yb_all)}（含 "
      f"{sum(1 for s in sites.values() for sh in s.get('shapes', {}).values() if sh['floor'])} 个地板审查目标）")
yb_floor = sum(1 for s in sites.values() for sh in s.get('shapes', {}).values()
               if sh['floor'])

# ---- ① E3 LOO ----
print("\n① E3 192 样本 LOO 覆盖率：")
rows_loo = []
for name in e3_names:
    s = sites[name]
    Xa_d, ya_d = site_train_pool(sites, drop=name)
    ma = fit_asym(Xa_d, ya_d)
    m_pred_a = float(np.exp(ridge_pred(ma, s["x_site"][None, :])[0]))
    g_a = g_e1(s["D"]) * m_pred_a
    Xb_d, yb_d, ub_d = sample_train_pool(sites, drop=name)
    mb = fit_asym(Xb_d, yb_d, up_vec=ub_d) if len(Xb_d) >= 3 else None
    for sh in SHAPES:
        d = s["shapes"][sh]
        if mb is not None:
            xb = np.concatenate([s["x_site"], d["x_pert"]])
            g_b = g_e1(s["D"]) * float(np.exp(ridge_pred(mb,
                                                         xb[None, :])[0]))
        else:
            g_b = None
        g_min = min(g_a, g_b) if g_b else g_a
        for th, rho in zip(d["ths"],
                           [cache[f"{name}|{sh}|{al}"][1] for al in ALPHAS]):
            rows_loo.append(dict(site=name, D=s["D"], th=th, rho=rho,
                                 u1=th / g_e1(s["D"]),
                                 ua=th / g_a, ub=th / g_b if g_b
                                 else float("inf"),
                                 um=th / g_min))
for band in [(0, 1e5, "全样本"), (0, 300, "浅海"), (300, 1500, "过渡带"),
             (1500, 1e5, "深水")]:
    lo, hi, lab = band
    c1, r1, f1 = cov_of(rows_loo, "u1", lo, hi)
    ca, ra, fa = cov_of(rows_loo, "ua", lo, hi)
    cb, rb, fb = cov_of(rows_loo, "ub", lo, hi)
    cm, rm, fm = cov_of(rows_loo, "um", lo, hi)
    print(f"  {lab:<5} n={sum(1 for r in rows_loo if lo <= r['D'] < hi):>3} "
          f"| E1 {c1:.1%}({r1:.0%},fr{f1}) | M1a {ca:.1%}({ra:.0%},fr{fa}) "
          f"| M1b {cb:.1%}({rb:.0%},fr{fb}) | min {cm:.1%}({rm:.0%},fr{fm})")

# ---- ② E3 in-sample（部署协议 = 站点已标定）----
print("\n② E3 in-sample（站点标定口径）：")
rows_in = []
mb_full = fit_asym(Xb_all, yb_all, up_vec=wb_all)
ma_full = fit_asym(Xa, ya)
for name in e3_names:
    s = sites[name]
    if np.isfinite(s["g"]):
        g_a = s["g"]           # 站点标定值
    else:
        g_a = float("inf")     # 巴西：全档 ρ>0.9，任意阈值安全
    for sh in SHAPES:
        d = s["shapes"][sh]
        xb = np.concatenate([s["x_site"], d["x_pert"]])
        g_b = g_e1(s["D"]) * float(np.exp(ridge_pred(mb_full,
                                                     xb[None, :])[0]))
        g_min = min(g_a, g_b)
        for th, rho in zip(d["ths"],
                           [cache[f"{name}|{sh}|{al}"][1] for al in ALPHAS]):
            rows_in.append(dict(site=name, D=s["D"], th=th, rho=rho,
                                u1=th / g_e1(s["D"]),
                                um=th / g_min if np.isfinite(g_min)
                                else 0.0))
for band in [(0, 1e5, "全样本"), (0, 300, "浅海"), (300, 1500, "过渡带"),
             (1500, 1e5, "深水")]:
    lo, hi, lab = band
    c1, r1, f1 = cov_of(rows_in, "u1", lo, hi)
    cm, rm, fm = cov_of(rows_in, "um", lo, hi)
    print(f"  {lab:<5} | E1 {c1:.1%}({r1:.0%},fr{f1}) | "
          f"站点标定+样本级 {cm:.1%}({rm:.0%},fr{fm})")

# ---- ③ 独立审计（16 真实站点未见训练）----
print("\n③ 历史 449 样本独立审计（未见站点）：")
rows_hist = audit_rows()
audit_g = {}
for name in set(r["site"] for r in rows_hist):
    if name == "SW3e2":
        audit_g[name] = 0.758
        continue
    if name == "Munk-5000m":
        audit_g[name] = 3.335
        continue
    if name in AUDIT_COORDS:
        lon, lat = AUDIT_COORDS[name]
        z, c = ssp_from_woa(lon, lat)
        x_s = site_features(z, c)
    elif name == "W1强分层-120m":
        x_s = site_features(*ssp_shelf())
    else:
        x_s = site_features(*ssp_isovelocity(100.0))
    m_p = float(np.exp(ridge_pred(ma_full, x_s[None, :])[0]))
    audit_g[name] = m_p          # 存 m 乘子（行内乘 g_e1(D)）
for r in rows_hist:
    if r["site"] in ("SW3e2", "Munk-5000m"):
        g_a = audit_g[r["site"]]
    else:
        g_a = g_e1(r["D"]) * audit_g[r["site"]]
    r["um"] = r["th"] / (g_a * r["f"] / 500.0)
    r["u1"] = r["th"] / (g_e1(r["D"]) * r["f"] / 500.0)
c1, r1, f1 = cov_of(rows_hist, "u1")
cm, rm, fm = cov_of(rows_hist, "um")
print(f"  n={len(rows_hist)}：E1 覆盖 {c1:.1%} 复用 {r1:.0%} 假复用 {f1}"
      f" | M1a 覆盖 {cm:.1%} 复用 {rm:.0%} 假复用 {fm}")
for lo, hi, lab in [(0, 300, "浅海"), (300, 1500, "过渡带"),
                    (1500, 1e5, "深水")]:
    c1s, r1s, f1s = cov_of(rows_hist, "u1", lo, hi)
    cms, rms, fms = cov_of(rows_hist, "um", lo, hi)
    print(f"    {lab:<5} | E1 {c1s:.1%}(fr{f1s}) | M1a {cms:.1%}(fr{fms})")

# ---- ④ 安全因子 c 扫描 ----
print("\n④ 安全因子扫描（LOO 口径各段 ≥90%）：")


def scan_c(rows, key):
    """从 c=1 向下扫，第一个（最大）满足各段 ≥90% 的 c 即停。"""
    for c in np.arange(1.0, 0.40, -0.05):
        ok = True
        for lo, hi in [(0, 1e5), (0, 300), (300, 1500), (1500, 1e5)]:
            seg = [r for r in rows if lo <= r["D"] < hi]
            if not seg:
                continue
            u = np.array([r[key] for r in seg]) / c
            rho = np.array([r["rho"] for r in seg])
            m = u <= 1.0
            if m.sum() and float((rho[m] >= RHO_REQ).mean()) < 0.90:
                ok = False
        if ok:
            return float(c)
    return 0.40


c_e1 = scan_c(rows_loo, "u1")
c_m1 = scan_c(rows_loo, "um")
c_in = scan_c(rows_in, "um")
print(f"  E1 最大安全 c={c_e1:.2f} | M1(min) LOO 最大安全 c={c_m1:.2f} "
      f"| M1 in-sample 最大安全 c={c_in:.2f}")

out = dict(
    n_train_m1a=len(ya), n_train_m1b=len(yb_all),
    train_names=train_names,
    e3_loo=dict(e1=cov_of(rows_loo, "u1"), m1a=cov_of(rows_loo, "ua"),
                m1b=cov_of(rows_loo, "ub"), m1min=cov_of(rows_loo, "um"),
                e1_trans=cov_of(rows_loo, "u1", 300, 1500),
                m1a_trans=cov_of(rows_loo, "ua", 300, 1500),
                m1b_trans=cov_of(rows_loo, "ub", 300, 1500),
                m1min_trans=cov_of(rows_loo, "um", 300, 1500),
                e1_shallow=cov_of(rows_loo, "u1", 0, 300),
                m1min_shallow=cov_of(rows_loo, "um", 0, 300)),
    e3_insample=dict(e1=cov_of(rows_in, "u1"),
                     m1=cov_of(rows_in, "um"),
                     e1_trans=cov_of(rows_in, "u1", 300, 1500),
                     m1_trans=cov_of(rows_in, "um", 300, 1500)),
    audit=dict(n=len(rows_hist), e1=cov_of(rows_hist, "u1"),
               m1a=cov_of(rows_hist, "um"),
               e1_shallow=cov_of(rows_hist, "u1", 0, 300),
               m1a_shallow=cov_of(rows_hist, "um", 0, 300),
               e1_deep=cov_of(rows_hist, "u1", 1500, 1e5),
               m1a_deep=cov_of(rows_hist, "um", 1500, 1e5)),
    safety_c=dict(e1=c_e1, m1=c_m1, m1_insample=c_in),
    formula="M1a: g(x)=g_E1(D)*exp(ridge_asym(x_site)); M1b: 站点+扰动"
            "特征样本级阈值，地板形状审查目标；部署=站点标定(M1b)或"
            "新站点预测(M1a)",
)
with open(os.path.join(WORK, "m1_adaptive_surface.json"), "w",
          encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

# ---- 图 ----
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8))
ax = axs[0]
for name in train_names:
    s = sites[name]
    Xa_d, ya_d = site_train_pool(sites, drop=name)
    ma = fit_asym(Xa_d, ya_d)
    g_a = g_e1(s["D"]) * float(np.exp(ridge_pred(ma,
                                                 s["x_site"][None, :])[0]))
    ax.plot(np.log10(s["D"]), s["g"], "o", ms=9, color=TEAL,
            label="实测 Θ*（E3 ρ=0.9 反解）" if name == train_names[0]
            else None)
    ax.plot(np.log10(s["D"]), g_a, "v", ms=8, color=ORANGE,
            label="M1a LOO 预测" if name == train_names[0] else None)
    ax.annotate(name, (np.log10(s["D"]), s["g"]), fontsize=6.5,
                xytext=(3, 3), textcoords="offset points")
Dg = np.linspace(50, 5200, 300)
ax.plot(np.log10(Dg), g_e1(Dg), color=NAVY, lw=2, label="E1 台阶 g(D)")
ax.set_xlabel("log10 水深 (m)")
ax.set_ylabel("g（500 Hz 等价值，rad）")
ax.set_title("标定面：实测 vs M1a LOO 预测 vs E1 台阶")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax = axs[1]
labs, e1c_, mlc = [], [], []
for band in [(0, 300, "浅海"), (300, 1500, "过渡带"), (1500, 1e5, "深水"),
             (0, 1e5, "全样本")]:
    lo, hi, lab = band
    c1v, _, _ = cov_of(rows_loo, "u1", lo, hi)
    cmv, _, _ = cov_of(rows_loo, "um", lo, hi)
    labs.append(lab)
    e1c_.append(c1v)
    mlc.append(cmv)
xw = np.arange(len(labs))
ax.bar(xw - 0.19, e1c_, 0.36, color=NAVY, label="E1 台阶（LOO）")
ax.bar(xw + 0.19, mlc, 0.36, color=TEAL, label="M1 智能面（LOO）")
ax.axhline(0.90, color=RED, ls="--", lw=1.4, label="目标 90%")
ax.set_xticks(xw)
ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0.7, 1.05)
ax.set_ylabel("E3 样本复用覆盖率（LOO）")
ax.set_title("过渡带缺口修复")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
ax = axs[2]
ax.bar([0], [c1], 0.4, color=NAVY, label="E1 台阶")
ax.bar([1], [cm], 0.4, color=TEAL, label="M1a 智能面")
ax.axhline(0.90, color=RED, ls="--", lw=1.4, label="目标 90%")
ax.set_xticks([0, 1])
ax.set_xticklabels(["E1", "M1a"], fontsize=9)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("历史 449 样本审计覆盖率（16 站点未见训练）")
ax.set_title("独立审计（未见站点泛化）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.suptitle("M1 智能自适应标定面：环境特征 → 判据阈值", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG, "m1_adaptive_surface.png"), dpi=110)
print("\n[Done] ->", os.path.join(WORK, "m1_adaptive_surface.json"))
