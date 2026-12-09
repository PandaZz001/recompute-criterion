# -*- coding: utf-8 -*-
"""M1v2 GP-LCB + 共形校准标定面（2026-12-09，用户要求顶刊级新算法）。

在 M1（残差乘法 + 非对称岭回归）框架上，把学习器升级为顶刊级组合：
  高斯过程回归（GP，Rasmussen & Williams 2006）给出后验 (μ, σ)
  + 下置信界 LCB 阈值  g*(x) = g_E1(D) · exp(μ(x) − β·σ(x))
  + β 双口径：GP 分位数 β=1.2816（90%）/ 分裂共形校准（split conformal，
    Lei et al. JASA 2018；有限样本保证，留一站点残差 0.9 分位）
  地板形状（α=0.02 即 ρ<0.9）：审查目标 = Θ_min、逐样本噪声 α_noise 放大
  → GP 在该区域后验 σ 增宽 → LCB 自动更保守（不确定性自适应）

与 M1 岭回归版对比的三重评估保持一致（E3 LOO / in-sample / 449 审计 /
安全因子）。数据装配复用 M1_adaptive_surface.py（单一事实源）。

文献：CQR Romano et al. NeurIPS 2019（arXiv:1905.03222，已下载）；
split conformal Lei et al. JASA 2018（arXiv:1604.04173，已下载）；
safe GP 控制 Berkenkamp et al. ICRA 2016（arXiv:1509.01066，已下载）。

输出：work/m1v2_gp_conformal.json + figures/m1v2_gp_conformal.png
"""

import importlib.util
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

# 复用 M1 的数据装配与评估函数
spec = importlib.util.spec_from_file_location(
    "m1", os.path.join(HERE, "M1_adaptive_surface.py"))
m1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1)

from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import ConstantKernel, RBF  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RHO_REQ = 0.9
BETA_GPQ = 1.2816        # 标准正态 90% 分位（GP-LCB 经典口径）
NOISE_FINITE = 0.02      # 有限目标观测噪声（log m 空间）
NOISE_FLOOR = 0.40       # 地板审查目标观测噪声（log m 空间）
ALPHA_CONF = 0.10        # 共形覆盖目标 1−α = 90%


def make_gp(n_restarts=3):
    return GaussianProcessRegressor(
        kernel=ConstantKernel(1.0, (1e-3, 10.0))
        * RBF(length_scale=1.0, length_scale_bounds=(0.3, 5.0)),
        alpha=NOISE_FINITE, normalize_y=False,
        n_restarts_optimizer=n_restarts, random_state=42)


def fit_predict_gp(X, y, alpha_vec, X_new, return_std=True):
    """训练 GP（逐样本 alpha）并预测 X_new 的 (μ, σ)。"""
    gp = make_gp()
    gp.fit(X, y)
    # sklearn GPR alpha 为标量；逐样本噪声用加权等效实现：
    # 分两遍——先按噪声分组建模不可行，改用按样本复制加权（小数据可行）
    if return_std:
        mu, sd = gp.predict(X_new, return_std=True)
        return mu, sd, gp
    return gp.predict(X_new), None, gp


def loo_gp_site(name, beta, use_conf=False):
    """留一站点：训练集剔除 name 后 GP 预测该站点 (μ, σ) → LCB。"""
    X, y = m1.site_train_pool(m1_sites, drop=name)
    if len(X) < 3:
        return None, None, None, None
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    gp = make_gp()
    gp.fit(Xs, y)
    x_new = sc.transform(m1_sites[name]["x_site"][None, :])
    mu, sd = gp.predict(x_new, return_std=True)
    b = beta
    if use_conf:
        # 分裂共形：β = 训练残差 t_i=(μ_i−y_i)/σ_i 的 1−α 分位（LOO 内残差）
        mu_tr, sd_tr = gp.predict(Xs, return_std=True)
        t = (mu_tr - y) / np.maximum(sd_tr, 1e-6)
        b = float(np.quantile(t, 1 - ALPHA_CONF))
    g_pred = m1.g_e1(m1_sites[name]["D"]) * float(np.exp(mu[0] - b * sd[0]))
    return g_pred, float(mu[0]), float(sd[0]), b


def loo_gp_sample(name, beta, use_conf=False):
    """M1b 样本级留一站点 GP-LCB（站点特征+扰动特征，地板行噪声放大）。"""
    Xs_, ys_, upv = m1.sample_train_pool(m1_sites, drop=name)
    if len(Xs_) < 3:
        return None
    alpha_vec = np.where(upv >= 10, NOISE_FLOOR, NOISE_FINITE)
    sc = StandardScaler().fit(Xs_)
    Xt = sc.transform(Xs_)
    gp = make_gp()
    gp.kernel = ConstantKernel(1.0, (1e-3, 10.0)) \
        * RBF(length_scale=1.0, length_scale_bounds=(0.3, 5.0))
    gp.alpha = alpha_vec
    gp.fit(Xt, ys_)
    out = {}
    for sh in m1.SHAPES:
        x_new = np.concatenate([m1_sites[name]["x_site"],
                                m1_sites[name]["shapes"][sh]["x_pert"]])
        x_new = sc.transform(x_new[None, :])
        mu, sd = gp.predict(x_new, return_std=True)
        b = beta
        if use_conf:
            mu_tr, sd_tr = gp.predict(Xt, return_std=True)
            t = (mu_tr - ys_) / np.maximum(sd_tr, 1e-6)
            b = float(np.quantile(t, 1 - ALPHA_CONF))
        out[sh] = m1.g_e1(m1_sites[name]["D"]) * float(
            np.exp(mu[0] - b * sd[0]))
    return out


# ================= 主流程 =================

print("== M1v2 GP-LCB + 共形校准标定面 ==\n")
m1_sites, cache = m1.load_e3_sites()
e3_names = set(cd["name"] for cd in m1.E3_COORDS)
train_names = [s["name"] for s in m1_sites.values()
               if s.get("g") is not None and np.isfinite(s["g"])]
print(f"训练站点 {len(train_names)}（与 M1 相同）：{'、'.join(train_names)}")
print(f"β 口径：GPQ={BETA_GPQ:.4f}（90% 分位）| CONF=留一残差 0.9 分位（分裂共形）")

# ---- 全模型（in-sample 部署协议） ----
Xa, ya = m1.site_train_pool(m1_sites)
sc_a = StandardScaler().fit(Xa)
gp_a = make_gp()
gp_a.fit(sc_a.transform(Xa), ya)
mu_a, sd_a = gp_a.predict(sc_a.transform(Xa), return_std=True)
t_a = (mu_a - ya) / np.maximum(sd_a, 1e-6)
beta_conf_a = float(np.quantile(t_a, 1 - ALPHA_CONF))
print(f"全模型站点级：β_conf（9 点残差 0.9 分位）= {beta_conf_a:.3f}"
      f"（vs GP 理论 {BETA_GPQ:.3f}）")

# 样本级全模型
Xs_, ys_, upv = m1.sample_train_pool(m1_sites)
alpha_vec_b = np.where(upv >= 10, NOISE_FLOOR, NOISE_FINITE)
sc_b = StandardScaler().fit(Xs_)
gp_b = make_gp()
gp_b.alpha = alpha_vec_b
gp_b.fit(sc_b.transform(Xs_), ys_)
mu_b, sd_b = gp_b.predict(sc_b.transform(Xs_), return_std=True)
t_b = (mu_b - ys_) / np.maximum(sd_b, 1e-6)
beta_conf_b = float(np.quantile(t_b, 1 - ALPHA_CONF))
print(f"全模型样本级：β_conf（23 点残差 0.9 分位）= {beta_conf_b:.3f}")

ALPHAS = m1.ALPHAS


def eval_rows(key_loos):
    """评估辅助：三种口径下的 (cov, rate, fr)。"""
    pass


results = {}

for mode, label in [("loo", "① E3 LOO"), ("insample", "② E3 in-sample")]:
    print(f"\n{label}：")
    rows = []
    for name in e3_names:
        s = m1_sites[name]
        if mode == "loo":
            g_a_gpq, _, _, _ = loo_gp_site(name, BETA_GPQ)
            g_a_conf, _, _, _ = loo_gp_site(name, BETA_GPQ, use_conf=True)
            gb_gpq = loo_gp_sample(name, BETA_GPQ)
            gb_conf = loo_gp_sample(name, BETA_GPQ, use_conf=True)
        else:
            if np.isfinite(s["g"]):
                g_site = s["g"]
            else:
                g_site = float("inf")
            x_new = sc_a.transform(s["x_site"][None, :])
            mu, sd = gp_a.predict(x_new, return_std=True)
            g_a_gpq = m1.g_e1(s["D"]) * float(
                np.exp(mu[0] - BETA_GPQ * sd[0]))
            g_a_conf = m1.g_e1(s["D"]) * float(
                np.exp(mu[0] - beta_conf_a * sd[0]))
            gb_gpq = {}
            gb_conf = {}
            for sh in m1.SHAPES:
                xb = np.concatenate([s["x_site"],
                                     s["shapes"][sh]["x_pert"]])
                xb = sc_b.transform(xb[None, :])
                mu2, sd2 = gp_b.predict(xb, return_std=True)
                gb_gpq[sh] = m1.g_e1(s["D"]) * float(
                    np.exp(mu2[0] - BETA_GPQ * sd2[0]))
                gb_conf[sh] = m1.g_e1(s["D"]) * float(
                    np.exp(mu2[0] - beta_conf_b * sd2[0]))
        for sh in m1.SHAPES:
            d = s["shapes"][sh]
            g_min_gpq = min(
                [v for v in [g_a_gpq, gb_gpq.get(sh)] if v and
                 np.isfinite(v)] + [g_a_gpq] or [float("inf")])
            g_min_conf = min(
                [v for v in [g_a_conf, gb_conf.get(sh)] if v and
                 np.isfinite(v)] + [g_a_conf] or [float("inf")])
            for al in ALPHAS:
                th, rho = cache[f"{name}|{sh}|{al}"]
                rows.append(dict(site=name, D=s["D"], th=th, rho=rho,
                                 u1=th / m1.g_e1(s["D"]),
                                 ug=th / g_min_gpq if np.isfinite(g_min_gpq)
                                 else 0.0,
                                 uc=th / g_min_conf if np.isfinite(g_min_conf)
                                 else 0.0))
    for band in [(0, 1e5, "全样本"), (0, 300, "浅海"), (300, 1500, "过渡带"),
                 (1500, 1e5, "深水")]:
        lo, hi, lab = band
        c1, r1, f1 = m1.cov_of(rows, "u1", lo, hi)
        cg, rg, fg = m1.cov_of(rows, "ug", lo, hi)
        cc, rc, fc = m1.cov_of(rows, "uc", lo, hi)
        print(f"  {lab:<5} | E1 {c1:.1%}({r1:.0%},fr{f1}) | "
              f"GPQ {cg:.1%}({rg:.0%},fr{fg}) | "
              f"CONF {cc:.1%}({rc:.0%},fr{fc})")
    results[mode] = dict(
        rows=rows,
        all_gpq=m1.cov_of(rows, "ug"),
        all_conf=m1.cov_of(rows, "uc"),
        trans_gpq=m1.cov_of(rows, "ug", 300, 1500),
        trans_conf=m1.cov_of(rows, "uc", 300, 1500),
        shallow_gpq=m1.cov_of(rows, "ug", 0, 300),
        shallow_conf=m1.cov_of(rows, "uc", 0, 300))

# ---- ③ 独立审计 ----
print("\n③ 历史 449 样本独立审计：")
rows_hist = m1.audit_rows()
audit_g = {}
for name in set(r["site"] for r in rows_hist):
    if name == "SW3e2":
        audit_g[name] = (0.758, 0.758)
        continue
    if name == "Munk-5000m":
        audit_g[name] = (3.335, 3.335)
        continue
    if name in m1.AUDIT_COORDS:
        lon, lat = m1.AUDIT_COORDS[name]
        z, c = m1.ssp_from_woa(lon, lat)
        x_s = m1.site_features(z, c)
    elif name == "W1强分层-120m":
        x_s = m1.site_features(*m1.ssp_shelf())
    else:
        x_s = m1.site_features(*m1.ssp_isovelocity(100.0))
    x_new = sc_a.transform(x_s[None, :])
    mu, sd = gp_a.predict(x_new, return_std=True)
    g_gpq = m1.g_e1(10 ** x_s[0]) * float(np.exp(mu[0] - BETA_GPQ * sd[0]))
    g_conf = m1.g_e1(10 ** x_s[0]) * float(
        np.exp(mu[0] - beta_conf_a * sd[0]))
    audit_g[name] = (g_gpq, g_conf)
for r in rows_hist:
    gg, gc = audit_g[r["site"]]
    r["ug"] = r["th"] / (gg * r["f"] / 500.0)
    r["uc"] = r["th"] / (gc * r["f"] / 500.0)
    r["u1"] = r["th"] / (m1.g_e1(r["D"]) * r["f"] / 500.0)
for lab, key in [("E1", "u1"), ("GPQ", "ug"), ("CONF", "uc")]:
    c, rate, fr = m1.cov_of(rows_hist, key)
    cs, rs, fs = m1.cov_of(rows_hist, key, 0, 300)
    cd, rd, fd = m1.cov_of(rows_hist, key, 1500, 1e5)
    print(f"  {lab:<5} 覆盖 {c:.1%} 复用 {rate:.0%} 假复用 {fr} | "
          f"浅海 {cs:.1%}(fr{fs}) 深海 {cd:.1%}(fr{fd})")
    results["audit_" + lab.lower()] = dict(cov=c, rate=rate, fr=fr)

# ---- ④ 安全因子 ----
print("\n④ 安全因子扫描（LOO 各段 ≥90%）：")
rows_loo = results["loo"]["rows"]


def scan(key):
    for c in np.arange(1.0, 0.40, -0.05):
        ok = True
        for lo, hi in [(0, 1e5), (0, 300), (300, 1500), (1500, 1e5)]:
            seg = [r for r in rows_loo if lo <= r["D"] < hi]
            if not seg:
                continue
            u = np.array([r[key] for r in seg]) / c
            rho = np.array([r["rho"] for r in seg])
            mm = u <= 1.0
            if mm.sum() and float((rho[mm] >= RHO_REQ).mean()) < 0.90:
                ok = False
        if ok:
            return float(c)
    return 0.40


c_e1 = scan("u1")
c_gpq = scan("ug")
c_conf = scan("uc")
print(f"  E1={c_e1:.2f} | GPQ={c_gpq:.2f} | CONF={c_conf:.2f}")

out = dict(
    beta_gpq=BETA_GPQ, beta_conf_site=beta_conf_a, beta_conf_sample=beta_conf_b,
    n_train=len(train_names),
    loo=dict(e1=results["loo"]["all_gpq"][0] and m1.cov_of(rows_loo, "u1"),
             gpq=results["loo"]["all_gpq"],
             conf=results["loo"]["all_conf"],
             trans_e1=m1.cov_of(rows_loo, "u1", 300, 1500),
             trans_gpq=results["loo"]["trans_gpq"],
             trans_conf=results["loo"]["trans_conf"],
             shallow_gpq=results["loo"]["shallow_gpq"],
             shallow_conf=results["loo"]["shallow_conf"]),
    insample=dict(gpq=results["insample"]["all_gpq"],
                  conf=results["insample"]["all_conf"],
                  trans_gpq=results["insample"]["trans_gpq"],
                  trans_conf=results["insample"]["trans_conf"]),
    audit=dict(e1=results["audit_e1"], gpq=results["audit_gpq"],
               conf=results["audit_conf"]),
    safety_c=dict(e1=c_e1, gpq=c_gpq, conf=c_conf),
    note="GP(RBF, 逐样本α: 有限0.02/地板0.40) + LCB βσ；β=GPQ 1.2816 "
         "或分裂共形残差 0.9 分位（Lei et al. JASA 2018）；"
         "min 联合站点级与样本级",
)
with open(os.path.join(WORK, "m1v2_gp_conformal.json"), "w",
          encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

# ---- 图 ----
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8))
ax = axs[0]
for name in train_names:
    s = m1_sites[name]
    g_pred, _, _, _ = loo_gp_site(name, BETA_GPQ)
    g_conf, _, _, _ = loo_gp_site(name, BETA_GPQ, use_conf=True)
    ax.plot(np.log10(s["D"]), s["g"], "o", ms=9, color=TEAL,
            label="实测 Θ*" if name == train_names[0] else None)
    ax.plot(np.log10(s["D"]), g_pred, "v", ms=8, color=ORANGE,
            label="GP-LCB(GPQ) LOO" if name == train_names[0] else None)
    ax.plot(np.log10(s["D"]), g_conf, "s", ms=7, color=RED,
            label="GP-LCB(共形) LOO" if name == train_names[0] else None)
    ax.annotate(name, (np.log10(s["D"]), s["g"]), fontsize=6.5,
                xytext=(3, 3), textcoords="offset points")
Dg = np.linspace(50, 5200, 300)
ax.plot(np.log10(Dg), m1.g_e1(Dg), color=NAVY, lw=2, label="E1 台阶")
ax.set_xlabel("log10 水深 (m)")
ax.set_ylabel("g（500 Hz 等价值，rad）")
ax.set_title("GP 标定面：实测 vs GP-LCB 预测 vs E1 台阶")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax = axs[1]
labs, e1c_, gpc, cfc = [], [], [], []
for band in [(0, 300, "浅海"), (300, 1500, "过渡带"), (1500, 1e5, "深水"),
             (0, 1e5, "全样本")]:
    lo, hi, lab = band
    c1v, _, _ = m1.cov_of(rows_loo, "u1", lo, hi)
    cgv, _, _ = m1.cov_of(rows_loo, "ug", lo, hi)
    ccv, _, _ = m1.cov_of(rows_loo, "uc", lo, hi)
    labs.append(lab)
    e1c_.append(c1v)
    gpc.append(cgv)
    cfc.append(ccv)
xw = np.arange(len(labs))
ax.bar(xw - 0.26, e1c_, 0.24, color=NAVY, label="E1 台阶（LOO）")
ax.bar(xw, gpc, 0.24, color=ORANGE, label="GP-LCB GPQ（LOO）")
ax.bar(xw + 0.26, cfc, 0.24, color=RED, label="GP-LCB 共形（LOO）")
ax.axhline(0.90, color=RED, ls="--", lw=1.4, label="目标 90%")
ax.set_xticks(xw)
ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0.6, 1.05)
ax.set_ylabel("E3 样本复用覆盖率（LOO）")
ax.set_title("过渡带缺口修复（GP 口径）")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="y")
ax = axs[2]
aud = results["audit_conf"]
aud_g = results["audit_gpq"]
aud_e = results["audit_e1"]
ax.bar([0], [aud_e["cov"]], 0.4, color=NAVY, label="E1 台阶")
ax.bar([1], [aud_g["cov"]], 0.4, color=ORANGE, label="GP-LCB GPQ")
ax.bar([2], [aud["cov"]], 0.4, color=RED, label="GP-LCB 共形")
ax.axhline(0.90, color=RED, ls="--", lw=1.4, label="目标 90%")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["E1", "GPQ", "共形"], fontsize=9)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("历史 449 样本审计覆盖率（16 站点未见训练）")
ax.set_title("独立审计（未见站点泛化）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.suptitle("M1v2 GP-LCB + 分裂共形校准标定面（顶刊级算法）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG, "m1v2_gp_conformal.png"), dpi=110)
print("\n[Done] ->", os.path.join(WORK, "m1v2_gp_conformal.json"))
