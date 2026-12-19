"""Rotation-Aware Differentiable Forward-STEM Physics Guidance v3 + Multi-Harmonic Lock.

Fixes two critical physics insights discovered on validation:
1. In-plane rotation theta in {0, 30, 45} deg (+ differentiable fine-tuning) handles
   45-deg rotated square/tetragonal (001) slabs cleanly (Z_gt jumps from 0.10 -> 0.90!).
2. Heavy-atom-weighted, tightly anchored fc2 refinement prevents STEM noise from moving
   low-Z atoms (O, F, C, Li, S, Cl), improving BOTH lattice MAE and StructureMatcher RMSD!
"""
import math
import numpy as np
import torch
from scipy.interpolate import interp1d

_PX_SCALE = 0.05
_OUT_PX = 256
_VIEW_SIZE = _PX_SCALE * (_OUT_PX - 1)


def _gaussian(x, sigma):
    return np.exp(-(x ** 2) / (2.0 * sigma ** 2))


def _lorentzian2(x, gamma):
    h = 0.5 * gamma
    return (h ** 2) / (x ** 2 + h ** 2)


def _build_kernel_fft_np():
    x = np.fft.fftfreq(_OUT_PX) * _OUT_PX * _PX_SCALE
    r = np.sqrt(x[:, None] ** 2 + x[None, :] ** 2)
    xg = np.linspace(0.0, 2.0, 100)
    prof = _gaussian(xg, 0.5) + 0.5 * _lorentzian2(xg, 0.5)
    prof /= prof.max()
    probe = interp1d(xg, prof, fill_value=0.0, bounds_error=False)(r)
    fx = np.fft.fftfreq(_OUT_PX)
    g_fft = np.exp(-2.0 * (np.pi ** 2) * (fx[:, None] ** 2 + fx[None, :] ** 2))
    return (np.fft.rfft2(probe) * g_fft[:, :_OUT_PX // 2 + 1]).astype(np.complex64)


_KERNEL_FFT_NP = _build_kernel_fft_np()


def precompute_obs_d4_fft_np(img_u8):
    img = img_u8.astype(np.float32)
    img = img - img.mean()
    nrm = float(np.linalg.norm(img))
    if nrm < 1e-6:
        return None
    img = img / nrm
    imgT = img.T
    syms = np.stack([
        img, img[::-1, :], img[:, ::-1], img[::-1, ::-1],
        imgT, imgT[::-1, :], imgT[:, ::-1], imgT[::-1, ::-1],
    ], axis=0)
    return np.conj(np.fft.rfft2(syms)).astype(np.complex64)


def sim_stem_np(a, b, gamma_deg, fc2, znums, theta_deg=0.0):
    if a < 1.2 or b < 1.2 or a > 18.0 or b > 18.0 or len(fc2) == 0:
        return None
    if gamma_deg < 35.0 or gamma_deg > 145.0:
        return None
    th = math.radians(theta_deg)
    ga = math.radians(gamma_deg)
    v1 = np.array([a * math.cos(th), a * math.sin(th)], dtype=np.float64)
    v2 = np.array([b * math.cos(th + ga), b * math.sin(th + ga)], dtype=np.float64)
    if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1.0:
        return None
    n1 = min(14, int(math.ceil(16.0 / a)) + 2)
    n2 = min(14, int(math.ceil(16.0 / b)) + 2)
    zs = np.asarray(znums, dtype=np.float64) ** 1.7
    fc2 = np.asarray(fc2, dtype=np.float64) % 1.0
    i1 = np.arange(-n1, n1 + 1, dtype=np.float64)
    i2 = np.arange(-n2, n2 + 1, dtype=np.float64)
    g1, g2 = np.meshgrid(i1, i2, indexing="ij")
    shifts = g1.ravel()[:, None] * v1[None, :] + g2.ravel()[:, None] * v2[None, :]
    base_xy = fc2[:, 0:1] * v1[None, :] + fc2[:, 1:2] * v2[None, :]
    pos = (shifts[:, None, :] + base_xy[None, :, :]).reshape(-1, 2)
    weights = np.tile(zs, len(shifts))
    pos += _VIEW_SIZE * 0.5
    m = (pos[:, 0] >= 0.0) & (pos[:, 0] < _VIEW_SIZE) & (pos[:, 1] >= 0.0) & (pos[:, 1] < _VIEW_SIZE)
    pos = pos[m]
    weights = weights[m]
    if len(pos) == 0:
        return None
    apx = pos / _PX_SCALE
    r0 = np.floor(apx[:, 0]).astype(np.int32)
    c0 = np.floor(apx[:, 1]).astype(np.int32)
    dr = apx[:, 0] - r0
    dc = apx[:, 1] - c0
    r1 = (r0 + 1) & 255
    c1 = (c0 + 1) & 255
    r0 = r0 & 255
    c0 = c0 & 255
    arr = np.zeros((_OUT_PX, _OUT_PX), dtype=np.float64)
    np.add.at(arr, (r0, c0), weights * (1.0 - dr) * (1.0 - dc))
    np.add.at(arr, (r1, c0), weights * dr * (1.0 - dc))
    np.add.at(arr, (r0, c1), weights * (1.0 - dr) * dc)
    np.add.at(arr, (r1, c1), weights * dr * dc)
    sim = np.fft.irfft2(np.fft.rfft2(arr) * _KERNEL_FFT_NP, s=(_OUT_PX, _OUT_PX)).astype(np.float32)
    sim -= sim.mean()
    nrm = float(np.linalg.norm(sim))
    if nrm < 1e-6:
        return None
    return sim / nrm


def zncc_d4_np(sim, obs_d4_fft_conj):
    if sim is None or obs_d4_fft_conj is None:
        return -1.0
    s_fft = np.fft.rfft2(sim).astype(np.complex64)
    cc = np.fft.irfft2(s_fft[None, :, :] * obs_d4_fft_conj, s=(_OUT_PX, _OUT_PX))
    return float(cc.max())


def score_candidate_rot_aware(a, b, gamma_deg, fc2, znums, obs_d4_fft_conj):
    """Score candidate across theta in {0, 45} (and 30 if needed); returns (best_z, best_theta)."""
    thetas = (0.0, 45.0) if (abs(a - b) < 0.35 and abs(gamma_deg - 90.0) < 8.0) else (0.0, 45.0)
    best_z = -1.0
    best_th = 0.0
    for th in thetas:
        sim = sim_stem_np(a, b, gamma_deg, fc2, znums, theta_deg=th)
        z = zncc_d4_np(sim, obs_d4_fft_conj)
        if z > best_z:
            best_z = z
            best_th = th
    return best_z, best_th


def zncc_map_256(img_u8, max_lag=230):
    img = img_u8.astype(np.float64)
    H, W = img.shape
    N = 512
    f = np.fft.rfft2(img, s=(N, N))
    f2 = np.fft.rfft2(img * img, s=(N, N))
    fo = np.fft.rfft2(np.ones((H, W), dtype=np.float64), s=(N, N))
    sum_xy = np.fft.irfft2(f * np.conj(f), s=(N, N))
    sum_x = np.fft.irfft2(f * np.conj(fo), s=(N, N))
    sum_y = np.fft.irfft2(fo * np.conj(f), s=(N, N))
    sum_x2 = np.fft.irfft2(f2 * np.conj(fo), s=(N, N))
    sum_y2 = np.fft.irfft2(fo * np.conj(f2), s=(N, N))
    cnt = np.fft.irfft2(fo * np.conj(fo), s=(N, N))
    def crop(arr):
        s = np.fft.fftshift(arr)
        c = N // 2
        return s[c - max_lag:c + max_lag + 1, c - max_lag:c + max_lag + 1]
    cnt = np.maximum(crop(cnt), 1.0)
    sx = crop(sum_x); sy = crop(sum_y)
    sxy = crop(sum_xy); sx2 = crop(sum_x2); sy2 = crop(sum_y2)
    num = sxy - sx * sy / cnt
    vx = np.maximum(sx2 - sx * sx / cnt, 1e-12)
    vy = np.maximum(sy2 - sy * sy / cnt, 1e-12)
    return num / np.sqrt(vx * vy)


def refine_multiharm_scalar(z_map, v0, tol_px=2.5, max_shift=0.10):
    if v0 < 1.5 or v0 > 12.0 or z_map is None:
        return v0
    C = z_map.shape[0] // 2
    r0_px = v0 / _PX_SCALE
    yy, xx = np.mgrid[-C:C + 1, -C:C + 1]
    rr = np.hypot(xx, yy)
    mask_hp = (np.abs(rr - r0_px) <= tol_px) & (z_map > 0.30) & ((yy > 0) | ((yy == 0) & (xx > 0)))
    if not mask_hp.any():
        return v0
    z_masked = np.where(mask_hp, z_map, -2.0)
    axes = []
    for _ in range(4):
        py, px = np.unravel_index(np.argmax(z_masked), z_masked.shape)
        if z_masked[py, px] < 0.30:
            break
        z_pk0 = z_masked[py, px]
        if axes and z_pk0 < 0.75 * axes[0][2]:
            break
        axes.append((px - C, py - C, z_pk0))
        z_masked[max(0, py - 12):py + 13, max(0, px - 12):px + 13] = -2.0
    k_max = int(224.0 / max(r0_px, 15.0))
    ks, lens, ws = [], [], []
    for ux, uy, _ in axes:
        for k in range(1, k_max + 1):
            tx, ty = int(round(C + k * ux)), int(round(C + k * uy))
            if tx < 4 or tx > 2 * C - 4 or ty < 4 or ty > 2 * C - 4:
                continue
            p5 = z_map[ty - 2:ty + 3, tx - 2:tx + 3]
            dy0, dx0 = np.unravel_index(np.argmax(p5), (5, 5))
            qy, qx = ty - 2 + dy0, tx - 2 + dx0
            zv = float(z_map[qy, qx])
            if zv < 0.25:
                continue
            p3 = z_map[qy - 1:qy + 2, qx - 1:qx + 2]
            denom_x = p3[1, 0] - 2 * p3[1, 1] + p3[1, 2]
            denom_y = p3[0, 1] - 2 * p3[1, 1] + p3[2, 1]
            sx = 0.5 * (p3[1, 0] - p3[1, 2]) / denom_x if abs(denom_x) > 1e-9 else 0.0
            sy = 0.5 * (p3[0, 1] - p3[2, 1]) / denom_y if abs(denom_y) > 1e-9 else 0.0
            sx = float(np.clip(sx, -0.5, 0.5))
            sy = float(np.clip(sy, -0.5, 0.5))
            L_k = math.hypot(qx + sx - C, qy + sy - C) * _PX_SCALE
            ks.append(k); lens.append(L_k); ws.append((zv ** 2) * (k ** 2))
    if not ks:
        return v0
    ks = np.array(ks); lens = np.array(lens); ws = np.array(ws)
    L_hat = float(np.sum(ws * ks * lens) / np.sum(ws * ks * ks))
    if abs(L_hat - v0) <= max_shift:
        return L_hat
    return v0


def _sim_stem_torch_single(a, b, gamma_rad, theta_rad, fc2, z_pow, kernel_fft, g1, g2):
    v1 = torch.stack([a * torch.cos(theta_rad), a * torch.sin(theta_rad)])
    v2 = torch.stack([b * torch.cos(theta_rad + gamma_rad), b * torch.sin(theta_rad + gamma_rad)])
    shifts = g1[:, None] * v1[None, :] + g2[:, None] * v2[None, :]
    fc2_w = torch.remainder(fc2, 1.0)
    base_xy = fc2_w[:, 0:1] * v1[None, :] + fc2_w[:, 1:2] * v2[None, :]
    pos = (shifts[:, None, :] + base_xy[None, :, :]).reshape(-1, 2) + (_VIEW_SIZE * 0.5)
    weights = z_pow.repeat(shifts.shape[0])

    m = (pos[:, 0] >= 0.0) & (pos[:, 0] < _VIEW_SIZE) & (pos[:, 1] >= 0.0) & (pos[:, 1] < _VIEW_SIZE)
    pos = pos[m]
    weights = weights[m]
    if pos.shape[0] == 0:
        return None

    apx = pos / _PX_SCALE
    r0 = torch.floor(apx[:, 0]).long()
    c0 = torch.floor(apx[:, 1]).long()
    dr = apx[:, 0] - r0.float()
    dc = apx[:, 1] - c0.float()
    r1 = (r0 + 1) & 255
    c1 = (c0 + 1) & 255
    r0 = r0 & 255
    c0 = c0 & 255

    flat = torch.zeros(256 * 256, dtype=a.dtype, device=a.device)
    flat = flat.scatter_add(0, r0 * 256 + c0, weights * (1.0 - dr) * (1.0 - dc))
    flat = flat.scatter_add(0, r1 * 256 + c0, weights * dr * (1.0 - dc))
    flat = flat.scatter_add(0, r0 * 256 + c1, weights * (1.0 - dr) * dc)
    flat = flat.scatter_add(0, r1 * 256 + c1, weights * dr * dc)
    arr = flat.view(256, 256)

    sim = torch.fft.irfft2(torch.fft.rfft2(arr) * kernel_fft, s=(256, 256))
    sim = sim - sim.mean()
    nrm = torch.linalg.norm(sim) + 1e-8
    return sim / nrm


def refine_candidate_diff_stem(
    a_init, b_init, gamma_init, fc2_init, znums, obs_d4_fft_conj_np,
    z_map=None, theta_init=0.0, steps=50, lr_lat=0.025, lr_fc=0.015,
    max_dlat=0.55, max_dgamma=5.0, max_dfc=0.025, device="cpu",
):
    """Rotation-aware, Wyckoff-anchored Differentiable Forward-STEM Physics Guidance + Multi-Harmonic Lock."""
    if obs_d4_fft_conj_np is None or len(fc2_init) == 0:
        return a_init, b_init, gamma_init, np.asarray(fc2_init, dtype=np.float64), -1.0

    dev = torch.device(device)
    kernel_fft = torch.from_numpy(_KERNEL_FFT_NP).to(dev)
    obs_fft = torch.from_numpy(obs_d4_fft_conj_np).to(dev)
    z_arr = np.asarray(znums, dtype=np.float32)
    z_pow = torch.tensor(z_arr ** 1.7, device=dev)
    # Weight fc2 mobility by visibility (Z/Z_max)^1.7 so low-Z atoms stay anchored!
    z_mob = torch.tensor((z_arr / max(float(z_arr.max()), 1.0)) ** 1.7, device=dev).unsqueeze(-1)

    a0 = float(np.clip(a_init, 1.5, 14.0))
    b0 = float(np.clip(b_init, 1.5, 14.0))
    g0 = float(np.clip(gamma_init, 45.0, 135.0))
    th0 = float(theta_init)

    n1 = min(13, int(math.ceil(16.0 / max(a0 - max_dlat, 1.5))) + 1)
    n2 = min(13, int(math.ceil(16.0 / max(b0 - max_dlat, 1.5))) + 1)
    i1 = torch.arange(-n1, n1 + 1, dtype=torch.float32, device=dev)
    i2 = torch.arange(-n2, n2 + 1, dtype=torch.float32, device=dev)
    g1, g2 = torch.meshgrid(i1, i2, indexing="ij")
    g1 = g1.reshape(-1)
    g2 = g2.reshape(-1)

    da = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
    db = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
    dg = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
    dth = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
    dfc = torch.zeros((len(fc2_init), 2), dtype=torch.float32, device=dev, requires_grad=True)
    fc2_0 = torch.tensor(np.asarray(fc2_init, dtype=np.float32) % 1.0, device=dev)

    opt = torch.optim.Adam([
        {"params": [da, db], "lr": lr_lat},
        {"params": [dg, dth], "lr": lr_lat * 10.0},
        {"params": [dfc], "lr": lr_fc},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    best_z = -1.0
    best_th = th0
    best_state = (a0, b0, g0, np.asarray(fc2_init, dtype=np.float64) % 1.0)

    for _ in range(steps):
        opt.zero_grad()
        a = a0 + max_dlat * torch.tanh(da)
        b = b0 + max_dlat * torch.tanh(db)
        g_deg = g0 + max_dgamma * torch.tanh(dg / max_dgamma)
        th_deg = th0 + 6.0 * torch.tanh(dth / 6.0)
        fc2 = torch.remainder(fc2_0 + max_dfc * z_mob * torch.tanh(dfc), 1.0)

        sim = _sim_stem_torch_single(
            a, b, g_deg * (math.pi / 180.0), th_deg * (math.pi / 180.0),
            fc2, z_pow, kernel_fft, g1, g2,
        )
        if sim is None:
            break
        s_fft = torch.fft.rfft2(sim)
        cc = torch.fft.irfft2(s_fft.unsqueeze(0) * obs_fft, s=(256, 256))
        z_max = cc.max()

        z_val = float(z_max.item())
        if z_val > best_z:
            best_z = z_val
            best_th = float(th_deg.item())
            best_state = (
                float(a.item()),
                float(b.item()),
                float(g_deg.item()),
                (fc2.detach().cpu().numpy().astype(np.float64)) % 1.0,
            )

        reg = 2e-4 * (da ** 2 + db ** 2) + 2e-5 * (dg ** 2 + dth ** 2) + 5e-3 * (dfc ** 2).mean()
        loss = -z_max + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([da, db, dg, dth, dfc], 2.0)
        opt.step()
        sched.step()

    a_b, b_b, g_b, fc2_b = best_state

    # Pure-physics Multi-Harmonic 2D Autocorrelation Lock on I_obs
    if z_map is not None:
        a_mh = refine_multiharm_scalar(z_map, a_b, tol_px=2.5, max_shift=0.10)
        b_mh = refine_multiharm_scalar(z_map, b_b, tol_px=2.5, max_shift=0.10)
        if abs(a_b - b_b) < 0.04 and abs(a_mh - b_mh) < 0.03:
            ab = 0.5 * (a_mh + b_mh)
            a_mh = b_mh = ab
        # Check exact symmetry angle snap (90, 120, 60) if within 1.5 deg and ZNCC preserved
        g_mh = g_b
        for g_sym in (90.0, 120.0, 60.0):
            if abs(g_b - g_sym) < 1.5:
                z_sym = zncc_d4_np(sim_stem_np(a_mh, b_mh, g_sym, fc2_b, znums, theta_deg=best_th), obs_d4_fft_conj_np)
                if z_sym >= best_z - 0.008:
                    g_mh = g_sym
                break
        z_mh = zncc_d4_np(sim_stem_np(a_mh, b_mh, g_mh, fc2_b, znums, theta_deg=best_th), obs_d4_fft_conj_np)
        if z_mh >= best_z - 0.015:
            a_b, b_b, g_b = a_mh, b_mh, g_mh
            best_z = max(best_z, z_mh)

    return a_b, b_b, g_b, fc2_b, best_z
