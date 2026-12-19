"""STEM-FlowMM v2: Pure Generative Vision-Conditioned Crystal Flow-Matching Model.

Upgrades over v1:
- Exact Per-Species Optimal Transport (Hungarian) Riemannian Flow Matching on T^2 x R
- Multi-Scale Spectral + Patterson CoordConv Encoder (FFT 64x64 + Patterson 64x64 + Spatial 256x256)
- Auxiliary Direct Lattice Prediction Head on encoder features (sharper Bragg-peak geometry & c)
- Dropout(0.1) regularization to prevent overfitting
- Class-weighted Z multiplicity head + Bayesian log-prior Z candidate allocation
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_ATOMS = 12
Z_CLASSES = (1, 2, 4)


def wrap_torus(x):
    return torch.remainder(x + 0.5, 1.0) - 0.5


class ResBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class DualDomainEncoderV2(nn.Module):
    """Spatial+Patterson (256->8) + Spectral FFT & Patterson-Zoom CoordConv (64->8)."""

    def __init__(self, d_model=256, drop=0.08):
        super().__init__()
        self.d_model = d_model

        coords = torch.linspace(-1.0, 1.0, 64)
        ky, kx = torch.meshgrid(coords, coords, indexing="ij")
        kr = torch.sqrt(kx ** 2 + ky ** 2)
        self.register_buffer("grid_coords", torch.stack([kx, ky, kr], dim=0).unsqueeze(0))  # (1, 3, 64, 64)

        # Branch A: Spatial + Full Patterson (2, 256, 256) -> (D, 8, 8)
        self.spatial_net = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=7, stride=4, padding=3, bias=False),  # 64
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResBlock2D(32, 64, stride=2, drop=drop),
            ResBlock2D(64, 128, stride=2, drop=drop),
            ResBlock2D(128, d_model, stride=2, drop=drop),
            ResBlock2D(d_model, d_model, stride=1, drop=drop),
        )

        # Branch B: Central 64x64 FFT log-mag + Downsampled 64x64 Patterson + CoordConv (5, 64, 64) -> (D, 8, 8)
        self.spectral_net = nn.Sequential(
            ResBlock2D(5, 48, stride=2, drop=drop),   # 32
            ResBlock2D(48, 96, stride=2, drop=drop),  # 16
            ResBlock2D(96, 192, stride=2, drop=drop), # 8
            ResBlock2D(192, d_model, stride=1, drop=drop),
            ResBlock2D(d_model, d_model, stride=1, drop=drop),
        )

        self.pos_emb = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
        self.global_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )

    def _compute_spectral_and_patterson(self, img):
        x = img[:, 0]
        F2 = torch.fft.fft2(x)
        mag = torch.abs(F2)
        log_mag = torch.fft.fftshift(torch.log1p(mag), dim=(-2, -1))
        spec = log_mag[:, 96:160, 96:160]
        spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-5)
        spec = spec.unsqueeze(1)  # (B, 1, 64, 64)

        patt = torch.fft.fftshift(torch.fft.ifft2(mag ** 2).real, dim=(-2, -1))
        patt = (patt - patt.mean(dim=(-2, -1), keepdim=True)) / (patt.std(dim=(-2, -1), keepdim=True) + 1e-5)
        patt = patt.unsqueeze(1)  # (B, 1, 256, 256)
        patt_64 = F.avg_pool2d(patt, kernel_size=4, stride=4)  # (B, 1, 64, 64)
        return spec, patt, patt_64

    def forward(self, img):
        B = img.shape[0]
        spec, patt, patt_64 = self._compute_spectral_and_patterson(img)
        sp_feat = self.spatial_net(torch.cat([img, patt], dim=1))

        coords = self.grid_coords.expand(B, -1, -1, -1)
        ff_feat = self.spectral_net(torch.cat([spec, patt_64, coords], dim=1))

        sp_tok = sp_feat.flatten(2).transpose(1, 2)
        ff_tok = ff_feat.flatten(2).transpose(1, 2)
        tokens = torch.cat([sp_tok, ff_tok], dim=1) + self.pos_emb
        g = self.global_proj(torch.cat([sp_tok.mean(dim=1), ff_tok.mean(dim=1)], dim=-1))
        return tokens, g


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1))
        args = t[:, None] * freqs[None, :] * 100.0
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))


class CrystalDiTBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=8, edge_dim=13, drop=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.edge_mlp = nn.Sequential(nn.Linear(edge_dim, 64), nn.SiLU(), nn.Linear(64, n_heads))

        self.norm_x = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, d_model * 2)
        self.cross_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(drop),
        )

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 9))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, cond, img_tokens, key_pad_mask, edge_feat):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        s1, sc1, g1, sx, scx, gx, s2, sc2, g2 = self.ada(cond).chunk(9, dim=-1)

        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        qkv = self.qkv(h).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
        attn[:, :, 1:, 1:] = attn[:, :, 1:, 1:] + self.edge_mlp(edge_feat).permute(0, 3, 1, 2)
        attn = attn.masked_fill(key_pad_mask[:, None, None, :], -1e9)
        w = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, T, D)
        x = x + g1.unsqueeze(1) * self.drop(self.proj(out))

        hx = self.norm_x(x) * (1.0 + scx.unsqueeze(1)) + sx.unsqueeze(1)
        cq = self.cross_q(hx).view(B, T, H, Dh).transpose(1, 2)
        ckv = self.cross_kv(img_tokens).view(B, -1, 2, H, Dh).permute(2, 0, 3, 1, 4)
        cattn = torch.matmul(cq, ckv[0].transpose(-2, -1)) / math.sqrt(Dh)
        cw = self.drop(F.softmax(cattn, dim=-1))
        cout = torch.matmul(cw, ckv[1]).transpose(1, 2).reshape(B, T, D)
        x = x + gx.unsqueeze(1) * self.drop(self.cross_proj(cout))

        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.ffn(h2)
        return x


class STEMFlowMMV2(nn.Module):
    def __init__(self, d_model=256, n_layers=6, n_heads=8, num_elements=100, drop=0.1):
        super().__init__()
        self.d_model = d_model
        self.encoder = DualDomainEncoderV2(d_model=d_model, drop=drop * 0.8)
        self.time_emb = SinusoidalTimeEmb(d_model)

        self.elem_emb = nn.Embedding(num_elements, 32, padding_idx=0)
        self.phys_proj = nn.Linear(5, 32)
        self.form_proj = nn.Sequential(
            nn.Linear(64 * 2 + 1, 128),
            nn.SiLU(),
            nn.Linear(128, d_model),
        )

        self.z_head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(128, 3),
        )
        # Auxiliary direct lattice head (sharpens encoder Bragg-peak representations!)
        self.aux_lat_head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(128, 5),
        )

        self.cond_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.lat_in = nn.Linear(5, d_model)
        self.lat_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.atom_in = nn.Linear(86, d_model)
        self.atom_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            CrystalDiTBlock(d_model=d_model, n_heads=n_heads, edge_dim=13, drop=drop)
            for _ in range(n_layers)
        ])

        self.out_norm = nn.LayerNorm(d_model)
        self.v_lat_head = nn.Linear(d_model, 5)
        self.v_atom_head = nn.Linear(d_model, 3)

        self.register_buffer("lat_mean", torch.zeros(5))
        self.register_buffer("lat_std", torch.ones(5))
        self.register_buffer("z_scale", torch.tensor(2.0))

    def encode_elements(self, elem_ids, elem_phys):
        return torch.cat([self.elem_emb(elem_ids), self.phys_proj(elem_phys)], dim=-1)

    def encode_formula(self, red_elem_ids, red_elem_phys, red_mask):
        e = self.encode_elements(red_elem_ids, red_elem_phys)
        m = red_mask.float().unsqueeze(-1)
        cnt = m.sum(dim=1).clamp(min=1.0)
        return self.form_proj(torch.cat([(e * m).sum(dim=1) / cnt, (e * m).sum(dim=1) / 6.0, torch.log(cnt)], dim=-1))

    def predict_z_and_aux_lat(self, g_img, g_form, red_counts_sum):
        gf = torch.cat([g_img, g_form], dim=-1)
        logits = self.z_head(gf)
        z_vals = torch.tensor([1, 2, 4], device=logits.device).unsqueeze(0)
        invalid = (red_counts_sum.unsqueeze(1) * z_vals) > MAX_ATOMS
        logits = logits.masked_fill(invalid, -1e9)
        aux_lat = self.aux_lat_head(gf)
        return logits, aux_lat

    def _build_edge_features(self, f_xy, z_norm, L_norm):
        L_raw = L_norm * self.lat_std + self.lat_mean
        a = torch.exp(L_raw[:, 0].clamp(0.4, 2.7))
        b = torch.exp(L_raw[:, 1].clamp(0.4, 2.7))
        cos_g = L_raw[:, 3].clamp(-0.95, 0.95)
        sin_g = L_raw[:, 4].clamp(0.15, 1.0)

        dx = wrap_torus(f_xy[:, :, None, 0] - f_xy[:, None, :, 0])
        dy = wrap_torus(f_xy[:, :, None, 1] - f_xy[:, None, :, 1])
        dz = z_norm[:, :, None, 0] - z_norm[:, None, :, 0]
        cx = dx * a[:, None, None] + dy * (b * cos_g)[:, None, None]
        cy = dy * (b * sin_g)[:, None, None]
        r_xy = torch.sqrt(cx ** 2 + cy ** 2 + 1e-4) / 5.0
        r_3d = torch.sqrt(cx ** 2 + cy ** 2 + (dz * self.z_scale) ** 2 + 1e-4) / 5.0
        twopi = 2.0 * math.pi
        return torch.stack([
            dx, dy, dz, r_xy, r_3d,
            torch.sin(twopi * dx), torch.cos(twopi * dx),
            torch.sin(twopi * dy), torch.cos(twopi * dy),
            torch.sin(2.0 * twopi * dx), torch.cos(2.0 * twopi * dx),
            torch.sin(2.0 * twopi * dy), torch.cos(2.0 * twopi * dy),
        ], dim=-1)

    def decode_velocity(self, img_tokens, g_img, g_form, L_t, f_xy_t, z_t, t, atom_elem_ids, atom_elem_phys, atom_mask):
        B, N = atom_elem_ids.shape
        cond = self.time_emb(t) + self.cond_fuse(torch.cat([g_img, g_form], dim=-1))
        h_lat = self.lat_in(L_t).unsqueeze(1) + self.lat_type_emb

        twopi = 2.0 * math.pi
        xy_feat = torch.cat([
            fn(twopi * k * f_xy_t) for k in (1.0, 2.0, 3.0, 4.0) for fn in (torch.sin, torch.cos)
        ], dim=-1)
        e_feat = self.encode_elements(atom_elem_ids, atom_elem_phys)
        h_atom = self.atom_in(torch.cat([e_feat, xy_feat, z_t, L_t.unsqueeze(1).expand(-1, N, -1)], dim=-1)) + self.atom_type_emb

        x = torch.cat([h_lat, h_atom], dim=1)
        key_pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=x.device), ~atom_mask], dim=1)
        edge_feat = self._build_edge_features(f_xy_t, z_t, L_t)

        for blk in self.blocks:
            x = blk(x, cond, img_tokens, key_pad_mask, edge_feat)

        x = self.out_norm(x)
        v_L = self.v_lat_head(x[:, 0])
        v_F = self.v_atom_head(x[:, 1:])

        m = atom_mask.float().unsqueeze(-1)
        cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        v_F = v_F * m
        v_F = (v_F - v_F.sum(dim=1, keepdim=True) / cnt) * m
        return v_L, v_F[:, :, :2], v_F[:, :, 2:3]

    def lattice_norm_to_raw(self, L_norm):
        L = L_norm * self.lat_std + self.lat_mean
        a = torch.exp(L[:, 0].clamp(0.5, 2.6))
        b = torch.exp(L[:, 1].clamp(0.5, 2.6))
        c = torch.exp(L[:, 2].clamp(2.4, 3.5))
        gamma_deg = (torch.atan2(L[:, 4].clamp(min=0.1), L[:, 3]) * (180.0 / math.pi)).clamp(45.0, 140.0)
        return a, b, c, gamma_deg

    @torch.no_grad()
    def sample_candidates(self, img, red_elem_ids, red_elem_phys, red_mask, red_counts_sum,
                          atom_elem_ids_by_z, atom_elem_phys_by_z, atom_mask_by_z,
                          n_samples=24, n_steps=40):
        device = img.device
        img_tokens, g_img = self.encoder(img)
        g_form = self.encode_formula(red_elem_ids, red_elem_phys, red_mask)
        z_logits, _ = self.predict_z_and_aux_lat(g_img, g_form, red_counts_sum)
        z_probs = F.softmax(z_logits[0], dim=-1).cpu().numpy()

        # Allocate K samples across any valid Z with P(Z) > 0.04 (so rare Z=4 is covered!)
        valid_i = [i for i in range(3) if Z_CLASSES[i] in atom_elem_ids_by_z]
        valid_i.sort(key=lambda i: z_probs[i], reverse=True)
        z_alloc = {}
        rem = n_samples
        active = [i for i in valid_i if z_probs[i] > 0.04] or [valid_i[0]]
        for idx_pos, ci in enumerate(active):
            if idx_pos == len(active) - 1:
                z_alloc[Z_CLASSES[ci]] = max(1, rem)
            else:
                k = max(4, int(round(n_samples * float(z_probs[ci]))))
                k = min(k, rem - 4 * (len(active) - 1 - idx_pos)) if rem > 4 * len(active) else max(1, rem // len(active))
                z_alloc[Z_CLASSES[ci]] = k
                rem -= k

        all_cands = []
        dt = 1.0 / n_steps
        for z_val, K in z_alloc.items():
            if K <= 0 or z_val not in atom_elem_ids_by_z:
                continue
            a_ids = atom_elem_ids_by_z[z_val].expand(K, -1).to(device)
            a_phys = atom_elem_phys_by_z[z_val].expand(K, -1, -1).to(device)
            a_mask = atom_mask_by_z[z_val].expand(K, -1).to(device)
            itok = img_tokens.expand(K, -1, -1)
            gi = g_img.expand(K, -1)
            gf = g_form.expand(K, -1)

            L = torch.randn(K, 5, device=device)
            f_xy = torch.rand(K, MAX_ATOMS, 2, device=device)
            z_c = torch.randn(K, MAX_ATOMS, 1, device=device)
            m = a_mask.float().unsqueeze(-1)
            cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
            z_c = (z_c * m)
            z_c = (z_c - z_c.sum(dim=1, keepdim=True) / cnt) * m

            for step in range(n_steps):
                t0 = torch.full((K,), step * dt, device=device)
                vL0, vxy0, vz0 = self.decode_velocity(itok, gi, gf, L, f_xy, z_c, t0, a_ids, a_phys, a_mask)
                L_m = L + dt * vL0
                f_m = torch.remainder(f_xy + dt * vxy0, 1.0)
                z_m = z_c + dt * vz0
                t1 = torch.full((K,), (step + 1) * dt, device=device)
                vL1, vxy1, vz1 = self.decode_velocity(itok, gi, gf, L_m, f_m, z_m, t1, a_ids, a_phys, a_mask)
                L = L + 0.5 * dt * (vL0 + vL1)
                f_xy = torch.remainder(f_xy + 0.5 * dt * (vxy0 + vxy1), 1.0)
                z_c = z_c + 0.5 * dt * (vz0 + vz1)

            a, b, c, gamma_deg = self.lattice_norm_to_raw(L)
            z_off_A = (z_c[:, :, 0] * self.z_scale).cpu().numpy()
            f_xy_np = f_xy.cpu().numpy()
            a_np, b_np, c_np, g_np = a.cpu().numpy(), b.cpu().numpy(), c.cpu().numpy(), gamma_deg.cpu().numpy()
            n_at = int(a_mask[0].sum().item())

            for k in range(K):
                z_off = z_off_A[k, :n_at]
                z_off = z_off - z_off.mean()
                z_frac = (0.5 + z_off / max(float(c_np[k]), 1.0)) % 1.0
                fc3_full = [[float(f_xy_np[k, i, 0]), float(f_xy_np[k, i, 1]), float(z_frac[i])] for i in range(n_at)]
                all_cands.append({
                    "z_mult": z_val,
                    "z_prob": float(z_probs[Z_CLASSES.index(z_val)]),
                    "a": float(a_np[k]),
                    "b": float(b_np[k]),
                    "c": float(c_np[k]),
                    "alpha": 90.0,
                    "beta": 90.0,
                    "gamma": float(g_np[k]),
                    "fc3": fc3_full,
                })
        return all_cands, z_probs.tolist()
