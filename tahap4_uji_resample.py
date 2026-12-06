"""
TAHAP 4 - UJI RESAMPLING SAMPLER VAL/TEST: N = 20 vs N = 1 (6 Des 2026)
=====================================================================================================

File BARU dan BERDIRI SENDIRI: tidak mengimpor skrip lama mana pun (data_loader, run_diffputer, run_usulan*,
metode_usulan*). Semua bagian (data, jaringan, M-step, E-step, sampler, metrik) ditulis ulang di sini, dengan
logika dan URUTAN ANGKA ACAK yang sama dengan metode_usulan_cls_v2.py --no_plr --ema 0.999, sehingga
training (bobot jaringan & isian E-step) identik dengan skrip lama untuk seed yang sama.

PERTANYAAN yang dijawab
    Dengan target-aware masking, fitur teramati masuk BERSIH ke denoiser saat prediksi val/test, sehingga loop
    resampling gaya RePaint (Lugmayr dkk., CVPR 2022; dipakai DiffPuter, 20x per langkah) secara teori tidak lagi
    diperlukan di val/test. Apakah N = 1 memberi hasil yang sama dengan N = 20?
    -> Bila sama, val/test cukup N = 1 (sekitar 20x lebih cepat). E-step TRAIN tidak disentuh (tetap N = 20).

METODE (fondasi "A1", semua komponen di luar denoiser sudah dikunci)
    - DiffPuter (Zhang dkk., ICLR 2025): EM; M-step = latih denoiser EDM, E-step = isi ulang sel bolong train
      dengan rata-rata --num_trials sampel (sampler full noise + penimpaan + resampling, cara DiffPuter).
    - y sebagai kolom di dalam diffusion: train y teramati, val/test y ditebak.
    - Target-aware masking p = 0.5 per baris + penanda c sebagai input jaringan; loss hanya di sel c = 1.
    - Bobot y: lambda = 10. Regresi: MSE (EDM). Klasifikasi: one-hot {0,1}, logit -> softmax -> cross-entropy.
    - EMA bobot jaringan (default 0.999). Warm start opsional (--warm_start, default mati).
    - Denoiser = MLP DiffPuter asli + input penanda c (TANPA PLR).
    - Cara baca prediksi: "akhir" x iterasi EM terakhir
        klasifikasi : rata-rata softmax di langkah sampling TERAKHIR atas --num_trials lintasan -> argmax
        regresi     : rata-rata nilai y sampel akhir atas --num_trials lintasan

ALUR
    1. Latih EM (--max_iter iterasi) SEKALI -> checkpoint iterasi terakhir.
    2. Model yang SAMA dievaluasi di val & test untuk tiap N di --resample_uji (default 1 20), masing-masing diulang
       --ulang kali (default 2) dengan seed sampling berbeda. Ulangan dipakai menaksir DERAU sampling, supaya
       selisih N = 20 vs N = 1 bisa dinilai "berarti" atau "sekadar derau".
    3. Ringkasan + saran keputusan (berdasarkan VAL). Test hanya dilaporkan.
    Dengan --hanya_eval, langkah 1 dilewati (checkpoint run sebelumnya dipakai) -> bisa menguji N lain tanpa latih ulang.

KELUARAN
    {out_dir}/tahap4_resample/{dataset}/{MECH}{rr}/seed{k}/{varian}_result.txt   (tabel & ringkasan)
    {out_dir}/tahap4_resample/{dataset}/{MECH}{rr}/seed{k}/{varian}_metrics.json
    {out_dir}/tahap4_resample/{dataset}/{MECH}{rr}/seed{k}/{varian}_{val|test}_N{N}_r{ulang}_pred.npy
        klasifikasi: peluang [n, K]; regresi: prediksi titik [n] (skala standar-log)
    ckpt/tahap4_resample/{dataset}/{MECH}{rr}/seed{k}/{varian}/{trials}_{steps}/{iterasi}/model.pt

CONTOH
    python tahap4_uji_resample.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0
    python tahap4_uji_resample.py --dataset bike     --mech MCAR --ratio 0.3 --seed 0
    python tahap4_uji_resample.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0 --hanya_eval --resample_uji 1 5 20
    python tahap4_uji_resample.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0 --quick      # uji alur cepat
"""

import os
import copy
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score


# ======================================================================================================
# 0. KONSTANTA
# ======================================================================================================
DATA_DIR = 'datasets'          # folder data hasil download_and_process.py (Info, splits, masks)
PARTS = ['train', 'val', 'test']
CLIP_MARGIN = 0.05             # batas clip hasil generate = rentang nilai teramati train +- 5% rentang
GROUP = 'tahap4_resample'      # nama folder hasil & checkpoint (terpisah dari run lama)

# Jadwal & sampler EDM (Karras dkk., NeurIPS 2022), sama dengan diffusion_utils.py DiffPuter
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80, 7
S_CHURN, S_MIN, S_MAX, S_NOISE = 1, 0, float('inf'), 1

# Ambang "selisih kecil" untuk saran keputusan (dinilai di VAL, bersama derau antar-ulangan)
AMBANG_AUC = 0.003             # klasifikasi: selisih AUC
AMBANG_RMSE_REL = 0.01         # regresi: selisih RMSE relatif (1%)


# ======================================================================================================
# 1. DATA
#    Membaca datasets/Info/{nama}.json, datasets/{nama}/data.csv, splits/seed{k}/{part}.csv,
#    masks/{MECH}{rr}/seed{k}/{part}_mask.npy. Logika SAMA dengan data_loader.py (num_transform 'none'):
#    - kolom matriks: [numerik | kategorik (kode biner per bit) | y]
#    - standardisasi dengan mean/std nilai TERAMATI train, lalu dibagi 2 (std 0.5 = sigma_data EDM)
#    - y regresi: (log1p bila log_target) lalu standardisasi; y klasifikasi: one-hot (dibuat {0,1} di bawah)
#    - mask: True = sel hilang/ditebak. y train teramati; y val/test ditebak.
# ======================================================================================================
def n_bits(n_categories):
    """Jumlah bit untuk kode biner K kategori (minimal 1 bit), sama seperti DiffPuter."""
    return max(1, (n_categories - 1).bit_length())


def build_cat_maps(df_all, cat_cols):
    """Daftar kategori tiap kolom kategorik (urut kemunculan pertama di data.csv) + kode binernya."""
    maps = {}
    for c in cat_cols:
        cats = df_all[c].dropna().unique().tolist()
        bits = n_bits(len(cats))
        codes = np.array([[int(b) for b in format(i, f'0{bits}b')] for i in range(len(cats))], dtype=np.float64)
        maps[c] = {'categories': cats, 'bits': bits, 'codes': codes}
    return maps


def encode_cats(df, cat_cols, cat_maps):
    """Kolom kategorik -> blok bit (NaN tetap NaN)."""
    blocks = []
    for c in cat_cols:
        m = cat_maps[c]
        idx = {v: i for i, v in enumerate(m['categories'])}
        block = np.zeros((len(df), m['bits']))
        for r, v in enumerate(df[c].tolist()):
            block[r] = np.nan if pd.isna(v) else m['codes'][idx[v]]
        blocks.append(block)
    return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(df), 0))


def decode_cats(bits_matrix, cat_cols, cat_maps):
    """Blok bit (skala 0..1) -> kategori valid dengan kode biner TERDEKAT."""
    out, start = {}, 0
    for c in cat_cols:
        m = cat_maps[c]
        b = bits_matrix[:, start:start + m['bits']]
        dist = ((b[:, None, :] - m['codes'][None, :, :]) ** 2).sum(axis=2)
        out[c] = np.array(m['categories'], dtype=object)[dist.argmin(axis=1)]
        start += m['bits']
    return out


def extend_mask(mask_feat, n_num, cat_bits):
    """Mask per kolom asli -> mask per kolom matriks (mask kolom kategorik disalin ke semua bitnya)."""
    parts = [mask_feat[:, :n_num]]
    for j, bits in enumerate(cat_bits):
        parts.append(np.repeat(mask_feat[:, n_num + j:n_num + j + 1], bits, axis=1))
    return np.concatenate(parts, axis=1)


def encode_onehot(series, classes):
    """Label kelas -> one-hot +-0.5 [n, K] (digeser ke {0,1} di load_data)."""
    idx = {v: i for i, v in enumerate(classes)}
    lab = series.tolist()
    Y = np.full((len(lab), len(classes)), -0.5)
    Y[np.arange(len(lab)), [idx[v] for v in lab]] = 0.5
    return Y


def load_data(name, seed, ratio, mech):
    """Kembali (data, meta). data[part] = {'df', 'X_true', 'X_obs', 'mask', 'mask_feat'}:
         X_true    : matriks lengkap terstandardisasi (HANYA untuk evaluasi)
         X_obs     : X_true dengan sel hilang/ditebak = 0 (= mean) -> input model
         mask      : True = hilang/ditebak (fitur bolong + blok y di val/test)
         mask_feat : mask per kolom fitur ASLI (untuk metrik imputasi)"""
    with open(f'{DATA_DIR}/Info/{name}.json') as f:
        info = json.load(f)
    num_cols, cat_cols, target = info['num_cols'], info['cat_cols'], info['target']
    task = info.get('task_type', 'regression')
    is_cls = task == 'classification'
    log_target = bool(info.get('log_target', False)) and not is_cls
    n_num, n_feat = len(num_cols), len(num_cols) + len(cat_cols)

    df_all = pd.read_csv(f'{DATA_DIR}/{name}/data.csv')
    cat_maps = build_cat_maps(df_all, cat_cols)
    cat_bits = [cat_maps[c]['bits'] for c in cat_cols]
    classes = sorted(df_all[target].dropna().unique().tolist()) if is_cls else None
    n_y = len(classes) if is_cls else 1

    tag = f'{mech}{int(round(ratio * 100)):02d}'
    raw = {}
    for part in PARTS:
        df = pd.read_csv(f'{DATA_DIR}/{name}/splits/seed{seed}/{part}.csv')
        if ratio > 0:
            mask_feat = np.load(f'{DATA_DIR}/{name}/masks/{tag}/seed{seed}/{part}_mask.npy')
        else:
            mask_feat = np.zeros((len(df), n_feat), dtype=bool)
        mask_feat = mask_feat | df[num_cols + cat_cols].isna().to_numpy()    # missing asli ikut ditandai
        if is_cls:
            Y = encode_onehot(df[target], classes)
        else:
            y = df[target].to_numpy(dtype=np.float64)
            Y = (np.log1p(y) if log_target else y)[:, None]
        X = np.concatenate([df[num_cols].to_numpy(dtype=np.float64), encode_cats(df, cat_cols, cat_maps), Y], axis=1)
        mask = np.concatenate([extend_mask(mask_feat, n_num, cat_bits),
                               np.full((len(df), n_y), part != 'train')], axis=1)
        raw[part] = (df, X, mask, mask_feat)

    # mean/std dari nilai TERAMATI train (sama dengan mean_std DiffPuter)
    _, X_tr, m_tr, _ = raw['train']
    obs = (~m_tr) & ~np.isnan(X_tr)
    cnt = np.maximum(obs.sum(0), 1)
    mean = np.where(obs, X_tr, 0).sum(0) / cnt
    std = np.sqrt((np.where(obs, X_tr - mean, 0) ** 2).sum(0) / cnt)
    std[std == 0] = 1.0
    y_idx = X_tr.shape[1] - n_y
    if is_cls:                                   # blok one-hot tidak distandardisasi
        mean[y_idx:], std[y_idx:] = 0.0, 0.5

    # batas clip hasil generate: rentang nilai teramati train +- 5% rentang (skala terstandardisasi)
    Z = np.where(obs, (X_tr - mean) / std / 2.0, np.nan)
    zmin, zmax = np.nanmin(Z, axis=0), np.nanmax(Z, axis=0)
    margin = CLIP_MARGIN * (zmax - zmin)
    clip_lo, clip_hi = zmin - margin, zmax + margin

    data = {}
    for part in PARTS:
        df, X, mask, mask_feat = raw[part]
        X_true = (X - mean) / std / 2.0
        X_obs = np.where(mask | np.isnan(X_true), 0.0, X_true)
        data[part] = {'df': df, 'X_true': X_true, 'X_obs': X_obs, 'mask': mask, 'mask_feat': mask_feat}

    y_cols = list(range(y_idx, X_tr.shape[1]))
    if is_cls:                                   # one-hot {-0.5, +0.5} -> {0, 1} (alur klasifikasi standar)
        for part in PARTS:
            data[part]['X_true'][:, y_cols] += 0.5
            data[part]['X_obs'][:, y_cols] += 0.5      # sel y val/test tetap di-mask, nilainya tidak dipakai
        clip_lo, clip_hi = clip_lo.copy(), clip_hi.copy()
        clip_lo[y_cols] += 0.5
        clip_hi[y_cols] += 0.5

    meta = {'name': name, 'task': task, 'is_cls': is_cls, 'num_cols': num_cols, 'cat_cols': cat_cols,
            'target': target, 'log_target': log_target, 'n_num': n_num, 'cat_bits': cat_bits,
            'cat_maps': cat_maps, 'classes': classes, 'y_idx': y_idx, 'y_cols': y_cols, 'dim': X_tr.shape[1],
            'mean': mean, 'std': std, 'clip_lo': clip_lo, 'clip_hi': clip_hi, 'tag': tag}
    return data, meta


def y_true(df, meta):
    """Target sebenarnya untuk metrik. Klasifikasi: indeks kelas 0..K-1.
    Regresi: skala standar-log (z-score log1p(y) dengan statistik train) = skala evaluasi semua run lama."""
    if meta['is_cls']:
        idx = {v: i for i, v in enumerate(meta['classes'])}
        return np.array([idx[v] for v in df[meta['target']].tolist()], dtype=np.int64)
    i = meta['y_idx']
    y = df[meta['target']].to_numpy(dtype=np.float64)
    if meta['log_target']:
        y = np.log1p(y)
    return (y - meta['mean'][i]) / meta['std'][i]


# ======================================================================================================
# 2. JARINGAN (denoiser A1 = MLP DiffPuter asli + input penanda c)
#    - Embedding level noise sigma: c_noise = log(sigma)/4 -> sin/cos (PositionalEmbedding) -> MLP kecil,
#      DIJUMLAHKAN sekali ke hasil proyeksi input (persis model.py DiffPuter).
#    - Input = [x, c] (2d kolom). c = 1: sel ber-noise/ditebak; c = 0: sel bersih/diketahui.
#    - Badan = 4 lapis Linear + SiLU, keluaran d kolom.
#    Preconditioning EDM: D(x) = c_skip*x + c_out*F(c_in*x, sigma); sel bersih (c = 0) TIDAK dikali c_in.
#    Klasifikasi: keluaran mentah F untuk blok y = LOGIT; denoiser blok y = softmax(logit) = peluang kelas.
#    Nama atribut (denoise_fn_F, proj, mlp, map_noise, time_embed) sama dengan skrip lama -> checkpoint kompatibel.
# ======================================================================================================
class PositionalEmbedding(nn.Module):
    """sin/cos multi-frekuensi untuk satu angka c_noise (salinan model.py DiffPuter)."""
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels, self.max_positions, self.endpoint = num_channels, max_positions, endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)


class MLPDiffusionMask(nn.Module):
    """MLPDiffusion DiffPuter, kecuali lapisan proj menerima [x, c] (2d)."""
    def __init__(self, d_in, dim_t=1024):
        super().__init__()
        self.proj = nn.Linear(2 * d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t), nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))

    def forward(self, x, c, noise_labels):
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)     # tukar sin/cos (seperti DiffPuter)
        emb = self.time_embed(emb)
        return self.mlp(self.proj(torch.cat([x, c], dim=1)) + emb)               # sigma masuk SEKALI di sini


class Denoiser(nn.Module):
    """Preconditioning EDM + penanda c. y_cols != None -> mode klasifikasi (blok y = logit -> softmax)."""
    def __init__(self, denoise_fn, y_cols=None, sigma_data=0.5):
        super().__init__()
        self.denoise_fn_F = denoise_fn
        self.y_cols = None if y_cols is None else list(y_cols)
        self.sigma_min, self.sigma_max, self.sigma_data = 0, float('inf'), sigma_data

    def forward_logits(self, x, sigma, c=None):
        """Kembali (D, logits). c = None -> semua 1 (mode full noise, dipakai E-step cara DiffPuter)."""
        x = x.to(torch.float32)
        if c is None:
            c = torch.ones_like(x)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        if sigma.shape[0] == 1 and x.shape[0] > 1:
            sigma = sigma.expand(x.shape[0], 1)
        sd = self.sigma_data
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sd ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        x_in = c_in * x * c + x * (1 - c)                                         # sel bersih tidak diskalakan
        F_x = self.denoise_fn_F(x_in, c, c_noise.flatten()).to(torch.float32)
        D = c_skip * x + c_out * F_x
        if self.y_cols is None:                                                    # regresi: semua kolom EDM
            return D, None
        logits = F_x[:, self.y_cols]                                               # klasifikasi: blok y = logit
        D = torch.cat([D[:, :self.y_cols[0]], torch.softmax(logits, dim=1), D[:, self.y_cols[-1] + 1:]], dim=1)
        return D, logits

    def forward(self, x, sigma, c=None):
        return self.forward_logits(x, sigma, c)[0]

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


def build_net(meta, args, device, print_model=False):
    net = Denoiser(MLPDiffusionMask(meta['dim'], args.hid_dim),
                   y_cols=meta['y_cols'] if meta['is_cls'] else None).to(device)
    if print_model:
        print(net.denoise_fn_F)
        print(f'[jaringan] A1 (MLP DiffPuter + penanda c) | parameter = {sum(p.numel() for p in net.parameters()):,}')
    return net


# ======================================================================================================
# 3. LOSS & M-STEP
#    Target-aware masking (tiap baris di tiap batch, peluang --p_cond):
#      baris KONDISIONAL : fitur teramati bersih (c = 0); fitur bolong (isian E-step) + blok y diberi noise (c = 1)
#      baris FULL NOISE  : semua sel diberi noise (c = 1) = training DiffPuter asli
#    sigma per baris ~ lognormal(P_mean -1.2, P_std 1.2) (EDM). Noise & loss hanya di sel c = 1.
#    Regresi    : loss = sum( w_EDM(sigma) * w_kolom * c * (D - x)^2 ) / sum c, w_kolom y = lambda
#    Klasifikasi: loss = ( sum EDM fitur + lambda * sum CE(logit y, kelas benar) ) / sum c
#    EMA (Karras dkk. 2022): theta_ema <- d*theta_ema + (1-d)*theta, d = min(ema, (1+k)/(10+k)).
#    Early stopping & penjadwal lr dari loss train (tanpa bobot kolom); checkpoint = bobot EMA.
# ======================================================================================================
def make_cond(mask_rows, p, y_cols):
    """Penanda c [B, d]. mask_rows: 1 = sel aslinya bolong. Baris kondisional (peluang p): c = bolong + y."""
    B, d = mask_rows.shape
    c_cond = mask_rows.clone()
    c_cond[:, y_cols] = 1.0
    is_cond = (torch.rand(B, 1, device=mask_rows.device) < p).float()
    return is_cond * c_cond + (1 - is_cond) * torch.ones_like(c_cond)


def edm_loss_mask(net, data, c, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    """Regresi: error EDM per sel [B, d], hanya di sel c = 1 (sel c = 0 bernilai 0)."""
    sigma = (torch.randn(data.shape[0], device=data.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    n = torch.randn_like(data) * sigma.unsqueeze(1) * c
    D = net(data + n, sigma, c)
    return weight.unsqueeze(1) * (D - data) ** 2 * c


def edm_loss_ce(net, data, c, y_cols, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    """Klasifikasi: (error EDM fitur per sel dengan blok y = 0, CE blok y per baris)."""
    sigma = (torch.randn(data.shape[0], device=data.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    n = torch.randn_like(data) * sigma.unsqueeze(1) * c
    D, logits = net.forward_logits(data + n, sigma, c)
    err = weight.unsqueeze(1) * (D - data) ** 2 * c
    err[:, y_cols] = 0.0
    ce = torch.nn.functional.cross_entropy(logits, data[:, y_cols].argmax(1), reduction='none')
    return err, ce


def train_mstep(X_miss, M_tr, meta, args, device, ckpt_iter_dir, print_model, init_state=None):
    """Satu M-step. X_miss = data train terisi (iterasi 0: sel bolong = 0). Kembali (net bobot EMA, info)."""
    X = torch.tensor(X_miss, dtype=torch.float32, device=device)
    M = torch.tensor(M_tr, dtype=torch.float32, device=device)
    y_cols, is_cls = meta['y_cols'], meta['is_cls']
    net = build_net(meta, args, device, print_model)
    if init_state is not None:                                    # [--warm_start] lanjut dari iterasi sebelumnya
        net.load_state_dict(torch.load(init_state, map_location=device))
        print(f'[warm_start] M-step mulai dari {init_state}')
    ema_net = None
    if args.ema > 0:                                              # salinan bobot rata-rata bergerak
        ema_net = copy.deepcopy(net)
        for q in ema_net.parameters():
            q.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.9, patience=50)
    col_w = torch.ones(meta['dim'], device=device)                # regresi: bobot kolom y = lambda
    col_w[y_cols] = args.lam / len(y_cols)
    simpan_net = ema_net if ema_net is not None else net          # bobot yang disimpan & dipakai
    n_upd, best, patience, n = 0, float('inf'), 0, X.shape[0]

    net.train()
    pbar = tqdm(range(args.max_epochs), desc='M-step')
    for epoch in pbar:
        perm = torch.randperm(n, device=device)
        tot_err, tot_cnt = 0.0, 0.0
        for s in range(0, n, args.batch_size):
            idx = perm[s:s + args.batch_size]
            c = make_cond(M[idx], args.p_cond, y_cols)
            if is_cls:
                err, ce = edm_loss_ce(net, X[idx], c, y_cols)
                cnt = c.sum()
                loss = (err.sum() + args.lam * ce.sum()) / cnt
                err_log = err.detach().sum().item() + ce.detach().sum().item()
            else:
                err = edm_loss_mask(net, X[idx], c)
                cnt = c.sum()
                loss = (err * col_w).sum() / cnt
                err_log = err.detach().sum().item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema_net is not None:                               # EMA dengan pemanasan
                n_upd += 1
                dk = min(args.ema, (1 + n_upd) / (10 + n_upd))
                with torch.no_grad():
                    for q_e, q in zip(ema_net.parameters(), net.parameters()):
                        q_e.mul_(dk).add_(q.detach(), alpha=1 - dk)
            tot_err += err_log
            tot_cnt += cnt.item()
        cur = tot_err / tot_cnt
        sched.step(cur)
        if cur < best:                                            # simpan bobot (EMA) pada loss train terbaik
            best, patience = cur, 0
            torch.save(simpan_net.state_dict(), f'{ckpt_iter_dir}/model.pt')
        else:
            patience += 1
            if patience == args.patience:
                print('Early stopping')
                break
        pbar.set_postfix(loss=cur)
    pbar.close()
    net.load_state_dict(torch.load(f'{ckpt_iter_dir}/model.pt', map_location=device))
    net.eval()
    return net, {'epoch_berhenti': epoch, 'loss_terbaik': best}


# ======================================================================================================
# 4. SAMPLER (EDM: jadwal Karras sigma 80 -> 0.002, rho 7; Heun orde 2 + stokastisitas S_churn)
#    impute_full : E-step TRAIN, cara DiffPuter. Mulai dari noise murni; tiap langkah sel teramati diganti
#                  "nilai asli + noise" lalu digabung dengan hasil model (gaya RePaint), resampling R kali.
#    impute_cond : prediksi VAL/TEST (masking). Sel teramati BERSIH (c = 0) di setiap langkah; fitur bolong + y
#                  dari noise (c = 1). Resampling R kali per langkah (R = N yang diuji di tahap ini).
#                  Mengembalikan juga keluaran denoiser blok y di langkah TERAKHIR (klasifikasi: softmax).
# ======================================================================================================
def t_steps_karras(net, num_steps, device):
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
    sigma_min, sigma_max = max(SIGMA_MIN, net.sigma_min), min(SIGMA_MAX, net.sigma_max)
    t = (sigma_max ** (1 / RHO) + step_indices / (num_steps - 1) *
         (sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    return torch.cat([net.round_sigma(t), torch.zeros_like(t[:1])])


def heun_step(net, num_steps, i, t_cur, t_next, x_cur, c=None):
    """Satu langkah Heun + churn. c = None: semua sel diberi noise (full); c: hanya sel c = 1.
    Kembali (x_next, denoised di t_hat)."""
    gamma = min(S_CHURN / num_steps, np.sqrt(2) - 1) if S_MIN <= t_cur <= S_MAX else 0
    t_hat = net.round_sigma(t_cur + gamma * t_cur)
    eps = torch.randn_like(x_cur) if c is None else torch.randn_like(x_cur) * c
    x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * eps
    denoised = net(x_hat, t_hat, c).to(torch.float32)
    d_cur = (x_hat - denoised) / t_hat
    x_next = x_hat + (t_next - t_hat) * d_cur
    if i < num_steps - 1:                                         # koreksi orde 2
        den2 = net(x_next, t_next, c).to(torch.float32)
        d_prime = (x_next - den2) / t_next
        x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next, denoised


@torch.no_grad()
def impute_full(net, x, mask, num_steps, resample):
    """E-step train (DiffPuter). x: nilai diketahui (sel bolong = 0); mask: 1 = ditebak."""
    t_steps = t_steps_karras(net, num_steps, x.device)
    mask = mask.to(torch.float32)
    x_t = torch.randn_like(x) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        reps = resample if i < num_steps - 1 else 1
        for j in range(reps):
            x_known = x + torch.randn_like(x) * t_next                    # sel teramati + noise level berikutnya
            x_unknown, _ = heun_step(net, num_steps, i, t_cur, t_next, x_t)
            x_t_prev = x_known * (1 - mask) + x_unknown * mask
            if j == reps - 1:
                x_t = x_t_prev
            else:                                                         # resampling: naik lagi ke level t_cur
                x_t = x_t_prev + torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt()
    return x_t


@torch.no_grad()
def impute_cond(net, x, mask, y_cols, num_steps, resample):
    """Prediksi val/test (masking). Kembali (x akhir, keluaran denoiser blok y di langkah terakhir)."""
    t_steps = t_steps_karras(net, num_steps, x.device)
    c = mask.to(torch.float32)
    x_t = x * (1 - c) + torch.randn_like(x) * t_steps[0] * c
    den_y = None
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        reps = resample if i < num_steps - 1 else 1
        for j in range(reps):
            x_next, denoised = heun_step(net, num_steps, i, t_cur, t_next, x_t, c)
            x_new = x * (1 - c) + x_next * c                               # sel diketahui tetap bersih
            if j == reps - 1:
                x_t = x_new
                den_y = denoised[:, y_cols]
            else:                                                          # resampling (hanya sel c = 1)
                x_t = x_new + torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt() * c
    return x_t, den_y


def clip_generated(R, mask, bounds, desc=''):
    """Batasi nilai hasil generate (sel mask = 1) ke rentang train +- margin. Sel diketahui tidak disentuh."""
    lo, hi = bounds
    m = np.broadcast_to(np.asarray(mask, dtype=bool), R.shape)
    C = np.clip(R, lo, hi)
    k = int(((C != R) & m).sum())
    if k:
        print(f'[clip] {desc}: {k} sel dipotong ({k / max(int(m.sum()), 1) * 100:.4f}% sel yang ditebak)')
    return np.where(m, C, R)


@torch.no_grad()
def estep_train(net, X_tr, M_tr, meta, args, device):
    """E-step: rata-rata --num_trials sampel full noise (--resample 20) -> isian baru data train."""
    recs = []
    for _ in tqdm(range(args.num_trials), desc='E-step train'):
        out = np.empty_like(X_tr, dtype=np.float32)
        for s in range(0, X_tr.shape[0], args.chunk_rows):
            xb = torch.tensor(X_tr[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            mb = torch.tensor(M_tr[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            rec = impute_full(net, xb, mb, args.num_steps, args.resample)
            out[s:s + args.chunk_rows] = (rec * mb + xb * (1 - mb)).cpu().numpy()
        recs.append(out)
    return clip_generated(np.stack(recs, 0), M_tr, (meta['clip_lo'], meta['clip_hi']), 'E-step train').mean(0)


@torch.no_grad()
def sample_part(net, X_obs, mask, meta, args, device, resample, desc):
    """--num_trials lintasan sampling kondisional. Kembali (S [N, n, d] di-clip, Dy [N, n, K] blok y langkah akhir)."""
    S, Dy = [], []
    for _ in tqdm(range(args.num_trials), desc=desc):
        out = np.empty_like(X_obs, dtype=np.float32)
        outy = []
        for s in range(0, X_obs.shape[0], args.chunk_rows):
            xb = torch.tensor(X_obs[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            mb = torch.tensor(mask[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            rec, dy = impute_cond(net, xb, mb, meta['y_cols'], args.num_steps, resample)
            out[s:s + args.chunk_rows] = (rec * mb + xb * (1 - mb)).cpu().numpy()
            outy.append(dy.cpu().numpy())
        S.append(out)
        Dy.append(np.concatenate(outy, 0))
    return clip_generated(np.stack(S, 0), mask, (meta['clip_lo'], meta['clip_hi']), desc), np.stack(Dy, 0)


# ======================================================================================================
# 5. METRIK
#    Imputasi (sel FITUR yang hilang saja): MAE/RMSE fitur numerik (skala terstandardisasi x 2, seperti
#    get_eval DiffPuter); ACC kategorik ketat (bit > 0.5 dibaca biner; kode tak valid = salah, aturan repo
#    DiffPuter) dan ACC terdekat (kategori valid dengan kode terdekat).
#    Prediksi y: klasifikasi Acc, F1 macro, ROC-AUC, Brier (kelas = argmax); regresi RMSE, MAE, R2, CRPS.
# ======================================================================================================
def imputation_metrics(rec_mean, X_true, mask_feat, meta):
    n_num, y_idx = meta['n_num'], meta['y_idx']
    m_num = mask_feat[:, :n_num]
    if m_num.any():
        diff = (rec_mean[:, :n_num] - X_true[:, :n_num])[m_num] * 2
        mae, rmse = float(np.abs(diff).mean()), float(np.sqrt((diff ** 2).mean()))
    else:
        mae = rmse = float('nan')
    acc = acc_n = float('nan')
    m_cat = mask_feat[:, n_num:]
    if meta['cat_cols'] and m_cat.any():
        bits_true = (X_true * 2.0 * meta['std'] + meta['mean'])[:, n_num:y_idx]
        bits_pred = (rec_mean * 2.0 * meta['std'] + meta['mean'])[:, n_num:y_idx]
        true = decode_cats(bits_true, meta['cat_cols'], meta['cat_maps'])
        pred = decode_cats(bits_pred, meta['cat_cols'], meta['cat_maps'])
        acc_n = float(np.concatenate([(pred[c].astype(str) == true[c].astype(str))[m_cat[:, j]]
                                      for j, c in enumerate(meta['cat_cols'])]).mean())
        hits, start = [], 0
        for j, c in enumerate(meta['cat_cols']):
            cm = meta['cat_maps'][c]
            b = (bits_pred[:, start:start + cm['bits']] > 0.5).astype(np.int64)
            code = (b * (2 ** np.arange(cm['bits'] - 1, -1, -1))).sum(1)
            idx_true = {v: i for i, v in enumerate(cm['categories'])}
            t = np.array([idx_true.get(v, -1) for v in true[c].tolist()])
            hits.append((code == t)[m_cat[:, j]])
            start += cm['bits']
        acc = float(np.concatenate(hits).mean())
    return {'mae': mae, 'rmse': rmse, 'acc': acc, 'acc_terdekat': acc_n}


def cls_metrics(P, y):
    K = P.shape[1]
    pred = P.argmax(1)
    try:
        auc = roc_auc_score(y, P[:, 1]) if K == 2 else roc_auc_score(y, P, multi_class='ovr', average='macro',
                                                                     labels=list(range(K)))
    except ValueError:
        auc = float('nan')
    return {'acc': float((pred == y).mean()),
            'f1_macro': float(f1_score(y, pred, average='macro', labels=list(range(K)), zero_division=0)),
            'auc': float(auc), 'brier': float(((P - np.eye(K)[y]) ** 2).sum(1).mean())}


def crps_fair(samples, y):
    N = samples.shape[0]
    t1 = np.abs(samples - y[None, :]).mean(0)
    t2 = np.abs(samples[:, None, :] - samples[None, :, :]).sum((0, 1)) / (2 * N * (N - 1))
    return float((t1 - t2).mean())


def reg_metrics(y, samples):
    pred = samples.mean(0)
    e = y - pred
    return {'rmse': float(np.sqrt((e ** 2).mean())), 'mae': float(np.abs(e).mean()),
            'r2': float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), 'crps': crps_fair(samples, y)}


def fmt_y(m, is_cls):
    if is_cls:
        return f'AUC {m["auc"]:.4f} F1 {m["f1_macro"]:.4f} Acc {m["acc"]:.4f} Brier {m["brier"]:.4f}'
    return f'RMSE {m["rmse"]:.4f} MAE {m["mae"]:.4f} R2 {m["r2"]:.4f} CRPS {m["crps"]:.4f}'


def fmt_imp(m):
    return f'MAE {m["mae"]:.4f} RMSE {m["rmse"]:.4f} ACC {m["acc"]:.4f}'


# ======================================================================================================
# 6. ALUR EM (dijalankan SEKALI): M-step -> E-step train, --max_iter iterasi. Tidak ada evaluasi val/test di
#    sini (val/test tidak memengaruhi training). Kembali net iterasi terakhir.
# ======================================================================================================
def latih_em(data, meta, args, device, ckpt_dir):
    X_tr, M_tr = data['train']['X_obs'], data['train']['mask']
    riwayat = []
    net = None
    for it in range(args.max_iter):
        print('=' * 70)
        print(f'Iterasi EM {it}')
        os.makedirs(f'{ckpt_dir}/{it}', exist_ok=True)
        X_miss = X_tr.copy() if it == 0 else np.load(f'{ckpt_dir}/iter_{it}.npy')      # iterasi 0: isian mean
        init_state = f'{ckpt_dir}/{it - 1}/model.pt' if (args.warm_start and it > 0) else None

        t0 = time.time()                                                                  # ---- M-step ----
        net, info = train_mstep(X_miss, M_tr, meta, args, device, f'{ckpt_dir}/{it}', print_model=(it == 0),
                                init_state=init_state)
        res = {'iterasi': it, 'waktu_mstep_s': time.time() - t0, **info}

        t0 = time.time()                                                                  # ---- E-step ----
        if M_tr.any():
            rec = estep_train(net, X_tr, M_tr, meta, args, device)
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', rec)
            res['imputasi_train'] = imputation_metrics(rec, data['train']['X_true'], data['train']['mask_feat'], meta)
            print(f'Imputasi train (in-sample) -> {fmt_imp(res["imputasi_train"])}')
        else:
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', X_tr)
        res['waktu_estep_s'] = time.time() - t0
        riwayat.append(res)
    return net, riwayat


# ======================================================================================================
# 7. EVALUASI N (inti tahap 4): model yang SAMA, sampler val/test dengan resampling N di --resample_uji,
#    tiap N diulang --ulang kali (seed sampling --seed_eval + r, sama untuk semua N).
# ======================================================================================================
def sinkron(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def evaluasi_resample(net, data, meta, args, device, prefix):
    is_cls = meta['is_cls']
    hasil = []                                              # satu baris per (N, ulangan, bagian)
    for N in args.resample_uji:
        for r in range(args.ulang):
            for part in args.parts:
                torch.manual_seed(args.seed_eval + r)       # seed sampling sama untuk semua N di ulangan r
                np.random.seed(args.seed_eval + r)
                d = data[part]
                sinkron(device)
                t0 = time.time()
                S, Dy = sample_part(net, d['X_obs'], d['mask'], meta, args, device, N, f'{part} N={N} ulang {r}')
                sinkron(device)
                waktu = time.time() - t0
                yt = y_true(d['df'], meta)
                if is_cls:                                  # cara baca "akhir": rata-rata softmax langkah terakhir
                    P = Dy.mean(0)
                    m_y = cls_metrics(P, yt)
                    np.save(f'{prefix}_{part}_N{N}_r{r}_pred.npy', P.astype(np.float32))
                else:                                       # regresi: rata-rata sampel akhir (skala standar-log)
                    samp = S[:, :, meta['y_idx']] * 2.0
                    m_y = reg_metrics(yt, samp)
                    np.save(f'{prefix}_{part}_N{N}_r{r}_pred.npy', samp.mean(0).astype(np.float32))
                m_imp = imputation_metrics(S.mean(0), d['X_true'], d['mask_feat'], meta)
                hasil.append({'N': N, 'ulang': r, 'part': part, 'y': m_y, 'imputasi': m_imp, 'waktu_s': waktu})
                print(f'N={N:<3d} ulang {r} | {part:<4s} | y {fmt_y(m_y, is_cls)} | imputasi {fmt_imp(m_imp)} '
                      f'| waktu {waktu:.1f}s')
    return hasil


def ringkas(hasil, meta, args):
    """Rata-rata per (N, bagian), selisih N terbesar vs N terkecil, derau antar-ulangan, saran keputusan (VAL)."""
    is_cls = meta['is_cls']
    kunci_y = 'auc' if is_cls else 'rmse'
    lebih_baik = (lambda a, b: a > b) if is_cls else (lambda a, b: a < b)
    baris, ring = [], {}
    for part in args.parts:
        ring[part] = {}
        for N in args.resample_uji:
            rows = [h for h in hasil if h['N'] == N and h['part'] == part]
            avg = lambda grp, k: float(np.mean([h[grp][k] for h in rows]))
            ring[part][N] = {'y': {k: avg('y', k) for k in rows[0]['y']},
                             'imputasi': {k: avg('imputasi', k) for k in rows[0]['imputasi']},
                             'waktu_s': float(np.mean([h['waktu_s'] for h in rows])),
                             'per_ulang': [h['y'][kunci_y] for h in rows]}
            baris.append(f'RATA-RATA N={N:<3d} | {part:<4s} | y {fmt_y(ring[part][N]["y"], is_cls)} | imputasi '
                         f'{fmt_imp(ring[part][N]["imputasi"])} | waktu {ring[part][N]["waktu_s"]:.1f}s')

    n_kecil, n_besar = min(args.resample_uji), max(args.resample_uji)
    saran = {}
    for part in args.parts:
        a, b = ring[part][n_kecil], ring[part][n_besar]
        selisih = b['y'][kunci_y] - a['y'][kunci_y]                   # N besar - N kecil
        # derau sampling = rata-rata |selisih antar-ulangan| pada N yang sama (butuh --ulang >= 2)
        derau = [abs(v[i] - v[j]) for v in (a['per_ulang'], b['per_ulang'])
                 for i in range(len(v)) for j in range(i + 1, len(v))]
        derau = float(np.mean(derau)) if derau else float('nan')
        ambang = AMBANG_AUC if is_cls else AMBANG_RMSE_REL * a['y']['rmse']
        batas = max(ambang, derau) if derau == derau else ambang
        if abs(selisih) <= batas:
            status = 'setara'                                         # selisih tidak melebihi derau/ambang
        elif lebih_baik(b['y'][kunci_y], a['y'][kunci_y]):
            status = 'N_besar_unggul'
        else:
            status = 'N_kecil_unggul'
        kecepatan = b['waktu_s'] / max(a['waktu_s'], 1e-9)
        saran[part] = {'metrik': kunci_y, 'selisih_besar_minus_kecil': selisih, 'derau': derau, 'ambang': ambang,
                       'batas_dipakai': batas, 'status': status, 'rasio_waktu': kecepatan}
        baris.append(f'SELISIH {part:<4s} | {kunci_y} N={n_besar} - N={n_kecil} = {selisih:+.4f} | derau antar-ulangan '
                     f'{derau:.4f} | ambang {ambang:.4f} | status {status} | N={n_besar} {kecepatan:.1f}x lebih lama')
    v = saran['val']                                                  # keputusan HANYA dari val
    if v['status'] == 'N_besar_unggul':
        kes = (f'SARAN (dari VAL): N={n_besar} lebih baik melebihi derau & ambang -> pertahankan N={n_besar} '
               f'untuk val/test.')
    elif v['status'] == 'N_kecil_unggul':
        kes = (f'SARAN (dari VAL): N={n_kecil} justru lebih baik melebihi derau & ambang -> pakai N={n_kecil} '
               f'({v["rasio_waktu"]:.1f}x lebih cepat).')
    else:
        kes = (f'SARAN (dari VAL): selisih N={n_besar} vs N={n_kecil} masih dalam derau/ambang (setara) -> '
               f'N={n_kecil} cukup untuk val/test ({v["rasio_waktu"]:.1f}x lebih cepat).')
    baris.append(kes + ' Konfirmasi di dataset lain (klasifikasi & regresi) sebelum dikunci.')
    return baris, ring, saran


# ======================================================================================================
# 8. MAIN: argumen, folder, jalankan latih (atau muat checkpoint) lalu evaluasi
# ======================================================================================================
def nama_varian(args, meta):
    nama = f'a1_mask_p{args.p_cond:g}_lam{args.lam:g}' + ('_ce' if meta['is_cls'] else '_mse')
    if args.ema > 0:
        nama += f'_ema{args.ema:g}'
    if args.warm_start:
        nama += '_ws'
    if args.hid_dim != 1024:
        nama += f'_h{args.hid_dim}'
    return nama + ('_quick' if args.quick else '')


def main():
    p = argparse.ArgumentParser(description='Tahap 4: uji resampling sampler val/test (N = 20 vs N = 1)')
    # data
    p.add_argument('--dataset', required=True)
    p.add_argument('--mech', default='MAR', help='MAR / MCAR / MNAR (nama folder mask)')
    p.add_argument('--ratio', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=0)
    # metode (fondasi A1)
    p.add_argument('--p_cond', type=float, default=0.5, help='peluang baris kondisional (target-aware masking)')
    p.add_argument('--lam', type=float, default=10.0, help='bobot y (regresi: bobot kolom; klasifikasi: bobot CE)')
    p.add_argument('--ema', type=float, default=0.999, help='EMA bobot (0 = mati)')
    p.add_argument('--warm_start', action='store_true', help='M-step iterasi k mulai dari bobot iterasi k-1')
    # setelan DiffPuter (sama dengan skrip lama)
    p.add_argument('--max_iter', type=int, default=5)
    p.add_argument('--max_epochs', type=int, default=10001)
    p.add_argument('--patience', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--hid_dim', type=int, default=1024)
    p.add_argument('--num_steps', type=int, default=50)
    p.add_argument('--resample', type=int, default=20, help='resampling E-step TRAIN (tidak diuji di sini)')
    p.add_argument('--num_trials', type=int, default=10, help='jumlah lintasan sampling (E-step & val/test)')
    p.add_argument('--chunk_rows', type=int, default=50000)
    # uji tahap 4
    p.add_argument('--resample_uji', type=int, nargs='+', default=[1, 20], help='nilai N resampling val/test')
    p.add_argument('--ulang', type=int, default=2, help='ulangan sampling per N (menaksir derau); minimal 2 disarankan')
    p.add_argument('--seed_eval', type=int, default=777, help='seed dasar sampling evaluasi')
    p.add_argument('--parts', nargs='+', default=['val', 'test'])
    p.add_argument('--hanya_eval', action='store_true', help='lewati training, pakai checkpoint iterasi terakhir')
    # lain-lain
    p.add_argument('--quick', action='store_true', help='uji alur cepat (hasil TIDAK untuk dilaporkan)')
    p.add_argument('--out_dir', default='results_zlog')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    if args.quick:                                          # sama dengan --quick skrip lama
        args.max_iter, args.max_epochs, args.patience = 2, 200, 50
        args.num_steps, args.resample, args.num_trials = 10, 2, 5
    if 'val' not in args.parts:
        args.parts = ['val'] + args.parts                   # keputusan selalu dari val
    args.resample_uji = sorted(set(args.resample_uji))
    if len(args.resample_uji) < 2:
        raise SystemExit('--resample_uji butuh minimal dua nilai, mis. 1 20')
    if not 0 <= args.ema < 1:
        raise SystemExit('--ema harus di [0, 1)')

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    torch.manual_seed(args.seed)                            # urutan acak training = skrip lama
    np.random.seed(args.seed)

    data, meta = load_data(args.dataset, args.seed, args.ratio, args.mech)
    varian = nama_varian(args, meta)
    ckpt_dir = f'ckpt/{GROUP}/{args.dataset}/{meta["tag"]}/seed{args.seed}/{varian}/{args.num_trials}_{args.num_steps}'
    pred_dir = f'{args.out_dir}/{GROUP}/{args.dataset}/{meta["tag"]}/seed{args.seed}'
    os.makedirs(pred_dir, exist_ok=True)
    prefix = f'{pred_dir}/{varian}'
    print(f'Dataset {args.dataset} | {meta["tag"]} | seed {args.seed} | {meta["task"]} | device {device} | '
          f'train {data["train"]["X_obs"].shape}, val {data["val"]["X_obs"].shape}, test {data["test"]["X_obs"].shape}')
    print(f'Varian {varian} | N val/test diuji: {args.resample_uji} x {args.ulang} ulangan | '
          f'E-step train resample {args.resample}')

    t_all = time.time()
    ckpt_akhir = f'{ckpt_dir}/{args.max_iter - 1}/model.pt'
    if args.hanya_eval:
        if not os.path.exists(ckpt_akhir):
            raise SystemExit(f'--hanya_eval: checkpoint tidak ada: {ckpt_akhir}')
        net = build_net(meta, args, device)
        net.load_state_dict(torch.load(ckpt_akhir, map_location=device))
        net.eval()
        riwayat = None
        print(f'[hanya_eval] memakai {ckpt_akhir}')
    else:
        net, riwayat = latih_em(data, meta, args, device, ckpt_dir)

    print('=' * 70)
    print(f'EVALUASI model iterasi {args.max_iter - 1}: N = {args.resample_uji}, {args.ulang} ulangan')
    hasil = evaluasi_resample(net, data, meta, args, device, prefix)
    baris, ring, saran = ringkas(hasil, meta, args)

    with open(f'{prefix}_result.txt', 'w') as f:
        f.write(f'Varian {varian} | {args.dataset} {meta["tag"]} seed {args.seed} | cara baca akhir x iterasi '
                f'terakhir | trials {args.num_trials} steps {args.num_steps}\n')
        for h in hasil:
            f.write(f'N={h["N"]:<3d} ulang {h["ulang"]} | {h["part"]:<4s} | y {fmt_y(h["y"], meta["is_cls"])} | '
                    f'imputasi {fmt_imp(h["imputasi"])} | waktu {h["waktu_s"]:.1f}s\n')
        for b in baris:
            f.write(b + '\n')
    print('=' * 70)
    for b in baris:
        print(b)

    summary = {'varian': varian, 'args': vars(args), 'training': riwayat, 'hasil': hasil,
               'ringkasan': {part: {str(N): v for N, v in d.items()} for part, d in ring.items()},
               'saran': saran, 'waktu_total_s': time.time() - t_all}
    with open(f'{prefix}_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Selesai ({summary["waktu_total_s"]:.0f}s). Hasil: {prefix}_* | checkpoint: {ckpt_dir}')


if __name__ == '__main__':
    main()
