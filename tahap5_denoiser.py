"""
TAHAP 5 - VARIASI DENOISER (6 Des 2026)
=====================================================================================================

File BARU dan BERDIRI SENDIRI: tidak mengimpor skrip lama mana pun. Seluruh alur DISAMAKAN dengan
metode_usulan_cls_v2.py (tanpa PLR): EM DiffPuter, target-aware masking, lambda, CE/MSE, EMA, num_trials 10,
resampling 20 di E-step train DAN di val/test, evaluasi val & test di SETIAP iterasi EM. Satu-satunya yang
diganti adalah DENOISER, lewat saklar --denoiser.
Dengan --denoiser a1 (default) hasil IDENTIK dengan
    metode_usulan_cls_v2.py --no_plr --ema 0.999            (diuji di data mainan, klasifikasi & regresi)

METODE (fondasi, dikunci)
    - DiffPuter (Zhang dkk., ICLR 2025): EM; M-step = latih denoiser EDM (Karras dkk., NeurIPS 2022),
      E-step = isi ulang sel bolong train dengan rata-rata --num_trials sampel (sampler DiffPuter + RePaint).
    - y sebagai kolom di dalam diffusion: train y teramati, val/test y ditebak.
    - Target-aware masking p = 0.5 per baris + penanda c sebagai input; loss hanya di sel c = 1
      (ide masking kondisi/target: CSDI, Tashiro dkk., NeurIPS 2021).
    - Bobot y: lambda = 10. Regresi: MSE (EDM). Klasifikasi: one-hot {0,1}, logit -> softmax -> cross-entropy.
    - EMA bobot (default 0.999). Warm start opsional (--warm_start).
    - Cara baca: "akhir" x iterasi EM terakhir (klasifikasi: rata-rata softmax langkah terakhir; regresi: rata-rata
      sampel akhir).

DENOISER (--denoiser), tangga ablasi: satu perubahan per baris
    a1 : MLP DiffPuter asli + input penanda c. sigma dijumlahkan SEKALI ke input. Satu lapisan keluaran.
    d1 : a1 + KEPALA y TERPISAH (kepala fitur Linear; kepala y MLP kecil -> logit K / nilai).
    d2 : d1 + BADAN RESIDUAL + LayerNorm (--n_blok blok; He dkk. 2016; Gorishniy dkk. NeurIPS 2021).
    d3 : d2 + adaLN-Zero: embedding sigma mengatur skala/geser/gerbang SETIAP blok (DiT, Peebles & Xie ICCV 2023;
         FiLM, Perez dkk. AAAI 2018). Penjumlahan sigma di input tetap ada (hanya satu perubahan). Jalur modulasi
         lewat vektor sigma kecil --d_mod (256) supaya parameter tetap sebanding dengan a1.
    d4 : d3 + TOKEN PER KOLOM: tiap kolom asli (numerik / kategorik-bit / y) punya Linear sendiri + embedding
         status (bersih/ditebak, dari c) + embedding identitas kolom (Feature Tokenizer, Gorishniy dkk. 2021;
         TabDiff, Shi dkk. ICLR 2025). Token diratakan -> badan tetap MLP residual.
    d5 : TRANSFORMER antar kolom: token d4 -> --n_lapis lapis [adaLN-Zero -> self-attention -> adaLN-Zero -> FFN]
         -> keluaran per token kolom; token y -> kepala y (Vaswani dkk. 2017; TabDiff; DiffImpute 2024).

EVALUASI
    - Setiap iterasi: val & test (sama dengan skrip lama), metrik y + imputasi + waktu sampling.
    - HASIL UTAMA: akhir x iterasi terakhir.
    - --ulang_eval k (opsional, default 0): setelah training, model iterasi terakhir disampling ulang k kali dengan
      seed TETAP (--seed_eval + r). Seed sama untuk semua denoiser -> perbandingan BERPASANGAN & taksiran derau
      sampling (di tahap 4, AUC test bisa berubah ~0.017 antar-ulangan). Tidak memengaruhi training.

KELUARAN
    {out_dir}/tahap5_denoiser/{dataset}/{MECH}{rr}/seed{k}/{varian}_result.txt / _metrics.json
    {out_dir}/tahap5_denoiser/{dataset}/{MECH}{rr}/seed{k}/{varian}_{val|test}_pred_iter{it}.npy
        klasifikasi: peluang [n, K]; regresi: prediksi titik [n] (skala standar-log)
    ckpt/tahap5_denoiser/{dataset}/{MECH}{rr}/seed{k}/{varian}/{trials}_{steps}/{iterasi}/model.pt

CONTOH
    python tahap5_denoiser.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0 --denoiser a1
    python tahap5_denoiser.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0 --denoiser d3 --ulang_eval 2
    python tahap5_denoiser.py --dataset bike     --mech MCAR --ratio 0.3 --seed 0 --denoiser d5
    python tahap5_denoiser.py --dataset shoppers --mech MCAR --ratio 0.3 --seed 0 --denoiser d4 --quick   # uji alur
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
GROUP = 'tahap5_denoiser'      # nama folder hasil & checkpoint (terpisah dari run lama)

# Jadwal & sampler EDM (Karras dkk., NeurIPS 2022), sama dengan diffusion_utils.py DiffPuter
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80, 7
S_CHURN, S_MIN, S_MAX, S_NOISE = 1, 0, float('inf'), 1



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
# 2. JARINGAN (DENOISER)
#    Semua denoiser punya antarmuka SAMA: F = denoise_fn_F(x_in [B,d], c [B,d], c_noise [B]) -> [B,d].
#    Bungkus Denoiser (preconditioning EDM) tidak berubah antar varian:
#        D(x) = c_skip*x + c_out*F(c_in*x, sigma); sel bersih (c = 0) TIDAK dikali c_in.
#        Klasifikasi: F blok y = LOGIT; denoiser blok y = softmax(logit). Regresi: blok y ikut EDM.
#    Embedding level noise sigma (sama dengan model.py DiffPuter): c_noise = log(sigma)/4 -> sin/cos multi-frekuensi
#    (PositionalEmbedding) -> tukar sin/cos -> MLP kecil (time_embed) -> vektor s.
#    Kelompok kolom (untuk kepala y, token per kolom, transformer): satu kelompok per kolom ASLI:
#        numerik = 1 kolom matriks; kategorik = semua bitnya; y = 1 (regresi) atau K kolom one-hot (klasifikasi).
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


def embed_sigma(map_noise, time_embed, noise_labels):
    """c_noise [B] -> vektor s [B, dim] (cara DiffPuter, termasuk penukaran sin/cos)."""
    emb = map_noise(noise_labels)
    emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
    return time_embed(emb)


def kelompok_kolom(meta):
    """Daftar (awal, lebar) per kolom asli, urut seperti matriks: numerik | kategorik (bit) | y. y = kelompok TERAKHIR."""
    g = [(i, 1) for i in range(meta['n_num'])]
    s = meta['n_num']
    for b in meta['cat_bits']:
        g.append((s, b))
        s += b
    g.append((meta['y_idx'], meta['dim'] - meta['y_idx']))
    return g


# ---------------- a1: MLP DiffPuter asli + input penanda c ----------------
class MLPDiffusionMask(nn.Module):
    """MLPDiffusion DiffPuter, kecuali proj menerima [x, c] (2d). Nama atribut = skrip lama (checkpoint kompatibel)."""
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
        emb = embed_sigma(self.map_noise, self.time_embed, noise_labels)
        return self.mlp(self.proj(torch.cat([x, c], dim=1)) + emb)               # sigma masuk SEKALI di sini


# ---------------- komponen bersama d1-d5 ----------------
class TokenPerKolom(nn.Module):
    """[d4, d5] Token per kolom asli: e_j = W_j x_j + status(c_j) + identitas_j  ->  [B, J, d_tok].
    status: dua vektor dipelajari (bersih c = 0 / ditebak c = 1). c_j diambil dari kolom pertama kelompok
    (semua bit satu kolom kategorik punya c yang sama)."""
    def __init__(self, groups, d_tok):
        super().__init__()
        self.groups = groups
        self.lin = nn.ModuleList([nn.Linear(w, d_tok) for _, w in groups])
        self.status = nn.Parameter(torch.randn(2, d_tok) * 0.02)
        self.ident = nn.Parameter(torch.randn(len(groups), d_tok) * 0.02)

    def forward(self, x, c):
        tok = []
        for j, (s, w) in enumerate(self.groups):
            cj = c[:, s:s + 1]
            tok.append(self.lin[j](x[:, s:s + w]) + cj * self.status[1] + (1 - cj) * self.status[0] + self.ident[j])
        return torch.stack(tok, dim=1)


class KepalaKeluaran(nn.Module):
    """[d1-d4] Dua kepala dari vektor tersembunyi h:
    kepala fitur: Linear(h -> semua kolom fitur); kepala y: Linear(h -> h/2) -> SiLU -> Linear(h/2 -> n_y)."""
    def __init__(self, h, n_fitur, n_y):
        super().__init__()
        self.fitur = nn.Linear(h, n_fitur)
        self.y = nn.Sequential(nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, n_y))

    def forward(self, h):
        return torch.cat([self.fitur(h), self.y(h)], dim=1)                      # urutan kolom: fitur | y


class BlokResidual(nn.Module):
    """[d2-d4] h <- h + gerbang * MLP( modulasi(LayerNorm(h)) ).
    d2: tanpa adaLN (LayerNorm dengan affine biasa, gerbang = 1).
    d3/d4: adaLN-Zero -> (gamma, beta, alpha) = Linear(s_mod), diinisialisasi NOL, sehingga di awal training
           setiap blok = identitas; sigma mengatur skala (1+gamma), geser beta, dan gerbang alpha tiap blok.
           s_mod = vektor sigma KECIL (--d_mod, default 256) supaya jumlah parameter tetap sebanding dengan a1
           (versi DiT penuh Linear(h -> 3h) per blok menggandakan parameter: 11 juta -> 19,5 juta)."""
    def __init__(self, h, adaln, d_mod=256):
        super().__init__()
        self.adaln = adaln
        self.norm = nn.LayerNorm(h, elementwise_affine=not adaln)
        self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
        if adaln:
            self.mod = nn.Linear(d_mod, 3 * h)
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def forward(self, h, s_mod):
        u = self.norm(h)
        if self.adaln:
            gamma, beta, alpha = self.mod(s_mod).chunk(3, dim=1)
            return h + alpha * self.mlp(u * (1 + gamma) + beta)
        return h + self.mlp(u)


# ---------------- d1-d4: MLP yang diperbaiki (satu kelas, saklar per komponen) ----------------
class ResMLPDenoiser(nn.Module):
    """
    d1: input [x,c] -> Linear -> + s -> badan a1 (3 lapis, tanpa lapisan keluaran) -> KEPALA fitur + KEPALA y
    d2: input [x,c] -> Linear -> + s -> n_blok x BlokResidual -> LayerNorm -> kepala
    d3: seperti d2, BlokResidual dengan adaLN-Zero; LayerNorm akhir juga dimodulasi s_mod (geser/skala, nol di awal)
    d4: seperti d3, input = TokenPerKolom -> ratakan -> Linear -> h
    """
    def __init__(self, meta, h, n_blok, residual, adaln, token, d_tok, d_mod=256):
        super().__init__()
        d, n_y = meta['dim'], meta['dim'] - meta['y_idx']
        self.residual, self.adaln, self.token = residual, adaln, token
        groups = kelompok_kolom(meta)
        if token:
            self.tok = TokenPerKolom(groups, d_tok)
            self.proj = nn.Linear(len(groups) * d_tok, h)
        else:
            self.proj = nn.Linear(2 * d, h)
        self.map_noise = PositionalEmbedding(num_channels=h)
        self.time_embed = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        if residual:
            if adaln:                                            # s (h) -> s_mod (d_mod), dipakai semua blok
                self.mod_s = nn.Sequential(nn.SiLU(), nn.Linear(h, d_mod), nn.SiLU())
            self.blok = nn.ModuleList([BlokResidual(h, adaln, d_mod) for _ in range(n_blok)])
            self.norm_akhir = nn.LayerNorm(h, elementwise_affine=not adaln)
            if adaln:
                self.mod_akhir = nn.Linear(d_mod, 2 * h)
                nn.init.zeros_(self.mod_akhir.weight)
                nn.init.zeros_(self.mod_akhir.bias)
        else:                                                    # badan a1 tanpa lapisan keluaran terakhir
            self.badan = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, 2 * h), nn.SiLU(),
                                       nn.Linear(2 * h, h), nn.SiLU())
        self.kepala = KepalaKeluaran(h, meta['y_idx'], n_y)

    def forward(self, x, c, noise_labels):
        s = embed_sigma(self.map_noise, self.time_embed, noise_labels)
        if self.token:
            z = self.proj(self.tok(x, c).flatten(1))
        else:
            z = self.proj(torch.cat([x, c], dim=1))
        h = z + s                                                # sigma tetap dijumlahkan ke input (seperti a1)
        if not self.residual:
            return self.kepala(self.badan(h))
        s_mod = self.mod_s(s) if self.adaln else None
        for b in self.blok:
            h = b(h, s_mod)
        h = self.norm_akhir(h)
        if self.adaln:
            geser, skala = self.mod_akhir(s_mod).chunk(2, dim=1)
            h = h * (1 + skala) + geser
        return self.kepala(h)


# ---------------- d5: transformer antar kolom ----------------
class LapisTransformer(nn.Module):
    """x <- x + a1 * Attn(mod(LN(x))); x <- x + a2 * FFN(mod(LN(x))); modulasi adaLN-Zero dari s (DiT)."""
    def __init__(self, d_model, n_head):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.mod[1].weight)
        nn.init.zeros_(self.mod[1].bias)

    def forward(self, x, s):
        g1, b1, a1, g2, b2, a2 = self.mod(s).unsqueeze(1).chunk(6, dim=2)
        u = self.norm1(x) * (1 + g1) + b1
        x = x + a1 * self.attn(u, u, u, need_weights=False)[0]
        u = self.norm2(x) * (1 + g2) + b2
        return x + a2 * self.ffn(u)


class TransformerDenoiser(nn.Module):
    """d5: TokenPerKolom -> n_lapis x LapisTransformer -> LayerNorm (+adaLN) -> keluaran per token:
    token fitur j -> Linear(d_model -> lebar kolom j); token y -> MLP(d_model -> d_model -> n_y)."""
    def __init__(self, meta, d_model, n_lapis, n_head):
        super().__init__()
        self.groups = kelompok_kolom(meta)
        n_y = meta['dim'] - meta['y_idx']
        self.tok = TokenPerKolom(self.groups, d_model)
        self.map_noise = PositionalEmbedding(num_channels=d_model)
        self.time_embed = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.lapis = nn.ModuleList([LapisTransformer(d_model, n_head) for _ in range(n_lapis)])
        self.norm_akhir = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mod_akhir = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.mod_akhir[1].weight)
        nn.init.zeros_(self.mod_akhir[1].bias)
        self.keluar = nn.ModuleList([nn.Linear(d_model, w) for _, w in self.groups[:-1]])
        self.kepala_y = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, n_y))

    def forward(self, x, c, noise_labels):
        s = embed_sigma(self.map_noise, self.time_embed, noise_labels)
        t = self.tok(x, c) + s.unsqueeze(1)                      # sigma juga dijumlahkan ke setiap token
        for L in self.lapis:
            t = L(t, s)
        geser, skala = self.mod_akhir(s).unsqueeze(1).chunk(2, dim=2)
        t = self.norm_akhir(t) * (1 + skala) + geser
        out = [self.keluar[j](t[:, j]) for j in range(len(self.groups) - 1)]
        out.append(self.kepala_y(t[:, -1]))
        return torch.cat(out, dim=1)


# ---------------- bungkus EDM (sama untuk semua denoiser) ----------------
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
    """Bangun denoiser sesuai --denoiser, lalu dibungkus preconditioning EDM."""
    k = args.denoiser
    if k == 'a1':
        F = MLPDiffusionMask(meta['dim'], args.hid_dim)
    elif k in ('d1', 'd2', 'd3', 'd4'):
        F = ResMLPDenoiser(meta, args.hid_dim, args.n_blok, residual=k != 'd1', adaln=k in ('d3', 'd4'),
                           token=k == 'd4', d_tok=args.d_tok, d_mod=args.d_mod)
    elif k == 'd5':
        F = TransformerDenoiser(meta, args.d_model, args.n_lapis, args.n_head)
    else:
        raise SystemExit(f'--denoiser {k} tidak dikenal')
    net = Denoiser(F, y_cols=meta['y_cols'] if meta['is_cls'] else None).to(device)
    if print_model:
        print(net.denoise_fn_F)
        print(f'[jaringan] denoiser {k} | parameter = {jumlah_param(net):,}')
    return net


def jumlah_param(net):
    return sum(p.numel() for p in net.parameters())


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
# 6. EVALUASI SATU BAGIAN (val/test): sampling kondisional --num_trials lintasan dengan resampling --resample_test,
#    lalu metrik y (cara baca "akhir") + imputasi. Urutan angka acak = run_trials_record skrip lama.
# ======================================================================================================
def sinkron(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def evaluasi_bagian(net, d, meta, args, device, desc):
    sinkron(device)
    t0 = time.time()
    S, Dy = sample_part(net, d['X_obs'], d['mask'], meta, args, device, args.resample_test, desc)
    sinkron(device)
    waktu = time.time() - t0
    yt = y_true(d['df'], meta)
    if meta['is_cls']:                                      # rata-rata softmax di langkah sampling terakhir
        pred = Dy.mean(0)
        m_y = cls_metrics(pred, yt)
    else:                                                   # rata-rata sampel akhir (skala standar-log)
        samp = S[:, :, meta['y_idx']] * 2.0
        pred = samp.mean(0)
        m_y = reg_metrics(yt, samp)
    m_imp = imputation_metrics(S.mean(0), d['X_true'], d['mask_feat'], meta)
    return {'y': m_y, 'imputasi': m_imp, 'waktu_sampling_s': waktu}, pred


# ======================================================================================================
# 7. ALUR EM (sama dengan run() metode_usulan_cls_v2.py): tiap iterasi
#       M-step -> E-step train (isian baru) -> evaluasi val & test (kecuali --eval_last_only)
#    Lalu (opsional) --ulang_eval: sampling ulang model iterasi terakhir dengan seed tetap (perbandingan berpasangan).
# ======================================================================================================
def nama_varian(args, meta):
    nama = f'{args.denoiser}_mask_p{args.p_cond:g}_lam{args.lam:g}' + ('_ce' if meta['is_cls'] else '_mse')
    if args.ema > 0:
        nama += f'_ema{args.ema:g}'
    if args.warm_start:
        nama += '_ws'
    if args.denoiser in ('a1', 'd1', 'd2', 'd3', 'd4') and args.hid_dim != 1024:
        nama += f'_h{args.hid_dim}'
    if args.denoiser in ('d2', 'd3', 'd4') and args.n_blok != 2:
        nama += f'_b{args.n_blok}'
    if args.denoiser in ('d3', 'd4') and args.d_mod != 256:
        nama += f'_mod{args.d_mod}'
    if args.denoiser == 'd4' and args.d_tok != 32:
        nama += f'_t{args.d_tok}'
    if args.denoiser == 'd5' and (args.d_model, args.n_lapis, args.n_head) != (128, 3, 4):
        nama += f'_m{args.d_model}l{args.n_lapis}h{args.n_head}'
    if args.resample_test != args.resample:
        nama += f'_rt{args.resample_test}'
    return nama + ('_quick' if args.quick else '')


def tulis(path, baris):
    print(baris)
    with open(path, 'a') as f:
        f.write(baris + '\n')


def main():
    p = argparse.ArgumentParser(description='Tahap 5: variasi denoiser (fondasi = metode_usulan_cls_v2 tanpa PLR)')
    # data
    p.add_argument('--dataset', required=True)
    p.add_argument('--mech', default='MAR', help='MAR / MCAR / MNAR (nama folder mask)')
    p.add_argument('--ratio', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=0)
    # denoiser
    p.add_argument('--denoiser', default='a1', choices=['a1', 'd1', 'd2', 'd3', 'd4', 'd5'])
    p.add_argument('--hid_dim', type=int, default=1024, help='lebar tersembunyi a1-d4')
    p.add_argument('--n_blok', type=int, default=2, help='jumlah blok residual d2-d4')
    p.add_argument('--d_mod', type=int, default=256, help='dimensi vektor sigma untuk adaLN d3-d4')
    p.add_argument('--d_tok', type=int, default=32, help='dimensi token per kolom d4')
    p.add_argument('--d_model', type=int, default=128, help='dimensi token transformer d5')
    p.add_argument('--n_lapis', type=int, default=3, help='jumlah lapis transformer d5')
    p.add_argument('--n_head', type=int, default=4, help='jumlah kepala attention d5')
    # metode (fondasi)
    p.add_argument('--p_cond', type=float, default=0.5, help='peluang baris kondisional (target-aware masking)')
    p.add_argument('--lam', type=float, default=10.0, help='bobot y (regresi: bobot kolom; klasifikasi: bobot CE)')
    p.add_argument('--ema', type=float, default=0.999, help='EMA bobot (0 = mati)')
    p.add_argument('--warm_start', action='store_true', help='M-step iterasi k mulai dari bobot iterasi k-1')
    # setelan DiffPuter / skrip lama
    p.add_argument('--max_iter', type=int, default=5)
    p.add_argument('--max_epochs', type=int, default=10001)
    p.add_argument('--patience', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num_steps', type=int, default=50)
    p.add_argument('--resample', type=int, default=20, help='resampling E-step train')
    p.add_argument('--resample_test', type=int, default=None, help='resampling val/test (default = --resample)')
    p.add_argument('--num_trials', type=int, default=10, help='jumlah lintasan sampling (E-step & val/test)')
    p.add_argument('--chunk_rows', type=int, default=50000)
    p.add_argument('--parts', nargs='+', default=['val', 'test'])
    p.add_argument('--eval_last_only', action='store_true', help='evaluasi val/test hanya di iterasi terakhir')
    # perbandingan berpasangan
    p.add_argument('--ulang_eval', type=int, default=0, help='sampling ulang model terakhir k kali, seed tetap')
    p.add_argument('--seed_eval', type=int, default=777)
    # lain-lain
    p.add_argument('--quick', action='store_true', help='uji alur cepat (hasil TIDAK untuk dilaporkan)')
    p.add_argument('--out_dir', default='results_zlog')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    if args.quick:                                          # sama dengan --quick skrip lama
        args.max_iter, args.max_epochs, args.patience = 2, 200, 50
        args.num_steps, args.resample, args.num_trials = 10, 2, 5
    if args.resample_test is None:
        args.resample_test = args.resample
    args.parts = ['val'] + [q for q in args.parts if q != 'val']
    if not 0 <= args.ema < 1:
        raise SystemExit('--ema harus di [0, 1)')

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    torch.manual_seed(args.seed)                            # urutan acak = skrip lama
    np.random.seed(args.seed)

    data, meta = load_data(args.dataset, args.seed, args.ratio, args.mech)
    varian = nama_varian(args, meta)
    ckpt_dir = f'ckpt/{GROUP}/{args.dataset}/{meta["tag"]}/seed{args.seed}/{varian}/{args.num_trials}_{args.num_steps}'
    pred_dir = f'{args.out_dir}/{GROUP}/{args.dataset}/{meta["tag"]}/seed{args.seed}'
    os.makedirs(pred_dir, exist_ok=True)
    prefix = f'{pred_dir}/{varian}'
    rpath = f'{prefix}_result.txt'
    open(rpath, 'w').close()
    is_cls = meta['is_cls']
    X_tr, M_tr = data['train']['X_obs'], data['train']['mask']
    print(f'Dataset {args.dataset} | {meta["tag"]} | seed {args.seed} | {meta["task"]} | device {device} | '
          f'train {X_tr.shape}, val {data["val"]["X_obs"].shape}, test {data["test"]["X_obs"].shape}')
    tulis(rpath, f'Varian {varian} | denoiser {args.denoiser} | trials {args.num_trials} steps {args.num_steps} | '
                 f'resample train {args.resample} val/test {args.resample_test} | cara baca akhir x terakhir')

    summary = {'varian': varian, 'denoiser': args.denoiser, 'args': vars(args), 'iterasi': []}
    t_all = time.time()
    net, terakhir = None, None
    for it in range(args.max_iter):
        print('=' * 70)
        print(f'Iterasi EM {it}')
        os.makedirs(f'{ckpt_dir}/{it}', exist_ok=True)
        X_miss = X_tr.copy() if it == 0 else np.load(f'{ckpt_dir}/iter_{it}.npy')      # iterasi 0: isian mean
        init_state = f'{ckpt_dir}/{it - 1}/model.pt' if (args.warm_start and it > 0) else None

        t0 = time.time()                                                                  # ---- M-step ----
        net, info = train_mstep(X_miss, M_tr, meta, args, device, f'{ckpt_dir}/{it}', print_model=(it == 0),
                                init_state=init_state)
        if it == 0:
            summary['parameter'] = jumlah_param(net)
        res = {'iterasi': it, 'waktu_mstep_s': time.time() - t0, **info}

        t0 = time.time()                                                                  # ---- E-step train ----
        if M_tr.any():
            rec = estep_train(net, X_tr, M_tr, meta, args, device)
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', rec)
            res['imputasi_train'] = imputation_metrics(rec, data['train']['X_true'], data['train']['mask_feat'], meta)
            print(f'Imputasi train (in-sample) -> {fmt_imp(res["imputasi_train"])}')
        else:
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', X_tr)
        res['waktu_estep_s'] = time.time() - t0

        if it == args.max_iter - 1 or not args.eval_last_only:                            # ---- val & test ----
            for part in args.parts:
                m, pred = evaluasi_bagian(net, data[part], meta, args, device, f'Sampling {part}')
                res[part] = m
                np.save(f'{prefix}_{part}_pred_iter{it}.npy', pred.astype(np.float32))
                tulis(rpath, f'iterasi {it} | {part:<4s} | y {fmt_y(m["y"], is_cls)} | imputasi {fmt_imp(m["imputasi"])} '
                             f'| sampling {m["waktu_sampling_s"]:.1f}s')
        summary['iterasi'].append(res)
        terakhir = res
        with open(f'{prefix}_metrics.json', 'w') as f:
            json.dump(summary, f, indent=2)

    # ---- HASIL UTAMA: akhir x iterasi terakhir ----
    print('=' * 70)
    summary['hasil'] = {part: terakhir[part] for part in args.parts}
    for part in args.parts:
        m = terakhir[part]
        tulis(rpath, f'HASIL akhir x terakhir | {part:<4s} | y {fmt_y(m["y"], is_cls)} | imputasi '
                     f'{fmt_imp(m["imputasi"])}  <- UTAMA')
    waktu_m = sum(r['waktu_mstep_s'] for r in summary['iterasi'])
    tulis(rpath, f'denoiser {args.denoiser} | parameter {summary["parameter"]:,} | total M-step {waktu_m:.0f}s | '
                 f'sampling test iterasi terakhir {terakhir["test"]["waktu_sampling_s"]:.1f}s'
          if 'test' in terakhir else f'denoiser {args.denoiser} | parameter {summary["parameter"]:,}')

    # ---- (opsional) sampling ulang berpasangan: seed tetap, sama untuk semua denoiser ----
    if args.ulang_eval > 0:
        kunci = 'auc' if is_cls else 'rmse'
        ul = {part: [] for part in args.parts}
        for r in range(args.ulang_eval):
            for part in args.parts:
                torch.manual_seed(args.seed_eval + r)
                np.random.seed(args.seed_eval + r)
                m, pred = evaluasi_bagian(net, data[part], meta, args, device, f'Ulang {r} {part}')
                ul[part].append(m)
                np.save(f'{prefix}_{part}_pred_ulang{r}.npy', pred.astype(np.float32))
                tulis(rpath, f'ULANG {r} (seed {args.seed_eval + r}) | {part:<4s} | y {fmt_y(m["y"], is_cls)} | '
                             f'imputasi {fmt_imp(m["imputasi"])}')
        summary['ulang_eval'] = ul
        for part in args.parts:
            v = np.array([m['y'][kunci] for m in ul[part]])
            sd = v.std(ddof=1) if len(v) > 1 else float('nan')
            tulis(rpath, f'ULANG rata-rata | {part:<4s} | {kunci} {v.mean():.4f} +- {sd:.4f} (sd antar-ulangan, '
                         f'{len(v)} ulangan)')

    summary['waktu_total_s'] = time.time() - t_all
    with open(f'{prefix}_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Selesai ({summary["waktu_total_s"]:.0f}s). Hasil: {prefix}_* | checkpoint: {ckpt_dir}')


if __name__ == '__main__':
    main()
