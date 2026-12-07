import os
import copy
import math
import json
import time
import shutil
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score


# ====================================================================================================
# DARI data_loader.py (disalin apa adanya)
# ====================================================================================================
CLIP_MARGIN = 0.05   # margin batas clip sampel = 5% rentang nilai train (per kolom)

DATA_DIR = 'datasets'

PARTS = ['train', 'val', 'test']

def n_bits(n_categories):
    return max(1, (n_categories - 1).bit_length())

def build_cat_maps(df_all, cat_cols):
    """Daftar kategori per kolom dari seluruh data.csv, urut sesuai kemunculan pertama
    (sama dengan dataset.py DiffPuter: data_cat[column].unique())."""
    maps = {}
    for c in cat_cols:
        cats = df_all[c].dropna().unique().tolist()
        bits = n_bits(len(cats))
        codes = np.array([[int(b) for b in format(i, f'0{bits}b')] for i in range(len(cats))],
                         dtype=np.float64)
        maps[c] = {'categories': cats, 'bits': bits, 'codes': codes}
    return maps

def encode_cats(df, cat_cols, cat_maps):
    blocks = []
    for c in cat_cols:
        m = cat_maps[c]
        idx = {v: i for i, v in enumerate(m['categories'])}
        block = np.zeros((len(df), m['bits']))
        for r, v in enumerate(df[c].tolist()):
            if pd.isna(v):
                block[r] = np.nan
            else:
                block[r] = m['codes'][idx[v]]
        blocks.append(block)
    return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(df), 0))

def decode_cats(bits_matrix, cat_cols, cat_maps):
    """Bit (skala 0..1) -> kategori. Pilih kategori valid dengan kode biner terdekat."""
    out, start = {}, 0
    for c in cat_cols:
        m = cat_maps[c]
        b = bits_matrix[:, start:start + m['bits']]
        dist = ((b[:, None, :] - m['codes'][None, :, :]) ** 2).sum(axis=2)
        out[c] = np.array(m['categories'], dtype=object)[dist.argmin(axis=1)]
        start += m['bits']
    return out

def extend_mask(mask_feat, n_num, cat_bits):
    """Mask per kolom asli -> mask per kolom matriks (kategorik diperluas ke tiap bit)."""
    parts = [mask_feat[:, :n_num]]
    for j, bits in enumerate(cat_bits):
        parts.append(np.repeat(mask_feat[:, n_num + j:n_num + j + 1], bits, axis=1))
    return np.concatenate(parts, axis=1)

def make_num_transformer(kind, seed=0):
    if kind == 'quantile':
        from sklearn.preprocessing import QuantileTransformer
        return QuantileTransformer(output_distribution='normal', n_quantiles=1000, subsample=10 ** 9,
                                   random_state=seed)
    if kind == 'yeojohnson':
        from sklearn.preprocessing import PowerTransformer
        return PowerTransformer(method='yeo-johnson', standardize=False)
    raise ValueError(f'num_transform tidak dikenal: {kind}')

def load_split(name, seed, ratio, mech='MAR', data_dir=DATA_DIR, num_transform='none'):
    with open(f'{data_dir}/Info/{name}.json') as f:
        info = json.load(f)
    num_cols, cat_cols, target = info['num_cols'], info['cat_cols'], info['target']
    task = info.get('task_type', 'regression')
    if task not in ('regression', 'classification'):
        raise ValueError(f"task_type tidak dikenal: {task}")
    is_cls = task == 'classification'
    log_target = bool(info.get('log_target', False)) and not is_cls
    n_num, n_feat = len(num_cols), len(num_cols) + len(cat_cols)

    df_all = pd.read_csv(f'{data_dir}/{name}/data.csv')
    cat_maps = build_cat_maps(df_all, cat_cols)
    cat_bits = [cat_maps[c]['bits'] for c in cat_cols]
    classes = sorted(df_all[target].dropna().unique().tolist()) if is_cls else None
    n_y = len(classes) if is_cls else 1

    tag = f'{mech}{int(round(ratio * 100)):02d}'
    raw = {}
    for part in PARTS:
        df = pd.read_csv(f'{data_dir}/{name}/splits/seed{seed}/{part}.csv')

        if ratio > 0:
            mask_feat = np.load(f'{data_dir}/{name}/masks/{tag}/seed{seed}/{part}_mask.npy')
        else:
            mask_feat = np.zeros((len(df), n_feat), dtype=bool)
        mask_feat = mask_feat | df[num_cols + cat_cols].isna().to_numpy()   # missing asli ikut ditandai

        if is_cls:
            Y = encode_onehot(df[target], classes)                          # [n, K], +-0.5
        else:
            y = df[target].to_numpy(dtype=np.float64)
            if log_target:
                y = np.log1p(y)
            Y = y[:, None]

        X = np.concatenate([df[num_cols].to_numpy(dtype=np.float64),
                            encode_cats(df, cat_cols, cat_maps),
                            Y], axis=1)

        mask = np.concatenate([extend_mask(mask_feat, n_num, cat_bits),
                               np.full((len(df), n_y), part != 'train')], axis=1)
        raw[part] = (df, X, mask, mask_feat)

    # mean/std dari nilai TERAMATI di train (mean_std DiffPuter); y train selalu teramati
    _, X_tr, m_tr, _ = raw['train']
    obs = (~m_tr) & ~np.isnan(X_tr)
    cnt = np.maximum(obs.sum(0), 1)
    mean = np.where(obs, X_tr, 0).sum(0) / cnt
    std = np.sqrt((np.where(obs, X_tr - mean, 0) ** 2).sum(0) / cnt)
    std[std == 0] = 1.0
    y_idx = X_tr.shape[1] - n_y
    if is_cls:                         # blok one-hot tidak distandardisasi: (x - 0) / 0.5 / 2 = x
        mean[y_idx:] = 0.0
        std[y_idx:] = 0.5

    # batas clip sampel (skala terstandardisasi): rentang nilai TERAMATI di train +- 5% rentang
    Z = np.where(obs, (X_tr - mean) / std / 2.0, np.nan)
    zmin, zmax = np.nanmin(Z, axis=0), np.nanmax(Z, axis=0)
    margin = CLIP_MARGIN * (zmax - zmin)
    clip_lo, clip_hi = zmin - margin, zmax + margin

    # ---- transformasi fitur numerik (skala MODEL); 'none' -> skala model = skala asli ----
    tf = None
    if num_transform != 'none' and n_num > 0:
        Xn_tr = np.where(obs[:, :n_num], X_tr[:, :n_num], np.nan)          # hanya nilai teramati train
        tfm = make_num_transformer(num_transform, seed)
        n_obs_min = int(obs[:, :n_num].sum(0).min())
        if num_transform == 'quantile':
            tfm.set_params(n_quantiles=max(10, min(1000, n_obs_min)))
        tfm.fit(Xn_tr)
        U_tr = tfm.transform(Xn_tr)
        mean_u = np.nanmean(U_tr, axis=0)
        std_u = np.nanstd(U_tr, axis=0)
        std_u[~(std_u > 0)] = 1.0
        tf = {'kind': num_transform, 'tfm': tfm, 'mean_u': mean_u, 'std_u': std_u}

        def to_model(X):
            Z = (X - mean) / std / 2.0
            U = tfm.transform(X[:, :n_num])
            Z[:, :n_num] = (U - mean_u) / std_u / 2.0
            return Z
        Zm = np.where(obs, to_model(X_tr), np.nan)                       # NaN dipertahankan transformer
        zmin, zmax = np.nanmin(Zm, axis=0), np.nanmax(Zm, axis=0)       # batas clip di skala MODEL
        margin = CLIP_MARGIN * (zmax - zmin)
        clip_lo, clip_hi = zmin - margin, zmax + margin

    data = {}
    for part in PARTS:
        df, X, mask, mask_feat = raw[part]
        X_true = (X - mean) / std / 2.0                                    # skala ASLI (evaluasi)
        X_model = X_true if tf is None else to_model(X)                     # skala MODEL (input)
        X_obs = np.where(mask | np.isnan(X_model), 0.0, X_model)
        data[part] = {'df': df, 'X_true': X_true, 'X_obs': X_obs,
                      'mask': mask, 'mask_feat': mask_feat}

    meta = {
        'name': name, 'seed': seed, 'ratio': ratio, 'mech': mech,
        'num_cols': num_cols, 'cat_cols': cat_cols, 'target': target,
        'log_target': log_target, 'n_num': n_num, 'cat_bits': cat_bits,
        'cat_maps': cat_maps, 'y_idx': y_idx, 'dim': X_tr.shape[1],
        'mean': mean, 'std': std, 'clip_lo': clip_lo, 'clip_hi': clip_hi,
        'task': task, 'y_cols': list(range(y_idx, X_tr.shape[1])), 'classes': classes,
        'num_transform': num_transform, 'tf': tf,
    }
    return data, meta

def model_to_eval(Xs, meta):
    """Matriks skala MODEL (hasil model, mis. rata-rata sampel / isian E-step) -> skala ASLI (z-score nilai asli),
    agar metrik imputasi & CSV sebanding dengan 'none'. Tanpa transformasi: dikembalikan apa adanya (objek sama).
    Hanya kolom fitur numerik yang berubah."""
    tf = meta.get('tf')
    if tf is None:
        return Xs
    n = meta['n_num']
    out = np.array(Xs, dtype=np.float64, copy=True)
    U = out[..., :n] * 2.0 * tf['std_u'] + tf['mean_u']
    shp = U.shape
    Xraw = tf['tfm'].inverse_transform(U.reshape(-1, n)).reshape(shp)
    out[..., :n] = (Xraw - meta['mean'][:n]) / meta['std'][:n] / 2.0
    return out

def encode_onehot(series, classes):
    """Label kelas -> one-hot +-0.5 [n, K]. Label di luar daftar kelas -> error."""
    idx = {v: i for i, v in enumerate(classes)}
    lab = series.tolist()
    miss = [v for v in lab if v not in idx]
    if miss:
        raise ValueError(f'label target tidak dikenal: {miss[:5]}')
    Y = np.full((len(lab), len(classes)), -0.5)
    Y[np.arange(len(lab)), [idx[v] for v in lab]] = 0.5
    return Y

def y_true_index(df, meta):
    """Indeks kelas benar (0..K-1) untuk DataFrame bagian mana pun (klasifikasi)."""
    idx = {v: i for i, v in enumerate(meta['classes'])}
    return np.array([idx[v] for v in df[meta['target']].tolist()], dtype=np.int64)

def load_ids(path, n):
    """Indeks baris asli (kolom 'id' di CSV hasil). Bila file tidak ada / rusak (mis. terbaca sebagai pickle/objek)
    / panjangnya tidak cocok -> peringatan dan pakai 0..n-1 (hanya label, tidak memengaruhi model & metrik)."""
    try:
        a = np.load(path, allow_pickle=False)
        if a.ndim == 1 and len(a) == n and np.issubdtype(a.dtype, np.integer):
            return a
        why = f'dtype {a.dtype}, bentuk {a.shape} (harap {n} bilangan bulat)'
    except FileNotFoundError:
        why = 'file tidak ada'
    except Exception as e:                                   # pickle/objek, null byte, terpotong, dll.
        why = f'{type(e).__name__}: {str(e)[:80]}'
    print(f'[PERINGATAN] {path} tidak bisa dipakai ({why}) -> kolom id = 0..{n - 1}. Jalankan cek_data.py.')
    return np.arange(n)

def clip_bounds(meta):
    return meta['clip_lo'], meta['clip_hi']

def inverse_transform(Xs, meta):
    """Matriks terstandardisasi -> DataFrame skala asli (numerik, kategorik, y)."""
    X = Xs * 2.0 * meta['std'] + meta['mean']
    n_num, y_idx = meta['n_num'], meta['y_idx']
    out = pd.DataFrame(X[:, :n_num], columns=meta['num_cols'])
    cats = decode_cats(X[:, n_num:y_idx], meta['cat_cols'], meta['cat_maps'])
    for c in meta['cat_cols']:
        out[c] = cats[c]
    if meta.get('task', 'regression') == 'classification':
        out[meta['target']] = np.array(meta['classes'], dtype=object)[X[:, y_idx:].argmax(axis=1)]
        return out
    y = X[:, y_idx]
    out[meta['target']] = np.expm1(y) if meta['log_target'] else y
    return out

def inverse_y(y_model, meta):
    """Kolom y skala MODEL (z/2, array bentuk apa pun) -> skala EVALUASI standar-log:
    (log1p(y) - mean_train) / std_train (tanpa log bila log_target = false). Hanya regresi."""
    if meta.get('task', 'regression') == 'classification':
        raise ValueError('inverse_y hanya untuk regresi; klasifikasi memakai blok one-hot meta["y_cols"]')
    return np.asarray(y_model, dtype=np.float64) * 2.0

def y_true_z(df, meta):
    """y sebenarnya (DataFrame bagian mana pun) -> skala standar-log (sama dengan inverse_y). Hanya regresi."""
    i = meta['y_idx']
    y = df[meta['target']].to_numpy(dtype=np.float64)
    if meta['log_target']:
        y = np.log1p(y)
    return (y - meta['mean'][i]) / meta['std'][i]


# ====================================================================================================
# DARI run_diffputer.py (disalin apa adanya)
# ====================================================================================================
class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)

class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=512):
        super().__init__()
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2), nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t), nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))

    def forward(self, x, noise_labels):
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        emb = self.time_embed(emb)
        return self.mlp(self.proj(x) + emb)

class Precond(nn.Module):
    def __init__(self, denoise_fn, sigma_min=0, sigma_max=float('inf'), sigma_data=0.5):
        super().__init__()
        self.sigma_min, self.sigma_max, self.sigma_data = sigma_min, sigma_max, sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x, sigma):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        sd = self.sigma_data
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sd ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        F_x = self.denoise_fn_F(c_in * x, c_noise.flatten())
        return c_skip * x + c_out * F_x.to(torch.float32)

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80, 7

S_CHURN, S_MIN, S_MAX, S_NOISE = 1, 0, float('inf'), 1

def sample_step(net, num_steps, i, t_cur, t_next, x_next):
    x_cur = x_next
    gamma = min(S_CHURN / num_steps, np.sqrt(2) - 1) if S_MIN <= t_cur <= S_MAX else 0
    t_hat = net.round_sigma(t_cur + gamma * t_cur)
    x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * torch.randn_like(x_cur)
    denoised = net(x_hat, t_hat).to(torch.float32)
    d_cur = (x_hat - denoised) / t_hat
    x_next = x_hat + (t_next - t_hat) * d_cur
    if i < num_steps - 1:
        denoised = net(x_next, t_next).to(torch.float32)
        d_prime = (x_next - denoised) / t_next
        x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next

@torch.no_grad()
def impute_mask(net, x, mask, num_steps=50, resample=20):
    """x: nilai diketahui (sel tersembunyi = 0); mask: 1 = ditebak. Sama dengan DiffPuter."""
    device = x.device
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
    sigma_min, sigma_max = max(SIGMA_MIN, net.sigma_min), min(SIGMA_MAX, net.sigma_max)
    t_steps = (sigma_max ** (1 / RHO) + step_indices / (num_steps - 1) *
               (sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    mask = mask.to(torch.float32)
    x_t = torch.randn_like(x) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        reps = resample if i < num_steps - 1 else 1
        for j in range(reps):
            x_known = x + torch.randn_like(x) * t_next
            x_unknown = sample_step(net, num_steps, i, t_cur, t_next, x_t)
            x_t_prev = x_known * (1 - mask) + x_unknown * mask
            if j == reps - 1:
                x_t = x_t_prev
            else:
                x_t = x_t_prev + torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt()
    return x_t

@torch.no_grad()
def impute_once(net, X_obs, mask, num_steps, resample, chunk_rows, device):
    """Satu trial imputasi untuk semua baris (diproses per potongan bila datanya besar).
    Sel yang diketahui tetap nilai asli (rec_X * mask + impute_X * (1 - mask))."""
    out = np.empty_like(X_obs, dtype=np.float32)
    for s in range(0, X_obs.shape[0], chunk_rows):
        xb = torch.tensor(X_obs[s:s + chunk_rows], dtype=torch.float32, device=device)
        mb = torch.tensor(mask[s:s + chunk_rows], dtype=torch.float32, device=device)
        rec = impute_mask(net, xb, mb, num_steps, resample)
        out[s:s + chunk_rows] = (rec * mb + xb * (1 - mb)).cpu().numpy()
    return out

def clip_generated(R, mask, bounds, desc=''):
    """Batasi nilai HASIL GENERATE (sel mask = 1) ke rentang data train +- margin (skala terstandardisasi).
    Sel yang diketahui tidak disentuh. Mencegah satu lintasan sampling yang lepas kendali merusak
    rata-rata (dan expm1 pada target log). Mencetak jumlah sel yang terpotong."""
    if bounds is None:
        return R
    lo, hi = bounds
    m = np.broadcast_to(np.asarray(mask, dtype=bool), R.shape)
    C = np.clip(R, lo, hi)
    k = int(((C != R) & m).sum())
    if k:
        print(f'[clip] {desc}: {k} sel hasil generate dipotong ke rentang train '
              f'({k / max(int(m.sum()), 1) * 100:.4f}% sel yang ditebak)')
    return np.where(m, C, R)

def run_trials(net, X_obs, mask, args, device, desc, bounds=None):
    """Loop num_trials seperti main.py DiffPuter. Kembali: array [num_trials, n, d].
    bounds = (lo, hi) dari data_loader.clip_bounds(meta) -> hasil generate di-clip."""
    recs = []
    for _ in tqdm(range(args.num_trials), desc=desc):
        recs.append(impute_once(net, X_obs, mask, args.num_steps, args.resample, args.chunk_rows, device))
    return clip_generated(np.stack(recs, axis=0), mask, bounds, desc)

def imputation_metrics(rec_mean, X_true, mask_feat, meta):
    """Seperti get_eval DiffPuter: MAE/RMSE fitur numerik di sel yang di-mask
    (skala terstandardisasi, X*2 seperti main.py) dan ACC fitur kategorik.
    Hanya sel FITUR yang missing yang dihitung (kolom y tidak ikut).

    Dua versi ACC:
      acc          : KETAT, aturan repo DiffPuter (recover_num_cat di baselines): tiap bit dibulatkan
                     (> 0.5 -> 1), dibaca sebagai biner; kode yang tidak dipakai kategori mana pun
                     dihitung SALAH.  -> angka utama
      acc_terdekat : kategori valid dengan kode biner terdekat (decode_cats).  -> catatan tambahan
    Kembali: (mae, rmse, acc, acc_terdekat)
    rec_mean di skala MODEL; bila ada transformasi fitur numerik (meta['tf']) dikembalikan dulu ke skala asli
    (model_to_eval). X_true selalu di skala asli. Tanpa transformasi: tidak ada perubahan."""
    rec_mean = model_to_eval(rec_mean, meta)
    n_num = meta['n_num']
    m_num = mask_feat[:, :n_num]
    if m_num.any():
        diff = (rec_mean[:, :n_num] - X_true[:, :n_num])[m_num] * 2
        mae, rmse = float(np.abs(diff).mean()), float(np.sqrt((diff ** 2).mean()))
    else:
        mae = rmse = float('nan')
    acc = acc_n = float('nan')
    if meta['cat_cols']:
        m_cat = mask_feat[:, n_num:]
        if m_cat.any():
            true = inverse_transform(X_true, meta)
            # versi terdekat
            pred = inverse_transform(rec_mean, meta)
            hits_n = [(pred[c].astype(str).values == true[c].astype(str).values)[m_cat[:, j]]
                      for j, c in enumerate(meta['cat_cols'])]
            acc_n = float(np.concatenate(hits_n).mean())
            # versi ketat (repo DiffPuter)
            bits = (rec_mean * 2.0 * meta['std'] + meta['mean'])[:, n_num:meta['y_idx']]
            hits, start = [], 0
            for j, c in enumerate(meta['cat_cols']):
                cm = meta['cat_maps'][c]
                b = (bits[:, start:start + cm['bits']] > 0.5).astype(np.int64)
                code = (b * (2 ** np.arange(cm['bits'] - 1, -1, -1))).sum(1)   # bit pertama = paling kiri
                idx_true = {v: i for i, v in enumerate(cm['categories'])}
                t = np.array([idx_true.get(v, -1) for v in true[c].tolist()])
                hits.append((code == t)[m_cat[:, j]])                         # kode tak valid -> salah
                start += cm['bits']
            acc = float(np.concatenate(hits).mean())
    return mae, rmse, acc, acc_n

def crps_fair(samples, y):
    """samples [N, n], y [n] -> rata-rata CRPS (versi fair/tak bias)."""
    N = samples.shape[0]
    t1 = np.abs(samples - y[None, :]).mean(0)
    t2 = np.abs(samples[:, None, :] - samples[None, :, :]).sum((0, 1)) / (2 * N * (N - 1))
    return float((t1 - t2).mean())


# ====================================================================================================
# DARI run_usulan.py (disalin apa adanya)
# ====================================================================================================
def estep_train(net, X_tr, M_tr, args, device, bounds=None):
    """E-step: isi sel yang hilang di data train.
    - DiffPuter asli (default): RATA-RATA num_trials sampel.
    - [Mod 3] Stochastic EM (args.sem = True): SATU sampel acak (1 trial), sehingga variasi
      bersyarat tetap terbawa ke iterasi berikutnya (Celeux & Diebolt 1985)."""
    if getattr(args, 'sem', False):
        a1 = copy.copy(args)
        a1.num_trials = 1
        return run_trials(net, X_tr, M_tr, a1, device, 'In-sample imputation (SEM, 1 sampel)', bounds)[0]
    return run_trials(net, X_tr, M_tr, args, device, 'In-sample imputation', bounds).mean(0)

def build_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--dataset', required=True)
    p.add_argument('--ratio', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mech', default='MAR')
    p.add_argument('--varian', default='auto', help="'auto' = dibuat dari modifikasi yang aktif")
    # setting DiffPuter (sama dengan run_diffputer.py)
    p.add_argument('--max_iter', type=int, default=5)
    p.add_argument('--max_epochs', type=int, default=10001)
    p.add_argument('--patience', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--hid_dim', type=int, default=1024)
    p.add_argument('--num_steps', type=int, default=50)
    p.add_argument('--resample', type=int, default=20)
    p.add_argument('--num_trials', type=int, default=20)
    p.add_argument('--chunk_rows', type=int, default=50000)
    p.add_argument('--parts', nargs='+', default=['test'])
    p.add_argument('--eval_last_only', action='store_true')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out_dir', default='results_zlog')
    p.add_argument('--gpu', type=int, default=0)
    return p


# ====================================================================================================
# DARI run_usulan_mask.py (disalin apa adanya)
# ====================================================================================================
class MLPDiffusionMask(nn.Module):
    """Sama dengan MLPDiffusion DiffPuter, kecuali lapisan proj menerima [x, c] (2d)."""
    def __init__(self, d_in, dim_t=512):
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
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        return self.mlp(self.proj(torch.cat([x, c], dim=1)) + emb)

class PrecondMask(nn.Module):
    """Precond EDM DiffPuter + penanda c. c=None -> semua 1 (mode full noise = asli),
    sehingga impute_mask/run_trials asli bisa dipakai apa adanya untuk E-step."""
    def __init__(self, denoise_fn, sigma_min=0, sigma_max=float('inf'), sigma_data=0.5):
        super().__init__()
        self.sigma_min, self.sigma_max, self.sigma_data = sigma_min, sigma_max, sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x, sigma, c=None):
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
        x_in = c_in * x * c + x * (1 - c)                 # sel bersih tidak diskalakan
        F_x = self.denoise_fn_F(x_in, c, c_noise.flatten())
        return c_skip * x + c_out * F_x.to(torch.float32)

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

def build_net_mask(dim, args, device, print_model):
    denoise_fn = MLPDiffusionMask(dim, args.hid_dim).to(device)
    if print_model:
        print(denoise_fn)
    return PrecondMask(denoise_fn).to(device)

def edm_loss_mask(net, data, c, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    """EDMLoss DiffPuter dengan penanda: noise & loss hanya di sel c = 1. Kembali error [B, d]
    (sel c = 0 bernilai 0)."""
    sigma = (torch.randn(data.shape[0], device=data.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    n = torch.randn_like(data) * sigma.unsqueeze(1) * c
    D = net(data + n, sigma, c)
    return weight.unsqueeze(1) * (D - data) ** 2 * c

def add_mask_args(p):
    p.add_argument('--p_cond', type=float, default=0.5, help='peluang baris kondisional saat training')
    p.add_argument('--resample_test', type=int, default=None,
                   help='loop resample saat test (default = --resample, yaitu 20 seperti asli)')
    return p


# ====================================================================================================
# DARI run_usulan_plr_mask_sem_lamfix.py (disalin apa adanya)
# ====================================================================================================
class PeriodicPLR(nn.Module):
    """x [B, m] -> [B, m * d_emb]. Parameter terpisah per kolom."""
    def __init__(self, n_cols, n_freq=48, d_emb=24, sigma=1.0):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_cols, n_freq) * sigma)          # c_jk
        bound = 1 / math.sqrt(2 * n_freq)
        self.W = nn.Parameter(torch.empty(n_cols, 2 * n_freq, d_emb).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(n_cols, d_emb).uniform_(-bound, bound))

    def forward(self, x):
        z = 2 * math.pi * self.freq[None] * x[..., None]                       # [B, m, K]
        v = torch.cat([torch.sin(z), torch.cos(z)], dim=-1)                    # [B, m, 2K]
        e = torch.relu(torch.einsum('bmk,mke->bme', v, self.W) + self.b[None]) # [B, m, d_emb]
        return e.flatten(1)

class MLPDiffusionPLR(nn.Module):
    """MLPDiffusion DiffPuter + penanda c; kolom numerik masuk lewat PLR, bit kategorik apa adanya."""
    def __init__(self, d_in, num_idx, dim_t=512, n_freq=48, d_emb=24, sigma=1.0):
        super().__init__()
        self.num_idx = list(num_idx)
        self.other_idx = [j for j in range(d_in) if j not in set(self.num_idx)]
        self.plr = PeriodicPLR(len(self.num_idx), n_freq, d_emb, sigma)
        self.proj = nn.Linear(len(self.num_idx) * d_emb + len(self.other_idx) + d_in, dim_t)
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
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        h = torch.cat([self.plr(x[:, self.num_idx]), x[:, self.other_idx], c], dim=1)
        return self.mlp(self.proj(h) + emb)


# ======================================================================
# Denoiser alternatif (--denoiser). 'mlp' (default) = jaringan v2 apa adanya (PLR / MLP + c / DiffPuter asli).
# d1-d5 menggantikan denoise_fn; dibungkus PrecondMask (+ PrecondMaskCE untuk klasifikasi) seperti biasa.
# Antarmuka sama: F = denoise_fn(x_in [B,d], c [B,d], c_noise [B]) -> [B,d]. Butuh --no_plr.
#   d1: MLP v2 (input [x,c], sigma dijumlah sekali) + KEPALA y TERPISAH
#   d2: d1 + badan residual + LayerNorm (--n_blok)
#   d3: d2 + adaLN-Zero per blok (sigma -> skala/geser/gerbang; lewat vektor kecil --d_mod)
#   d4: d3 + token per kolom asli (Linear per kolom + embedding status c + identitas kolom, --d_tok)
#   d5: transformer antar kolom (--d_model, --n_lapis, --n_head; adaLN-Zero per lapis)
# ======================================================================
def embed_sigma(map_noise, time_embed, noise_labels):
    """c_noise [B] -> vektor s [B, dim] (cara DiffPuter, termasuk penukaran sin/cos)."""
    emb = map_noise(noise_labels)
    emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
    return time_embed(emb)


def kelompok_kolom(args, dim):
    """(awal, lebar) per kolom ASLI: numerik 1 kolom | kategorik = semua bitnya | blok y (kelompok TERAKHIR)."""
    g = [(i, 1) for i in range(args.n_num)]
    for ci in args.cat_info:
        g.append((ci['cols'][0], len(ci['cols'])))
    g.append((args.y_cols[0], dim - args.y_cols[0]))
    return g


class TokenPerKolom(nn.Module):
    """e_j = W_j x_j + status(c_j) + identitas_j -> [B, J, d_tok]; c_j dari kolom pertama kelompok."""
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
    """Kepala fitur Linear(h -> kolom fitur) + kepala y Linear(h -> h/2) -> SiLU -> Linear(h/2 -> n_y)."""
    def __init__(self, h, n_fitur, n_y):
        super().__init__()
        self.fitur = nn.Linear(h, n_fitur)
        self.y = nn.Sequential(nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, n_y))

    def forward(self, h):
        return torch.cat([self.fitur(h), self.y(h)], dim=1)


class BlokResidual(nn.Module):
    """h <- h + gerbang * MLP(modulasi(LayerNorm(h))). Tanpa adaLN: gerbang 1, LayerNorm affine biasa.
    adaLN-Zero: (gamma, beta, alpha) = Linear(s_mod), inisialisasi NOL -> blok = identitas di awal training."""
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


class ResMLPDenoiser(nn.Module):
    """d1-d4 (satu kelas, saklar per komponen). sigma tetap dijumlahkan ke input seperti MLP v2."""
    def __init__(self, dim, groups, h, n_blok, residual, adaln, token, d_tok, d_mod=256):
        super().__init__()
        y0 = groups[-1][0]
        self.residual, self.adaln, self.token = residual, adaln, token
        if token:
            self.tok = TokenPerKolom(groups, d_tok)
            self.proj = nn.Linear(len(groups) * d_tok, h)
        else:
            self.proj = nn.Linear(2 * dim, h)
        self.map_noise = PositionalEmbedding(num_channels=h)
        self.time_embed = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        if residual:
            if adaln:
                self.mod_s = nn.Sequential(nn.SiLU(), nn.Linear(h, d_mod), nn.SiLU())
            self.blok = nn.ModuleList([BlokResidual(h, adaln, d_mod) for _ in range(n_blok)])
            self.norm_akhir = nn.LayerNorm(h, elementwise_affine=not adaln)
            if adaln:
                self.mod_akhir = nn.Linear(d_mod, 2 * h)
                nn.init.zeros_(self.mod_akhir.weight)
                nn.init.zeros_(self.mod_akhir.bias)
        else:                                                    # badan MLP v2 tanpa lapisan keluaran terakhir
            self.badan = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, 2 * h), nn.SiLU(),
                                       nn.Linear(2 * h, h), nn.SiLU())
        self.kepala = KepalaKeluaran(h, y0, dim - y0)

    def forward(self, x, c, noise_labels):
        s = embed_sigma(self.map_noise, self.time_embed, noise_labels)
        z = self.proj(self.tok(x, c).flatten(1)) if self.token else self.proj(torch.cat([x, c], dim=1))
        h = z + s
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


class LapisTransformer(nn.Module):
    """x <- x + a1 * Attn(mod(LN(x))); x <- x + a2 * FFN(mod(LN(x))); adaLN-Zero dari s (DiT)."""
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
    """d5: token per kolom -> n_lapis x LapisTransformer -> keluaran per token; token y -> kepala y."""
    def __init__(self, dim, groups, d_model, n_lapis, n_head):
        super().__init__()
        self.groups = groups
        self.tok = TokenPerKolom(groups, d_model)
        self.map_noise = PositionalEmbedding(num_channels=d_model)
        self.time_embed = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.lapis = nn.ModuleList([LapisTransformer(d_model, n_head) for _ in range(n_lapis)])
        self.norm_akhir = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mod_akhir = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.mod_akhir[1].weight)
        nn.init.zeros_(self.mod_akhir[1].bias)
        self.keluar = nn.ModuleList([nn.Linear(d_model, w) for _, w in groups[:-1]])
        self.kepala_y = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, groups[-1][1]))

    def forward(self, x, c, noise_labels):
        s = embed_sigma(self.map_noise, self.time_embed, noise_labels)
        t = self.tok(x, c) + s.unsqueeze(1)
        for L in self.lapis:
            t = L(t, s)
        geser, skala = self.mod_akhir(s).unsqueeze(1).chunk(2, dim=2)
        t = self.norm_akhir(t) * (1 + skala) + geser
        out = [self.keluar[j](t[:, j]) for j in range(len(self.groups) - 1)]
        out.append(self.kepala_y(t[:, -1]))
        return torch.cat(out, dim=1)


def build_denoiser_alt(dim, args):
    """Bangun denoise_fn d1-d5 (belum dibungkus Precond)."""
    k, g = args.denoiser, kelompok_kolom(args, dim)
    if k == 'd5':
        return TransformerDenoiser(dim, g, args.d_model, args.n_lapis, args.n_head)
    return ResMLPDenoiser(dim, g, args.hid_dim, args.n_blok, residual=k != 'd1', adaln=k in ('d3', 'd4'),
                          token=k == 'd4', d_tok=args.d_tok, d_mod=args.d_mod)


# ====================================================================================================
# DARI metode_usulan_cls_v2.py (disalin apa adanya; sisipan --denoiser ditandai [DENOISER])
# ====================================================================================================
GROUP = 'usulan_denoiser'          # [DENOISER] folder terpisah dari run v2 (usulan_cls_standar)
EPS = 1e-6


# ======================================================================
# Jaringan
# ======================================================================
class PrecondMaskCE(PrecondMask):
    """Head klasifikasi untuk blok y: keluaran mentah F_x kolom y = LOGIT; denoiser blok y = softmax(logit)
    = peluang kelas = taksiran E[y_onehot {0,1} | x_t]. Kolom fitur = PrecondMask (tidak berubah)."""
    def __init__(self, base, y_cols):
        super().__init__(base.denoise_fn_F, base.sigma_min, base.sigma_max, base.sigma_data)
        self.y_cols = list(y_cols)

    def forward_logits(self, x, sigma, c=None):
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
        x_in = c_in * x * c + x * (1 - c)
        F_x = self.denoise_fn_F(x_in, c, c_noise.flatten()).to(torch.float32)
        D = c_skip * x + c_out * F_x
        logits = F_x[:, self.y_cols]
        D = torch.cat([D[:, :self.y_cols[0]], torch.softmax(logits, dim=1), D[:, self.y_cols[-1] + 1:]], dim=1)
        return D, logits

    def forward(self, x, sigma, c=None):
        return self.forward_logits(x, sigma, c)[0]


def build_net(dim, args, device, print_model):
    if args.denoiser != 'mlp':                                      # [DENOISER] d1-d5 (+ penanda c)
        denoise_fn = build_denoiser_alt(dim, args).to(device)
        if print_model:
            print(denoise_fn)
            print(f'[denoiser {args.denoiser}] parameter = {sum(p.numel() for p in denoise_fn.parameters()):,}')
        net = PrecondMask(denoise_fn).to(device)
    elif args.plr:                                                  # PLR (+ penanda c)
        if args.task == 'regression':
            y_plr = [args.y_cols[0]]                                  # regresi: y selalu lewat PLR
        else:
            y_plr = list(args.y_cols) if args.plr_y else []           # klasifikasi: blok y lewat PLR bila --plr_y
        num_idx = list(range(args.n_num)) + y_plr
        denoise_fn = MLPDiffusionPLR(dim, num_idx, args.hid_dim, args.plr_k, args.plr_dim,
                                     args.plr_sigma).to(device)
        if print_model:
            print(denoise_fn)
            print(f'[PLR] {len(num_idx)} kolom numerik lewat PLR; {len(denoise_fn.other_idx)} kolom apa adanya; '
                  f'parameter = {sum(p.numel() for p in denoise_fn.parameters()):,}')
        net = PrecondMask(denoise_fn).to(device)
    elif args.masking:                                              # MLP input [x, c]
        net = build_net_mask(dim, args, device, print_model)
    else:                                                           # DiffPuter asli, tanpa c
        denoise_fn = MLPDiffusion(dim, args.hid_dim).to(device)
        if print_model:
            print(denoise_fn)
        net = Precond(denoise_fn).to(device)
    if args.loss_y == 'ce':
        net = PrecondMaskCE(net, args.y_cols).to(device)
    return net


# ======================================================================
# Loss & M-step
# ======================================================================
def make_cond_y(mask_rows, p, y_cols):
    """Penanda c: dengan peluang p sebuah baris kondisional (fitur teramati bersih, c = 0; fitur bolong & semua
    kolom y ditebak, c = 1); sisanya full noise (c = 1 semua)."""
    B, d = mask_rows.shape
    c_cond = mask_rows.clone()
    c_cond[:, y_cols] = 1.0
    is_cond = (torch.rand(B, 1, device=mask_rows.device) < p).float()
    return is_cond * c_cond + (1 - is_cond) * torch.ones_like(c_cond)


def edm_loss_full(net, data, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    """Loss EDM DiffPuter (semua kolom diberi noise), error PER SEL."""
    sigma = (torch.randn(data.shape[0], device=data.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    n = torch.randn_like(data) * sigma.unsqueeze(1)
    D = net(data + n, sigma)
    return weight.unsqueeze(1) * (D - data) ** 2


def edm_loss_ce(net, data, c, y_cols, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
    """Fitur: loss EDM (urutan acak = edm_loss_mask). Blok y: cross-entropy logit vs kelas benar.
    Kembali (error fitur per sel dengan kolom y = 0, CE per baris)."""
    sigma = (torch.randn(data.shape[0], device=data.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    n = torch.randn_like(data) * sigma.unsqueeze(1) * c
    D, logits = net.forward_logits(data + n, sigma, c)
    err = weight.unsqueeze(1) * (D - data) ** 2 * c
    err[:, y_cols] = 0.0
    ce = torch.nn.functional.cross_entropy(logits, data[:, y_cols].argmax(1), reduction='none')
    return err, ce


def ce_hi_loss(net, data, mask_rows, y_cols, s_min, s_max):
    """[--ce_hi] CE blok y di sigma tinggi, semua baris KONDISIONAL (fitur teramati bersih, fitur bolong & y ditebak).
    sigma ~ log-uniform[s_min, s_max]. Kembali CE per baris."""
    c = mask_rows.clone()
    c[:, y_cols] = 1.0
    lo, hi = math.log(s_min), math.log(s_max)
    sigma = torch.exp(lo + (hi - lo) * torch.rand(data.shape[0], device=data.device))
    n = torch.randn_like(data) * sigma.unsqueeze(1) * c
    _, logits = net.forward_logits(data + n, sigma, c)
    return torch.nn.functional.cross_entropy(logits, data[:, y_cols].argmax(1), reduction='none')


@torch.no_grad()
def probe_val(net, Xv, Mv, yv, y_cols, sigmas, seed):
    """[--probe_every] 1 forward kondisional per sigma pada VAL (c = mask val: fitur bolong & y). Noise dari Generator
    sendiri (seed tetap -> noise sama tiap probe, RNG training tidak tersentuh). Kembali {sigma: (CE, AUC)}."""
    was_training = net.training
    net.eval()
    g = torch.Generator(device=Xv.device)
    g.manual_seed(seed)
    out = {}
    for s in sigmas:
        sig = torch.full((Xv.shape[0],), float(s), device=Xv.device)
        n = torch.randn(Xv.shape, generator=g, device=Xv.device) * float(s) * Mv
        _, logits = net.forward_logits(Xv + n, sig, Mv)
        ce = torch.nn.functional.cross_entropy(logits, yv).item()
        P = torch.softmax(logits, 1).cpu().numpy()
        out[float(s)] = (ce, cls_metrics(P, yv.cpu().numpy())['auc'])
    if was_training:
        net.train()
    return out


def train_mstep(train_data, train_mask, dim, args, device, ckpt_iter_dir, print_model, probe_data=None,
                init_state=None):
    """M-step. Loss = (sum lambda(sigma) * w_kolom * c * (D - x)^2 [+ ce_weight * sum CE_y] [+ ce_hi * sum CE_hi])
    / sum c, early stopping dari loss tanpa bobot kolom. probe_data = (X_obs, mask, y) val untuk --probe_every.
    Kembali (net, riwayat probe)."""
    X = torch.tensor(train_data, dtype=torch.float32, device=device)
    M = torch.tensor(train_mask, dtype=torch.float32, device=device)
    net = build_net(dim, args, device, print_model)
    if init_state is not None:                                        # [--warm_start] lanjut dari iterasi sebelumnya
        net.load_state_dict(torch.load(init_state, map_location=device))
        print(f'[warm_start] M-step mulai dari {init_state}')
    ema_net = None
    if args.ema > 0:                                                  # [--ema] salinan bobot rata-rata bergerak
        ema_net = copy.deepcopy(net)
        for q in ema_net.parameters():
            q.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.9, patience=50)
    col_w = torch.ones(dim, device=device)
    col_w[args.y_cols] = args.lam / len(args.y_cols)
    simpan_net = ema_net if ema_net is not None else net              # bobot yang disimpan & dipakai
    n_upd = 0

    pakai_probe = args.loss_y == 'ce' and args.probe_every > 0 and probe_data is not None
    if pakai_probe:
        Xv = torch.tensor(probe_data[0], dtype=torch.float32, device=device)
        Mv = torch.tensor(probe_data[1], dtype=torch.float32, device=device)
        yv = torch.tensor(probe_data[2], dtype=torch.long, device=device)
    riwayat, best_v = [], float('inf')

    best, patience = float('inf'), 0
    n = X.shape[0]
    net.train()
    pbar = tqdm(range(args.max_epochs), desc='Training')
    for epoch in pbar:
        perm = torch.randperm(n, device=device)
        tot_err, tot_cnt = 0.0, 0.0
        for s in range(0, n, args.batch_size):
            idx = perm[s:s + args.batch_size]
            if args.masking:
                c = make_cond_y(M[idx], args.p_cond, args.y_cols)
            if args.loss_y == 'ce':
                if not args.masking:
                    c = torch.ones_like(X[idx])
                err, ce = edm_loss_ce(net, X[idx], c, args.y_cols)
                cnt = c.sum()
                loss = (err.sum() + args.ce_weight * ce.sum()) / cnt
                err_log = err.detach().sum().item() + ce.detach().sum().item()
                if args.ce_hi > 0:                                    # [--ce_hi] CE di sigma tinggi
                    ce2 = ce_hi_loss(net, X[idx], M[idx], args.y_cols, args.ce_hi_min, args.ce_hi_max)
                    loss = loss + args.ce_hi * ce2.sum() / cnt
                    err_log += ce2.detach().sum().item()
            else:
                if args.masking:
                    err = edm_loss_mask(net, X[idx], c)
                    cnt = c.sum()
                else:
                    err = edm_loss_full(net, X[idx])
                    cnt = torch.tensor(float(err.numel()), device=device)
                loss = (err * col_w).sum() / cnt
                err_log = err.detach().sum().item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema_net is not None:                                   # peluruhan dengan pemanasan: awal training
                n_upd += 1                                            # EMA tidak terseret bobot acak awal
                dk = min(args.ema, (1 + n_upd) / (10 + n_upd))
                with torch.no_grad():
                    for q_e, q in zip(ema_net.parameters(), net.parameters()):
                        q_e.mul_(dk).add_(q.detach(), alpha=1 - dk)
            tot_err += err_log
            tot_cnt += cnt.item()
        cur = tot_err / tot_cnt
        sched.step(cur)
        if pakai_probe and (epoch % args.probe_every == 0):           # [--probe_every] diagnosa val
            pr = probe_val(simpan_net, Xv, Mv, yv, args.y_cols, args.probe_sigmas, seed=12345)
            ce_v = float(np.mean([v[0] for v in pr.values()]))
            riwayat.append({'epoch': epoch, 'loss_train': cur, 'ce_val_rata': ce_v,
                            **{f'ce_s{s:g}': v[0] for s, v in pr.items()},
                            **{f'auc_s{s:g}': v[1] for s, v in pr.items()}})
            if args.val_ckpt and ce_v < best_v:                       # [--val_ckpt] simpan model val terbaik
                best_v = ce_v
                torch.save(simpan_net.state_dict(), f'{ckpt_iter_dir}/model_val.pt')
        if cur < best:
            best, patience = cur, 0
            torch.save(simpan_net.state_dict(), f'{ckpt_iter_dir}/model.pt')
        else:
            patience += 1
            if patience == args.patience:
                print('Early stopping')
                break
        pbar.set_postfix(loss=cur)
    pbar.close()
    pilih = f'{ckpt_iter_dir}/model_val.pt' if (args.val_ckpt and os.path.exists(f'{ckpt_iter_dir}/model_val.pt')) \
        else f'{ckpt_iter_dir}/model.pt'
    net.load_state_dict(torch.load(pilih, map_location=device))
    net.eval()
    if riwayat:
        b = min(riwayat, key=lambda r: r['ce_val_rata'])
        print(f'[probe val] epoch berhenti {epoch} | CE val rata-rata terbaik {b["ce_val_rata"]:.4f} di epoch '
              f'{b["epoch"]} | akhir {riwayat[-1]["ce_val_rata"]:.4f} | checkpoint dipakai: {os.path.basename(pilih)}')
    return net, {'epoch_berhenti': epoch, 'checkpoint': os.path.basename(pilih), 'riwayat': riwayat}


# ======================================================================
# Sampling uji + rekam output denoiser kolom y (untuk posterior mean)
# ======================================================================
def _t_steps(net, num_steps, device):
    step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
    sigma_min, sigma_max = max(SIGMA_MIN, net.sigma_min), min(SIGMA_MAX, net.sigma_max)
    t = (sigma_max ** (1 / RHO) + step_indices / (num_steps - 1) *
         (sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    return torch.cat([net.round_sigma(t), torch.zeros_like(t[:1])])


@torch.no_grad()
def impute_cond_record(net, x, mask, y_cols, num_steps, resample):
    """Sampling KONDISIONAL (masking nyala): nilai teramati bersih, sel c = 1 ditebak. Rekam denoiser kolom y."""
    t_steps = _t_steps(net, num_steps, x.device)
    gamma = min(S_CHURN / num_steps, np.sqrt(2) - 1)
    c = mask.to(torch.float32)
    x_t = x * (1 - c) + torch.randn_like(x) * t_steps[0] * c
    rec = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        reps = resample if i < num_steps - 1 else 1
        for j in range(reps):
            x_cur = x_t
            g = gamma if S_MIN <= t_cur <= S_MAX else 0
            t_hat = net.round_sigma(t_cur + g * t_cur)
            x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * torch.randn_like(x_cur) * c
            denoised = net(x_hat, t_hat, c).to(torch.float32)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
            if i < num_steps - 1:
                den2 = net(x_next, t_next, c).to(torch.float32)
                d_prime = (x_next - den2) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
            x_new = x * (1 - c) + x_next * c
            if j == reps - 1:
                x_t = x_new
                rec.append(denoised[:, y_cols].cpu().numpy())
            else:
                x_t = x_new + torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt() * c
    return x_t, np.stack(rec, 0), (t_steps[:-1] * (1 + gamma)).cpu().numpy()


@torch.no_grad()
def impute_full_record(net, x, mask, y_cols, num_steps, resample):
    """Sampling FULL NOISE + penimpaan nilai teramati (cara DiffPuter, masking mati). Rekam denoiser kolom y."""
    t_steps = _t_steps(net, num_steps, x.device)
    gamma = min(S_CHURN / num_steps, np.sqrt(2) - 1)
    mask = mask.to(torch.float32)
    x_t = torch.randn_like(x) * t_steps[0]
    rec = []
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        reps = resample if i < num_steps - 1 else 1
        for j in range(reps):
            x_known = x + torch.randn_like(x) * t_next
            x_cur = x_t
            g = gamma if S_MIN <= t_cur <= S_MAX else 0
            t_hat = net.round_sigma(t_cur + g * t_cur)
            x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * torch.randn_like(x_cur)
            denoised = net(x_hat, t_hat).to(torch.float32)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
            if i < num_steps - 1:
                den2 = net(x_next, t_next).to(torch.float32)
                d_prime = (x_next - den2) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
            x_t_prev = x_known * (1 - mask) + x_next * mask
            if j == reps - 1:
                x_t = x_t_prev
                rec.append(denoised[:, y_cols].cpu().numpy())
            else:
                x_t = x_t_prev + torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt()
    return x_t, np.stack(rec, 0), (t_steps[:-1] * (1 + gamma)).cpu().numpy()


@torch.no_grad()
def run_trials_record(net, X_obs, mask, args, device, desc, bounds):
    """N lintasan. Kembali S [N, n, d] (di-clip), D [N, steps, n, K kolom y], sigma per langkah."""
    impute = impute_cond_record if args.masking else impute_full_record
    recs, Ds, sig = [], [], None
    for _ in tqdm(range(args.num_trials), desc=desc):
        out = np.empty_like(X_obs, dtype=np.float32)
        outD = []
        for s in range(0, X_obs.shape[0], args.chunk_rows):
            xb = torch.tensor(X_obs[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            mb = torch.tensor(mask[s:s + args.chunk_rows], dtype=torch.float32, device=device)
            rec, D, sig = impute(net, xb, mb, args.y_cols, args.num_steps, args.resample_test)
            out[s:s + args.chunk_rows] = (rec * mb + xb * (1 - mb)).cpu().numpy()
            outD.append(D)
        recs.append(out)
        Ds.append(np.concatenate(outD, axis=1))
    return clip_generated(np.stack(recs, axis=0), mask, bounds, desc), np.stack(Ds, 0), sig


# ======================================================================
# Pembacaan & metrik
# ======================================================================
def probs_posterior_mean(D):
    """Rekaman denoiser blok y [N ulangan, steps, n, K] = softmax(logit) tiap langkah -> peluang per langkah
    [steps, n, K] = rata-rata softmax N ulangan. Langsung peluang (jumlah 1); tanpa +0.5, clip, normalisasi."""
    return D.mean(0)


def reg_metrics(y, pred, samples):
    """Regresi: RMSE, MAE, R2 dari prediksi titik; dari sampel [N, n]: CRPS (rumus fair/tak bias),
    coverage interval min-max (ideal (N-1)/(N+1): 0.818 bila N = 10, 0.961 bila N = 50) dan lebar rata-ratanya."""
    e = y - pred
    mn, mx = samples.min(0), samples.max(0)
    N = samples.shape[0]
    return {'rmse': float(np.sqrt((e ** 2).mean())), 'mae': float(np.abs(e).mean()),
            'r2': float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), 'crps': crps_fair(samples, y),
            'cov': float(((y >= mn) & (y <= mx)).mean()), 'cov_ideal': (N - 1) / (N + 1),
            'lebar': float((mx - mn).mean()), 'n_sampel': int(N)}


def cls_metrics(P, y):
    """Klasifikasi: Accuracy, F1 macro, ROC-AUC, Brier. Kelas = argmax (biner = ambang 0.5).
    Brier = versi asli Brier (1950): jumlah (p_k - onehot_k)^2 atas K kelas, rata-rata baris (sama dengan
    metrics_cls.py / rekap lama). Biner: 'brier_biner' = rata-rata (p_1 - y)^2 (= brier_score_loss sklearn = brier/2)."""
    K = P.shape[1]
    pred = P.argmax(1)
    try:
        auc = roc_auc_score(y, P[:, 1]) if K == 2 else roc_auc_score(y, P, multi_class='ovr', average='macro',
                                                                     labels=list(range(K)))
    except ValueError:                                   # ada kelas yang tidak muncul di bagian ini
        auc = float('nan')
    out = {'acc': float((pred == y).mean()),
           'f1_macro': float(f1_score(y, pred, average='macro', labels=list(range(K)), zero_division=0)),
           'auc': float(auc), 'brier': float(((P - np.eye(K)[y]) ** 2).sum(1).mean())}
    if K == 2:
        out['brier_biner'] = float(((P[:, 1] - y) ** 2).mean())
    return out


KRITERIA_PM = 'auc'          # diisi dari --pilih_pm di main()


def pilih_langkah(curve_val, y_val, is_reg):
    """Langkah sigma posterior mean di VAL: regresi RMSE terkecil; klasifikasi AUC terbesar (default) atau
    [--pilih_pm logloss] log-loss (CE) terkecil. AUC tidak peduli besar peluang -> bisa memilih langkah sigma besar
    yang peluangnya menciut ke prior (argmax = kelas mayoritas, F1 runtuh); log-loss menilai urutan DAN besar peluang."""
    if is_reg:
        return int(np.argmin([np.sqrt(((y_val - c) ** 2).mean()) for c in curve_val]))
    if KRITERIA_PM == 'logloss':
        ll = [-np.log(np.clip(c[np.arange(len(y_val)), y_val], 1e-12, 1.0)).mean() for c in curve_val]
        return int(np.argmin(np.nan_to_num(np.array(ll), nan=np.inf)))
    s = np.nan_to_num(np.array([cls_metrics(c, y_val)['auc'] for c in curve_val]), nan=-np.inf)
    return int(np.argmax(s))


def fmt(m, is_reg):
    if is_reg:
        return (f'RMSE {m["rmse"]:.4f} MAE {m["mae"]:.4f} R2 {m["r2"]:.4f} CRPS {m["crps"]:.4f} '
                f'Cov {m["cov"]:.3f} (ideal {m["cov_ideal"]:.3f}) Lebar {m["lebar"]:.4f}')
    return f'Acc {m["acc"]:.4f} F1(macro) {m["f1_macro"]:.4f} AUC {m["auc"]:.4f} Brier {m["brier"]:.4f}'


def simpan_csv(path, part, d, S, meta, args, kolom):
    """CSV: id, fitur (NaN bila di-mask), {fitur}_isian (rata-rata sampel), y_asli, kolom prediksi."""
    df = d['df']
    feat_cols = meta['num_cols'] + meta['cat_cols']
    out = pd.DataFrame({'id': load_ids(f'datasets/{args.dataset}/splits/seed{args.seed}/{part}_idx.npy', len(df))})
    shown = df[feat_cols].mask(d['mask_feat'])
    imputed = inverse_transform(model_to_eval(S.mean(0), meta), meta)
    for j, c in enumerate(feat_cols):
        out[c] = shown[c].values
        if d['mask_feat'][:, j].any():
            out[f'{c}_isian'] = np.where(d['mask_feat'][:, j], imputed[c].values, None)
    out['y_asli'] = y_true_z(df, meta) if args.task == 'regression' else df[meta['target']].values
    for k, v in kolom.items():
        out[k] = v
    out.to_csv(path, index=False)


# ======================================================================
# Alur EM (regresi & klasifikasi)
# ======================================================================
def run(args):
    if args.quick:
        args.max_iter, args.max_epochs, args.patience = 2, 200, 50
        args.num_steps, args.resample, args.num_trials = 10, 2, 5
        args.varian += '_quick'
    if args.resample_test is None:
        args.resample_test = args.resample
    parts = ['val'] + [p for p in args.parts if p != 'val']           # val dibutuhkan memilih langkah sigma
    args.parts = parts
    is_reg = args.task == 'regression'

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tag = f'{args.mech}{int(round(args.ratio * 100)):02d}'
    ckpt_dir = f'ckpt/{GROUP}/{args.dataset}/{tag}/seed{args.seed}/{args.varian}/{args.num_trials}_{args.num_steps}'
    pred_dir = f'{args.out_dir}/{GROUP}/{args.dataset}/{tag}/seed{args.seed}'
    os.makedirs(pred_dir, exist_ok=True)
    prefix = f'{pred_dir}/{args.varian}'
    result_path = f'{prefix}_result.txt'
    open(result_path, 'w').close()

    data, meta = load_split(args.dataset, args.seed, args.ratio, args.mech, num_transform=args.num_transform)
    if not is_reg:                                                    # one-hot {-0.5, +0.5} -> {0, 1}
        yc = meta['y_cols']
        for part in data:
            data[part]['X_true'][:, yc] += 0.5
            data[part]['X_obs'][:, yc] += 0.5                         # sel y val/test tetap di-mask (ditebak)
        meta['clip_lo'] = np.array(meta['clip_lo'], dtype=float).copy()
        meta['clip_hi'] = np.array(meta['clip_hi'], dtype=float).copy()
        meta['clip_lo'][yc] += 0.5
        meta['clip_hi'][yc] += 0.5
        assert set(np.unique(data['train']['X_obs'][:, yc])) <= {0.0, 1.0}, 'blok y train harus one-hot {0, 1}'
    dim, yi = meta['dim'], meta['y_idx']
    X_tr, M_tr = data['train']['X_obs'], data['train']['mask']
    y_true = {p: (y_true_z(data[p]['df'], meta) if is_reg else y_true_index(data[p]['df'], meta)) for p in parts}
    print(f'Dataset {args.dataset} | {tag} | seed {args.seed} | {args.task} | device {device} | '
          f'train {X_tr.shape}, val {data["val"]["X_obs"].shape}, test {data["test"]["X_obs"].shape}')
    print(f'Varian {args.varian} | {args.info}')

    summary = {'varian': args.varian, 'task': args.task, 'dataset': args.dataset, 'mech': args.mech,
               'ratio': args.ratio, 'seed': args.seed, 'komponen': args.info, 'args': vars(args), 'iterasi': []}
    REC = {'sampel': {p: [] for p in parts}, 'pm': {p: [] for p in parts}}   # per iterasi yang dievaluasi
    lab_s = 'sampel' if is_reg else 'akhir'                         # cara baca kedua (klasifikasi: langkah terakhir)
    S_last, iters = {}, []
    t_all = time.time()

    for it in range(args.max_iter):
        print('=' * 60)
        print(f'Iteration: {it}')
        os.makedirs(f'{ckpt_dir}/{it}', exist_ok=True)
        X_miss = X_tr.copy() if it == 0 else np.load(f'{ckpt_dir}/iter_{it}.npy')

        t0 = time.time()                                              # ---- M-step ----
        probe_data = None if is_reg else (data['val']['X_obs'], data['val']['mask'], y_true['val'])
        init_state = None
        if args.warm_start and it > 0:                                # [--warm_start] bobot yang dipakai iterasi lalu
            prev = f'{ckpt_dir}/{it - 1}'
            init_state = f'{prev}/model_val.pt' if (args.val_ckpt and os.path.exists(f'{prev}/model_val.pt')) \
                else f'{prev}/model.pt'
            if not os.path.exists(init_state):
                raise SystemExit(f'--warm_start: checkpoint iterasi sebelumnya tidak ada: {init_state}')
        net, info_m = train_mstep(X_miss, M_tr, dim, args, device, f'{ckpt_dir}/{it}', print_model=(it == 0),
                                  probe_data=probe_data, init_state=init_state)
        res = {'iterasi': it, 'waktu_train_s': time.time() - t0, 'epoch_berhenti': info_m['epoch_berhenti'],
               'checkpoint': info_m['checkpoint']}
        if info_m['riwayat']:
            res['probe'] = info_m['riwayat']

        if M_tr.any():                                                # ---- E-step (data train) ----
            t0 = time.time()
            rec_X = estep_train(net, X_tr, M_tr, args, device, clip_bounds(meta))
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', rec_X)
            mae, rmse, acc, _ = imputation_metrics(rec_X, data['train']['X_true'], data['train']['mask_feat'], meta)
            res['imputasi_train'] = {'mae': mae, 'rmse': rmse, 'acc': acc, 'waktu_s': time.time() - t0}
            print(f'In-sample → MAE={mae:.6f}  RMSE={rmse:.6f}  ACC={acc}')
        else:
            np.save(f'{ckpt_dir}/iter_{it + 1}.npy', X_tr)

        if it == args.max_iter - 1 or not args.eval_last_only:       # ---- evaluasi val & test ----
            iters.append(it)
            for part in parts:
                d = data[part]
                t0 = time.time()
                S, D, sig = run_trials_record(net, d['X_obs'], d['mask'], args, device, f'Sampling {part}',
                                              clip_bounds(meta))
                mae, rmse, acc, _ = imputation_metrics(S.mean(0), d['X_true'], d['mask_feat'], meta)
                res[part] = {'imputasi': {'mae': mae, 'rmse': rmse, 'acc': acc}, 'waktu_s': time.time() - t0}
                if is_reg:
                    samp = inverse_y(S[:, :, yi], meta)                 # [N, n] skala standar-log
                    curve = inverse_y(D[..., 0].mean(0), meta)          # [steps, n] posterior mean
                    np.save(f'{prefix}_{part}_samples_iter{it}.npy', samp.T.astype(np.float32))
                    np.save(f'{prefix}_{part}_pmkurva_iter{it}.npy', curve.astype(np.float32))
                else:
                    curve = probs_posterior_mean(D)                     # [steps, n, K] rata-rata softmax
                    samp = curve[-1]                                    # cara baca 'akhir' = langkah terakhir
                    np.save(f'{prefix}_{part}_pmkurva_iter{it}.npy', curve.astype(np.float32))   # pilih ulang tanpa run
                    if not args.tanpa_lintasan:                         # peluang PER LINTASAN (analisis ketidakpastian)
                        np.save(f'{prefix}_{part}_lintasan_iter{it}.npy', D.astype(np.float16))  # [N, langkah, n, K]
                REC['sampel'][part].append(samp)
                REC['pm'][part].append(curve)
                S_last[part] = S
            s_it = pilih_langkah(REC['pm']['val'][-1], y_true['val'], is_reg)
            with open(result_path, 'a') as f:
                for part in parts:
                    samp, curve, y = REC['sampel'][part][-1], REC['pm'][part][-1], y_true[part]
                    if is_reg:
                        m_s = reg_metrics(y, samp.mean(0), samp)
                        m_p = reg_metrics(y, curve[s_it], samp)
                    else:
                        m_s, m_p = cls_metrics(samp, y), cls_metrics(curve[s_it], y)
                    res[part].update({lab_s: m_s, 'pm': {**m_p, 'langkah': s_it, 'sigma': float(sig[s_it])}})
                    im = res[part]['imputasi']
                    line = (f'iteration {it} | {part} | imputasi MAE {im["mae"]:.6f} RMSE {im["rmse"]:.6f} '
                            f'ACC {im["acc"]} | {lab_s} {fmt(m_s, is_reg)} | pm (sigma {sig[s_it]:.3g}) '
                            f'{fmt(m_p, is_reg)}')
                    print(line)
                    f.write(line + '\n')
        summary['iterasi'].append(res)
        with open(f'{prefix}_metrics.json', 'w') as f:
            json.dump(summary, f, indent=2)

    # ---- HASIL AKHIR: semua cara baca (untuk ablasi); HASIL UTAMA = --readout x --hasil ----
    hasil_list = ['terakhir'] + (['ensemble'] if len(iters) > 1 else [])
    summary['hasil'], summary['utama'] = {}, {'readout': args.readout, 'hasil': args.hasil}
    titik = {p: {} for p in parts}
    print('=' * 60)
    with open(result_path, 'a') as f:
        for h in hasil_list:
            if is_reg:
                samp_h = {p: REC['sampel'][p][-1] if h == 'terakhir' else np.concatenate(REC['sampel'][p], 0)
                          for p in parts}
            else:
                samp_h = {p: REC['sampel'][p][-1] if h == 'terakhir' else np.mean(REC['sampel'][p], 0) for p in parts}
            curve_h = {p: REC['pm'][p][-1] if h == 'terakhir' else np.mean(REC['pm'][p], 0) for p in parts}
            s_h = pilih_langkah(curve_h['val'], y_true['val'], is_reg)
            for r in ['pm', lab_s]:
                kunci = f'{r}_{h}'
                summary['hasil'][kunci] = {'langkah_pm': s_h, 'sigma_pm': float(sig[s_h]),
                                           'iterasi': iters if h == 'ensemble' else [iters[-1]]}
                for p in parts:
                    y = y_true[p]
                    if is_reg:
                        pt = curve_h[p][s_h] if r == 'pm' else samp_h[p].mean(0)
                        m = reg_metrics(y, pt, samp_h[p])
                    else:
                        pt = curve_h[p][s_h] if r == 'pm' else samp_h[p]       # akhir = rata-rata langkah terakhir
                        m = cls_metrics(pt, y)
                    titik[p][kunci] = pt
                    summary['hasil'][kunci][p] = m
                    tanda = '  <- UTAMA' if (r, h) == (args.readout, args.hasil) else ''
                    line = f'HASIL {r} x {h} | {p} | {fmt(m, is_reg)}{tanda}'
                    print(line)
                    f.write(line + '\n')
    utama = f'{args.readout}_{args.hasil}'
    for p in parts:
        summary['utama'][p] = summary['hasil'][utama][p]
        if is_reg:
            kolom = {'y_pred': titik[p][utama], **{f'y_pred_{k}': v for k, v in titik[p].items()}}
            for k in ('pm_terakhir', 'pm_ensemble'):
                if k in titik[p]:
                    np.save(f'{prefix}_{p}_{k}.npy', titik[p][k].astype(np.float32))
        else:
            P = titik[p][utama]
            kolom = {'y_pred': np.array(meta['classes'], dtype=object)[P.argmax(1)],
                     **{f'p_{cl}': P[:, k] for k, cl in enumerate(meta['classes'])}}
        simpan_csv(f'{prefix}_{p}.csv', p, data[p], S_last[p], meta, args, kolom)
    summary['waktu_total_s'] = time.time() - t_all
    with open(f'{prefix}_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Selesai ({summary["waktu_total_s"]:.0f}s). Hasil: {prefix}_*  | checkpoint: {ckpt_dir}')
    return ckpt_dir


# ======================================================================
def nama_varian(args):
    on = (['plr'] if args.plr else []) + (['mask'] if args.masking else []) + (['sem'] if args.sem else []) \
        + ([f'lam{args.lam:g}'] if args.lam != 1 else [])
    nama = 'u_' + ('_'.join(on) if on else 'dasar')
    if args.masking:
        nama += f'_p{args.p_cond:g}'
    if args.num_transform != 'none':
        nama += {'quantile': '_qt', 'yeojohnson': '_yj'}[args.num_transform]
    if args.task == 'classification':
        nama += '_ce01' + (f'_w{args.ce_weight:g}' if args.ce_weight != args.lam else '')
    if args.plr_y:
        nama += '_plry'
    if args.ce_hi > 0:
        nama += f'_hi{args.ce_hi:g}' + (f'_m{args.ce_hi_min:g}' if args.ce_hi_min != 3.0 else '') + \
                (f'_x{args.ce_hi_max:g}' if args.ce_hi_max != 80.0 else '')
    if args.val_ckpt:
        nama += '_vck'
    if args.task == 'classification' and args.pilih_pm == 'logloss':
        nama += '_ll'
    if args.ema > 0:
        nama += f'_ema{args.ema:g}'
    if args.warm_start:
        nama += '_ws'
    if args.plr:
        nama += (f'_sig{args.plr_sigma:g}' if args.plr_sigma != 1.0 else '') + \
                (f'_k{args.plr_k}' if args.plr_k != 48 else '') + (f'_d{args.plr_dim}' if args.plr_dim != 24 else '')
    if args.denoiser != 'mlp':                                      # [DENOISER]
        nama += f'_{args.denoiser}'
        if args.denoiser in ('d2', 'd3', 'd4') and args.n_blok != 2:
            nama += f'b{args.n_blok}'
        if args.denoiser in ('d3', 'd4') and args.d_mod != 256:
            nama += f'mod{args.d_mod}'
        if args.denoiser == 'd4' and args.d_tok != 32:
            nama += f't{args.d_tok}'
        if args.denoiser == 'd5' and (args.d_model, args.n_lapis, args.n_head) != (128, 3, 4):
            nama += f'm{args.d_model}l{args.n_lapis}h{args.n_head}'
        if args.denoiser != 'd5' and args.hid_dim != 1024:
            nama += f'h{args.hid_dim}'
    return nama


def main():
    p = add_mask_args(build_parser('Metode usulan (regresi & klasifikasi), komponen bongkar pasang'))
    for k, teks in [('masking', 'target-aware masking + penanda c'), ('plr', 'embedding PLR'),
                    ('sem', 'Stochastic EM')]:
        p.add_argument(f'--{k}', dest=k, action='store_true', help=f'nyalakan {teks}')
        p.add_argument(f'--no_{k}', dest=k, action='store_false', help=f'matikan {teks}')
    p.set_defaults(masking=True, plr=True, sem=False, num_trials=10)
    p.add_argument('--lam', type=float, default=10.0, help='bobot TOTAL kolom y (klasifikasi: lam/K per kolom); 1 = tanpa')
    p.add_argument('--plr_k', type=int, default=48)
    p.add_argument('--plr_dim', type=int, default=24)
    p.add_argument('--plr_sigma', type=float, default=1.0)
    p.add_argument('--ce_weight', type=float, default=None, help='KLASIFIKASI: bobot CE per baris (default = --lam)')
    p.add_argument('--plr_y', action='store_true',
                   help='KLASIFIKASI: K kolom blok y (one-hot ber-noise) ikut lewat PLR, seperti y regresi. '
                        'Hanya sisi input; loss CE, logit, softmax, prediksi tidak berubah. Default mati.')
    p.add_argument('--ce_hi', type=float, default=0.0,
                   help='KLASIFIKASI: bobot CE tambahan di sigma tinggi (baris kondisional, y belum diketahui). 0 = mati')
    p.add_argument('--ce_hi_min', type=float, default=3.0, help='batas bawah sigma --ce_hi (log-uniform)')
    p.add_argument('--ce_hi_max', type=float, default=80.0, help='batas atas sigma --ce_hi (= sigma_max sampler)')
    p.add_argument('--probe_every', type=int, default=0,
                   help='KLASIFIKASI: probe CE/AUC val tiap E epoch (diagnosa; training tidak berubah). 0 = mati')
    p.add_argument('--probe_sigmas', type=float, nargs='+', default=[80.0, 10.0, 3.0, 1.0])
    p.add_argument('--tanpa_lintasan', action='store_true',
                   help='KLASIFIKASI: jangan simpan peluang per lintasan {prefix}_{part}_lintasan_iter{it}.npy')
    p.add_argument('--ema', type=float, default=0.0,
                   help='EMA bobot di M-step, mis. 0.999 (0 = mati). Checkpoint yang dipakai = bobot EMA')
    p.add_argument('--warm_start', action='store_true',
                   help='M-step iterasi k mulai dari bobot iterasi k-1 (Generalized EM)')
    p.add_argument('--pilih_pm', default='auc', choices=['auc', 'logloss'],
                   help='KLASIFIKASI: kriteria memilih langkah sigma pm di VAL (default auc = versi lama; logloss = CE)')
    p.add_argument('--val_ckpt', action='store_true',
                   help='KLASIFIKASI: checkpoint M-step = CE val probe terkecil (early stopping tetap dari loss train)')
    p.add_argument('--readout', default=None, choices=['pm', 'sampel', 'akhir'],
                   help="hasil utama. Regresi: pm (default) | sampel. Klasifikasi: akhir (default) | pm")
    p.add_argument('--hasil', default='terakhir', choices=['terakhir', 'ensemble'], help='iterasi untuk hasil utama')
    p.add_argument('--task', default='auto', choices=['auto', 'regression', 'classification'])
    p.add_argument('--num_transform', default='none', choices=['none', 'quantile', 'yeojohnson'],
                   help="transformasi fitur numerik (fit di nilai teramati train); 'none' = tanpa")
    p.add_argument('--hapus_ckpt', action='store_true', help='hapus checkpoint varian ini setelah selesai')
    # [DENOISER] pilihan denoiser (default mlp = jaringan v2)
    p.add_argument('--denoiser', default='mlp', choices=['mlp', 'd1', 'd2', 'd3', 'd4', 'd5'],
                   help='mlp = jaringan v2; d1 kepala y; d2 +residual; d3 +adaLN; d4 +token per kolom; d5 transformer')
    p.add_argument('--n_blok', type=int, default=2, help='[d2-d4] jumlah blok residual')
    p.add_argument('--d_mod', type=int, default=256, help='[d3-d4] dimensi vektor sigma untuk adaLN')
    p.add_argument('--d_tok', type=int, default=32, help='[d4] dimensi token per kolom')
    p.add_argument('--d_model', type=int, default=128, help='[d5] dimensi token transformer')
    p.add_argument('--n_lapis', type=int, default=3, help='[d5] jumlah lapis transformer')
    p.add_argument('--n_head', type=int, default=4, help='[d5] jumlah kepala attention')
    args = p.parse_args()

    _, meta = load_split(args.dataset, args.seed, args.ratio, args.mech)        # struktur kolom saja
    if args.task == 'auto':
        args.task = meta['task']
    elif args.task != meta['task']:
        raise SystemExit(f'--task {args.task} tidak cocok dengan task_type "{meta["task"]}" di datasets/Info.')
    args.n_num, args.y_cols = meta['n_num'], meta['y_cols']
    args.cat_info, start = [], meta['n_num']                          # struktur bit kategorik (data_loader)
    for c_, nb in zip(meta['cat_cols'], meta['cat_bits']):
        cols = list(range(start, start + nb))
        args.cat_info.append({'nama': c_, 'cols': cols, 'n_cat': len(meta['cat_maps'][c_]['categories']),
                              'mean': [float(meta['mean'][j]) for j in cols],
                              'std': [float(meta['std'][j]) for j in cols]})
        start += nb
    if args.ce_weight is None:
        args.ce_weight = args.lam
    is_cls = args.task == 'classification'
    args.loss_y = 'ce' if is_cls else 'mse'                           # klasifikasi SELALU softmax + CE
    args.emb_kategorik = False
    if args.readout is None:
        args.readout = 'akhir' if is_cls else 'pm'
    if args.readout not in (('akhir', 'pm') if is_cls else ('pm', 'sampel')):
        raise SystemExit(f'--readout {args.readout} tidak berlaku untuk {args.task}.')
    if is_cls and not (args.masking or args.plr):
        raise SystemExit('Klasifikasi (softmax + CE) butuh jaringan dengan penanda c (masking atau PLR nyala).')
    if args.denoiser != 'mlp' and args.plr:                         # [DENOISER]
        raise SystemExit(f'--denoiser {args.denoiser} menggantikan jaringan PLR: tambahkan --no_plr.')
    if args.plr_y and not is_cls:
        raise SystemExit('--plr_y hanya untuk klasifikasi (y regresi sudah selalu lewat PLR).')
    if args.plr_y and not args.plr:
        raise SystemExit('--plr_y butuh PLR nyala (jangan dipakai bersama --no_plr).')
    if not is_cls and (args.ce_hi > 0 or args.probe_every > 0 or args.val_ckpt):
        raise SystemExit('--ce_hi / --probe_every / --val_ckpt hanya untuk klasifikasi.')
    if args.ce_hi > 0 and not (0 < args.ce_hi_min < args.ce_hi_max):
        raise SystemExit('--ce_hi butuh 0 < --ce_hi_min < --ce_hi_max.')
    global KRITERIA_PM
    KRITERIA_PM = args.pilih_pm
    if args.val_ckpt and args.probe_every <= 0:
        args.probe_every = 50
    if args.hasil == 'ensemble' and args.eval_last_only:
        raise SystemExit('--hasil ensemble butuh evaluasi tiap iterasi: jangan pakai --eval_last_only.')
    if not 0 <= args.ema < 1:
        raise SystemExit('--ema harus di [0, 1), mis. 0.999 (0 = mati).')
    if args.varian == 'auto':
        args.varian = nama_varian(args)
    nyala = [n for n, on in [('masking', args.masking), ('PLR', args.plr), ('SEM', args.sem),
                             (f'lambda {args.lam:g}', args.lam != 1)] if on]
    args.info = (f'komponen: {" + ".join(nyala) or "dasar DiffPuter"} | E-step: '
                 f'{"SEM 1 sampel" if args.sem else f"rata-rata {args.num_trials} sampel"} | sampling uji: '
                 f'{"kondisional" if args.masking else "full noise (DiffPuter)"} | fitur numerik: {args.num_transform}'
                 + (f' | PLR sigma {args.plr_sigma:g}, K {args.plr_k}, d {args.plr_dim}' if args.plr else '')
                 + (' | PLR juga untuk blok y (--plr_y)' if args.plr_y else '')
                 + (f' | CE sigma tinggi bobot {args.ce_hi:g}, sigma log-uniform[{args.ce_hi_min:g}, '
                    f'{args.ce_hi_max:g}]' if args.ce_hi > 0 else '')
                 + (' | checkpoint M-step = CE val probe terkecil' if args.val_ckpt else '')
                 + (' | langkah pm dipilih dari log-loss val' if is_cls and args.pilih_pm == 'logloss' else '')
                 + (f' | y one-hot {{0,1}}, logit -> softmax -> CE (bobot {args.ce_weight:g}); prediksi rata-rata '
                    f'softmax {args.num_trials} ulangan -> argmax' if args.task == 'classification' else '')
                 + (f' | denoiser {args.denoiser}' if args.denoiser != 'mlp' else '')     # [DENOISER]
                 + f' | hasil utama: {args.readout} x {args.hasil}')

    ckpt_dir = run(args)
    if args.hapus_ckpt:
        ck = os.path.dirname(ckpt_dir)
        if os.path.isdir(ck):
            shutil.rmtree(ck)
            print(f'[hapus_ckpt] checkpoint dihapus: {ck}')


if __name__ == '__main__':
    main()