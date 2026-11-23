
"""Landmark preprocessing: raw (T, 150) landmark array -> fixed-size model input.
 
Input layout (from scripts/landmarks.py, must stay in sync):
    [  0: 63] slot "Left"  hand  21 x (x, y, z)
    [ 63:126] slot "Right" hand  21 x (x, y, z)
    [126:147] pose: nose, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist
    [147] [148] [149]  presence flags (left hand, right hand, pose)
 
 1. Body frame: center on the shoulders, scale by shoulder width (clip median).
 2. Hand identity: MediaPipe's Left/Right hand label is unreliable (e.g. 'C' is
    ~95% 'left', 'D' ~100% 'right' in AlphaSet), so each hand is matched to the
    nearest POSE wrist instead, which gives its anatomical side.
 3. Fill short detection gaps (<= max_gap frames) by linear interpolation.
 4. Dominant hand = the hand that moves more. Clips where it is the signer's
    LEFT hand are mirrored, so every clip looks right-hand-dominant.
 5. Trim idle frames before/after the hands appear.
 6. (training only) augmentation.
 7. Resample to seq_len frames, then append velocity features.
 
Per-frame features (feature_dim = 282 with velocity, 142 without):
    dominant hand xyz (63) | other hand xyz (63) | pose xy (14) | 2 presence flags
    + velocity of the first 140 of those
Missing hands are zeros with their flag = 0.
"""
from dataclasses import dataclass
 
import numpy as np
 
# ---- feature layout (must match scripts/landmarks.py) ----------------------
N_HAND = 21
LEFT = slice(0, 63)
RIGHT = slice(63, 126)
POSE = slice(126, 147)
FLAG_LEFT, FLAG_RIGHT, FLAG_POSE = 147, 148, 149
FEATURE_DIM = 150
N_POSE = 7
P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR = range(7)
# swapping left<->right pose points when a clip is mirrored
POSE_MIRROR_PERM = [P_NOSE, P_RSH, P_LSH, P_REL, P_LEL, P_RWR, P_LWR]
 
BASE_DIM = 2 * N_HAND * 3 + N_POSE * 2 + 2   # 142
VEL_DIM = BASE_DIM - 2                        # 140 (flags have no velocity)
 
 
@dataclass
class PreprocessConfig:
    seq_len: int = 48
    max_gap: int = 4           # interpolate hand gaps up to this many frames
    trim: bool = True
    trim_pad: int = 3          # frames kept around the first/last hand frame
    add_velocity: bool = True
    # augmentation (only used when augment=True)
    rot_deg: float = 10.0
    scale_range: tuple = (0.9, 1.1)
    shift: float = 0.1         # in shoulder-widths
    noise: float = 0.01
    crop_range: tuple = (0.8, 1.0)
    drop_prob: float = 0.05    # per-frame chance a hand detection is lost
 
    @property
    def feature_dim(self) -> int:
        return BASE_DIM + (VEL_DIM if self.add_velocity else 0)
 
 
# ---- helpers ----------------------------------------------------------------
def load_npz(path):
    """Return (landmarks (T,150) float32, fps)."""
    d = np.load(path)
    fps = float(d["fps"]) if "fps" in d.files else 0.0
    return d["landmarks"].astype(np.float32), fps
 
 
def _fill_pose(pose, fp):
    """Forward/back fill pose in frames where it is missing."""
    if not fp.any():
        return pose, False
    pose = pose.copy()
    idx = np.where(fp, np.arange(len(pose)), -1)
    idx = np.maximum.accumulate(idx)                       # forward fill
    first = np.flatnonzero(fp)[0]
    idx[idx < 0] = first                                    # back fill the start
    return pose[idx], True
 
 
def _body_frame(pose, fp):
    """Clip-level shoulder centre (2,) and shoulder width. Falls back if no pose."""
    if fp.any():
        lsh, rsh = pose[fp, P_LSH, :2], pose[fp, P_RSH, :2]
        center = np.median((lsh + rsh) / 2, axis=0)
        scale = float(np.median(np.linalg.norm(lsh - rsh, axis=1)))
        if scale > 1e-3:
            return center.astype(np.float32), scale, True
    return np.array([0.5, 0.5], np.float32), 0.3, False
 
 
def _interp_gaps(x, present, max_gap):
    x, present = x.copy(), present.copy()
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            w = (np.arange(1, gap + 1) / (gap + 1)).astype(np.float32)
            w = w.reshape(-1, *([1] * (x.ndim - 1)))
            x[a + 1:b] = (1 - w) * x[a] + w * x[b]
            present[a + 1:b] = True
    return x, present
 
 
def _motion(h, present):
    """Total frame-to-frame movement of a hand (xy), over consecutive present frames."""
    both = present[1:] & present[:-1]
    if not both.any():
        return 0.0
    d = np.linalg.norm(h[1:, :, :2] - h[:-1, :, :2], axis=2).mean(axis=1)
    return float(d[both].sum())
 
 
def _assign_sides(Lh, Rh, fl, fr, pose_n, have_pose):
    """Return S (T,2,21,3) and present (T,2): index 0 = signer's left, 1 = signer's right."""
    T = len(Lh)
    S = np.zeros((T, 2, N_HAND, 3), np.float32)
    present = np.zeros((T, 2), bool)
    both = fl & fr
    if have_pose:
        wl, wr = pose_n[:, P_LWR, :], pose_n[:, P_RWR, :]
        wL, wR = Lh[:, 0, :2], Rh[:, 0, :2]
        n = lambda a, b: np.linalg.norm(a - b, axis=1)
        dLl, dLr, dRl, dRr = n(wL, wl), n(wL, wr), n(wR, wl), n(wR, wr)
        straight, cross = dLl + dRr, dLr + dRl
        sideL = np.where(both, np.where(straight <= cross, 0, 1), np.where(dLl < dLr, 0, 1))
        sideR = np.where(both, 1 - sideL, np.where(dRl < dRr, 0, 1))
    else:
        # no pose in this clip: fall back on MediaPipe's label. Frames are never
        # mirrored, so its "Left" slot is the signer's right hand.
        sideL = np.ones(T, int)
        sideR = np.zeros(T, int)
    i = np.flatnonzero(fl)
    S[i, sideL[i]] = Lh[i]
    present[i, sideL[i]] = True
    i = np.flatnonzero(fr)
    S[i, sideR[i]] = Rh[i]
    present[i, sideR[i]] = True
    return S, present
 
 
def _pack(dom, nd, pose, fd, fn):
    T = len(dom)
    return np.concatenate([dom.reshape(T, -1), nd.reshape(T, -1), pose.reshape(T, -1),
                           fd[:, None].astype(np.float32), fn[:, None].astype(np.float32)],
                          axis=1).astype(np.float32)
 
 
def _augment(dom, nd, pose, fd, fn, cfg, rng):
    # temporal crop
    T = len(dom)
    n = max(2, int(round(T * rng.uniform(*cfg.crop_range))))
    if n < T:
        s = int(rng.integers(0, T - n + 1))
        dom, nd, pose, fd, fn = dom[s:s + n], nd[s:s + n], pose[s:s + n], fd[s:s + n], fn[s:s + n]
        T = n
    # lost detections
    fd = fd & ~(rng.random(T) < cfg.drop_prob)
    fn = fn & ~(rng.random(T) < cfg.drop_prob)
    # spatial: rotation, scale, shift (same for the whole clip)
    th = np.deg2rad(rng.uniform(-cfg.rot_deg, cfg.rot_deg))
    c, s_ = np.cos(th), np.sin(th)
    R = np.array([[c, -s_], [s_, c]], np.float32)
    sc = float(rng.uniform(*cfg.scale_range))
    sh = rng.uniform(-cfg.shift, cfg.shift, size=2).astype(np.float32)
 
    def tf(a, has_z):
        a = a.copy()
        a[..., :2] = (a[..., :2] @ R.T) * sc + sh
        if has_z:
            a[..., 2] *= sc
        return a + rng.normal(0, cfg.noise, a.shape).astype(np.float32)
 
    dom = tf(dom, True) * fd[:, None, None]
    nd = tf(nd, True) * fn[:, None, None]
    pose = tf(pose, False)
    return dom, nd, pose, fd, fn
 
 
def _resample(dom, nd, pose, fd, fn, L):
    T = len(dom)
    if T == 1:
        dom, nd, pose, fd, fn = [np.repeat(a, 2, axis=0) for a in (dom, nd, pose, fd, fn)]
        T = 2
    t = np.linspace(0, T - 1, L)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (t - lo).astype(np.float32)
    near = np.rint(t).astype(int)
 
    def hand(arr, flag):
        a, b, fa, fb = arr[lo], arr[hi], flag[lo], flag[hi]
        w_eff = np.where(fa & fb, w, np.where(fb, 1.0, 0.0)).astype(np.float32)[:, None, None]
        out = (1 - w_eff) * a + w_eff * b
        f = flag[near]
        return out * f[:, None, None], f
 
    d, fd2 = hand(dom, fd)
    n, fn2 = hand(nd, fn)
    p = (1 - w)[:, None, None] * pose[lo] + w[:, None, None] * pose[hi]
    return d, n, p, fd2, fn2
 
 
def _velocity(base):
    v = np.zeros((len(base), VEL_DIM), np.float32)
    v[1:] = base[1:, :VEL_DIM] - base[:-1, :VEL_DIM]
    # hand velocity only where the hand was present in both frames
    for lo_, hi_, flag in [(0, 63, 140), (63, 126, 141)]:
        ok = (base[1:, flag] > 0.5) & (base[:-1, flag] > 0.5)
        v[1:, lo_:hi_] *= ok[:, None]
    return v
 
 
# ---- main entry point ---------------------------------------------------------
def preprocess(landmarks, cfg=None, augment=False, rng=None, return_info=False):
    """(T, 150) raw landmarks -> (cfg.seq_len, cfg.feature_dim) float32."""
    cfg = cfg or PreprocessConfig()
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.ndim != 2 or lm.shape[1] != FEATURE_DIM:
        raise ValueError(f"expected (T, {FEATURE_DIM}), got {lm.shape}")
    if augment and rng is None:
        rng = np.random.default_rng()
    T0 = len(lm)
    info = dict(T_orig=T0, T_used=0, mirrored=False, has_pose=False, pose_frac=0.0,
                dom_hand_frac=0.0, other_hand_frac=0.0, body_scale=0.0)
 
    if T0 == 0:
        out = np.zeros((cfg.seq_len, cfg.feature_dim), np.float32)
        return (out, info) if return_info else out
 
    Lh = lm[:, LEFT].reshape(T0, N_HAND, 3)
    Rh = lm[:, RIGHT].reshape(T0, N_HAND, 3)
    pose = lm[:, POSE].reshape(T0, N_POSE, 3)
    fl, fr, fp = lm[:, FLAG_LEFT] > 0.5, lm[:, FLAG_RIGHT] > 0.5, lm[:, FLAG_POSE] > 0.5
 
    # 1. body frame
    center, scale, have_pose = _body_frame(pose, fp)
    pose_f, _ = _fill_pose(pose, fp)
 
    def norm(a, has_z):
        o = a.copy()
        o[..., :2] = (a[..., :2] - center) / scale
        if has_z:
            o[..., 2] = a[..., 2] / scale
        return o
 
    Lh_n, Rh_n = norm(Lh, True), norm(Rh, True)
    pose_n = norm(pose_f, False)[..., :2] if have_pose else np.zeros((T0, N_POSE, 2), np.float32)
 
    # 2. hand identity via pose wrists, 3. short gaps
    S, present = _assign_sides(Lh_n, Rh_n, fl, fr, pose_n, have_pose)
    for s in (0, 1):
        S[:, s], present[:, s] = _interp_gaps(S[:, s], present[:, s], cfg.max_gap)
        S[:, s] *= present[:, s][:, None, None]
 
    # 4. dominant hand + mirroring
    m = [_motion(S[:, s], present[:, s]) for s in (0, 1)]
    if m[0] > m[1]:
        dom_side = 0
    elif m[1] > m[0]:
        dom_side = 1
    else:
        c = present.sum(axis=0)
        dom_side = 0 if c[0] > c[1] else 1
    mirrored = dom_side == 0           # signer's left hand dominant -> mirror
    if mirrored:
        S[..., 0] *= -1
        pose_n = pose_n[:, POSE_MIRROR_PERM].copy()
        pose_n[..., 0] *= -1
    dom, fd = S[:, dom_side], present[:, dom_side]
    nd, fn = S[:, 1 - dom_side], present[:, 1 - dom_side]
 
    # 5. trim idle frames
    if cfg.trim and (fd | fn).any():
        idx = np.flatnonzero(fd | fn)
        a, b = max(0, idx[0] - cfg.trim_pad), min(T0 - 1, idx[-1] + cfg.trim_pad)
        dom, nd, pose_n, fd, fn = dom[a:b + 1], nd[a:b + 1], pose_n[a:b + 1], fd[a:b + 1], fn[a:b + 1]
 
    # 6. augmentation
    if augment:
        dom, nd, pose_n, fd, fn = _augment(dom, nd, pose_n, fd, fn, cfg, rng)
 
    # 7. resample + velocity
    info.update(T_used=len(dom), mirrored=bool(mirrored), has_pose=bool(have_pose),
                pose_frac=float(fp.mean()), dom_hand_frac=float(fd.mean()),
                other_hand_frac=float(fn.mean()), body_scale=float(scale))
    d, n, p, fd2, fn2 = _resample(dom, nd, pose_n, fd, fn, cfg.seq_len)
    base = _pack(d, n, p, fd2, fn2)
    out = np.concatenate([base, _velocity(base)], axis=1) if cfg.add_velocity else base
    return (out, info) if return_info else out
 