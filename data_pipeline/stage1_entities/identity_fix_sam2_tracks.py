#!/usr/bin/env python
"""
identity_fix_sam2_tracks.py -- track identity post-processing after dedup_v2 (A-1 then A-2).

A-1  split   one track that moves onto a different entity is cut where its appearance stops
             matching its own recent past. Inside each track, frame order:
               tracklet   = --chunk samples (sample = every --stride-th frame; a frame gap
                            > --chunk_gap also ends a tracklet); prototype = mean DINOv2 feature
               memory     = the last --a1_k tracklet prototypes of the current segment
               s          = max cosine(current prototype, memory)
               cut        = s < --a1_tau on --a1_persist consecutive tracklets; the cut frame is
                            refined to the largest box jump (lowest consecutive box IoU) between
                            the last matching sample and the first non-matching one; the memory
                            restarts on the new segment. No spatial term (a drift onto a
                            neighbouring entity is spatially continuous).
             Each new segment gets a new id (next free O_xxx / H_xxx; registry 'split_from').

A-2  link    tracks of one physical instance (lost and re-created, e.g. after the camera looked
             away) are joined. Tracks (after A-1) in order of their first frame; each new track b
             is compared with every identity group G that does not coexist with it
             (<= --max_coexist shared active frames) and started before it:
               vis   = max cosine between G's --a2_k tracklet prototypes nearest in time to b and
                       b's --a2_k tracklet prototypes nearest to G          (multi-view memory)
               dist  = box centre distance / image diagonal. G's box is warped into b's first
                       frame by a homography (SIFT + RANSAC on the background: hand boxes and the
                       two object boxes masked out), fitted from each of G's memory keyframes; the
                       keyframe with the most inliers is used. Fewer than --min_inliers inliers ->
                       raw image-coordinate distance between G's nearest box and b's first box.
               AUTO  : vis >= --a2_vis AND dist <= --a2_dist   -> b joins the best such G
               REVIEW: vis >= --review_vis AND (dist <= --review_dist OR the same hand track
                       touches G's box at its last frame and b's box at its first frame)
             Constraints: a group never holds two tracks that coexist; the two segments of an
             A-1 cut are never re-joined (A-2 would undo the cut: at a cut both sides are
             adjacent in time and space). Group id = its earliest member's id.

Thresholds were selected on labelled object pairs of dedup_v2 output: A-2 AUTO favours precision
over recall; A-1 (tau 0.6, K 3, persist 2) cuts most switching object tracks but also some correct
ones, so the cuts are exported for manual check.

Feature: DINOv2 ViT-L/14-reg patch tokens of the 10%-padded square box crop, averaged inside the
mask (it separated the labelled pairs better than DINOv2 CLS or CLIP features).

Output (input dir read-only): <output_dir>/<video>_sam2_tracks.json, same format; every record
whose id changed carries 'idfix_source_track_id'; post_processing keeps the dedup_v2 block and
adds post_processing['identity_fix'] (params, cuts, links, review list, alias). Inactive
placeholder records are rebuilt for the final ids. keyframe_associations are left untouched
(raw ids; resolve them through identity_fix.alias).
<output_dir>/review/<video>.json   A-1 cuts + A-2 REVIEW pairs  (manual check list)
<output_dir>/review/mont/*.jpg     with --montage: one row per item (outline crops)

run_train_gt.py runs this per video with its default settings (objects only).

Usage
-----
    # default --tracks_dir: <train_gt_root>/sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2
    # (configs/paths.yaml), default --output_dir: the same with _idfix
    python identity_fix_sam2_tracks.py                                   # all videos
    python identity_fix_sam2_tracks.py --video 26k-11-2-2_P1_3345_3876 --montage
    python identity_fix_sam2_tracks.py --tracks_dir <dir> --output_dir <dir>
    python identity_fix_sam2_tracks.py --feat_cache <dir>                # reuse / store features
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
from pycocotools import mask as mu

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))  # repo root
from egospark_paths import path  # noqa: E402

# input / output folders under train_gt_root of configs/paths.yaml
DEFAULT_TRACKS_SUBDIR = 'sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2'
DEFAULT_OUTPUT_SUBDIR = DEFAULT_TRACKS_SUBDIR + '_idfix'
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)
CROP = 224
GRAY_MAX_SIDE = 640


# --------------------------------------------------------------------------- #
# basics
# --------------------------------------------------------------------------- #
def dec(r):
    mk = r['mask']
    return mu.decode({'size': mk['size'], 'counts': mk['counts'].encode('ascii')}).astype(bool)


def biou(a, b):
    i = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-6)


def square(b, W, H, pad):
    x1, y1, x2, y2 = b
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(W, np.ceil(cx + side / 2))), int(min(H, np.ceil(cy + side / 2))))


def chunks(frames, L, gap):
    """sample indices -> tracklets of <= L samples; a frame gap > gap also ends one"""
    out, cur = [], [0]
    for i in range(1, len(frames)):
        if len(cur) >= L or frames[i] - frames[i - 1] > gap:
            out.append(cur)
            cur = []
        cur.append(i)
    out.append(cur)
    return out


def touch(ob, hb):
    i = max(0., min(ob[2], hb[2]) - max(ob[0], hb[0])) * max(0., min(ob[3], hb[3]) - max(ob[1], hb[1]))
    return i / max(1e-6, (ob[2] - ob[0]) * (ob[3] - ob[1])) >= 0.1


# --------------------------------------------------------------------------- #
# features (+ gray frames for the homography), one decode pass
# --------------------------------------------------------------------------- #
class Encoder:
    def __init__(self, device):
        import torch
        self.torch = torch
        self.dev = device
        try:
            m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', verbose=False)
        except Exception as e:      # the GitHub branch lookup can fail (e.g. HTTP 504) -> the same cached hub repo, loaded locally
            import os
            local = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
            if not os.path.isfile(os.path.join(local, 'hubconf.py')):
                raise
            print('torch.hub github lookup failed ({}); loading cached {}'.format(type(e).__name__, local), flush=True)
            m = torch.hub.load(local, 'dinov2_vitl14_reg', source='local', verbose=False)
        self.model = m.to(device).eval().half()

    def __call__(self, crops, masks):
        torch, F = self.torch, self.torch.nn.functional
        with torch.no_grad():
            x = torch.from_numpy(np.stack(crops)).to(self.dev).half()
            tok = self.model.forward_features(x)['x_norm_patchtokens'].float()       # N,256,1024
            m = torch.from_numpy(np.stack(masks)).to(self.dev).float()[:, None]
            w = F.adaptive_avg_pool2d(m, 16).flatten(1)
            w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
            return F.normalize((tok * w[..., None]).sum(1), dim=-1).cpu().numpy()


def sample_records(meta, stride):
    """[(frame, track_id, record)] for the feature samples: every stride-th frame, mask >= 16 px"""
    W, H = meta['width'], meta['height']
    out = []
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        if f % stride:
            continue
        for r in fr['tracks']:
            if r['active'] and r['bbox'] and r.get('mask'):
                b = square(r['bbox'], W, H, 0.0)
                if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                    continue
                out.append((f, r['track_id'], r))
    return out


def features(meta, stem, samples, args, enc_holder):
    """-> feats [N,1024] aligned with samples (records whose mask < 16 px are dropped from samples),
    gray {frame: image} at the sampled frames, gray scale factor"""
    W, H = meta['width'], meta['height']
    gs = min(1.0, GRAY_MAX_SIDE / max(W, H))
    want = defaultdict(list)
    for k, (f, t, r) in enumerate(samples):
        want[f].append(k)
    cached = None
    if args.feat_cache:
        p = os.path.join(args.feat_cache, stem + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            tids = [str(x) for x in z['tids']]
            idx = {(int(f), tids[int(t)]): i for i, (f, t) in enumerate(zip(z['frame'], z['tid']))}
            cached = (idx, z['dpat'].astype(np.float32))
    gray, feats, keep = {}, {}, set()
    crops, masks, ks = [], [], []

    def flush():
        if crops:
            out = enc_holder.get()(crops, masks)
            for k, v in zip(ks, out):
                feats[k] = v
            crops.clear(); masks.clear(); ks.clear()

    cap = cv2.VideoCapture(meta['video_path'])
    f, last = 0, max(want) if want else -1
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray[f] = cv2.resize(g, (int(W * gs), int(H * gs))) if gs < 1 else g
            for k in want[f]:
                _, t, r = samples[k]
                if cached is not None and (f, t) in cached[0]:
                    feats[k] = cached[1][cached[0][(f, t)]]
                    keep.add(k)
                    continue
                m = dec(r)
                if m.sum() < 16:
                    continue
                keep.add(k)
                x1, y1, x2, y2 = square(r['bbox'], W, H, 0.1)
                c = img[y1:y2, x1:x2, ::-1].astype(np.float32) / 255.
                c = cv2.resize(c, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
                mm = cv2.resize(m[y1:y2, x1:x2].astype(np.uint8), (CROP, CROP), interpolation=cv2.INTER_NEAREST)
                crops.append(((c - IMNET_MEAN) / IMNET_STD).transpose(2, 0, 1))
                masks.append(mm)
                ks.append(k)
                if len(crops) == args.batch:
                    flush()
        f += 1
    cap.release()
    flush()
    order = sorted(keep)
    if args.feat_cache and cached is None and order:
        os.makedirs(args.feat_cache, exist_ok=True)
        tids = sorted({samples[k][1] for k in order})
        ti = {t: i for i, t in enumerate(tids)}
        np.savez(os.path.join(args.feat_cache, stem + '.npz'),
                 frame=np.array([samples[k][0] for k in order], np.int32),
                 tid=np.array([ti[samples[k][1]] for k in order], np.int32), tids=np.array(tids),
                 bbox=np.array([samples[k][2]['bbox'] for k in order], np.float32),
                 dpat=np.stack([feats[k] for k in order]).astype(np.float16))
    return [samples[k] for k in order], np.stack([feats[k] for k in order]) if order else np.zeros((0, 1024)), gray, gs


class LazyEncoder:
    def __init__(self, device):
        self.device, self.enc = device, None

    def get(self):
        if self.enc is None:
            self.enc = Encoder(self.device)
        return self.enc


# --------------------------------------------------------------------------- #
# A-1: cuts inside a track
# --------------------------------------------------------------------------- #
def a1_cuts(fr, X, args):
    """fr: sample frames, X: features -> [(first non-matching sample idx, last matching idx, s)]"""
    ch = chunks(fr, args.chunk, args.chunk_gap)
    P = [norm(X[c].mean(0)) for c in ch]
    mem, low, cuts = [], [], []
    for j, p in enumerate(P):
        s = max(float(p @ m) for m in mem) if mem else 1.0
        if mem and s < args.a1_tau:
            low.append((j, s))
            if len(low) == args.a1_persist:
                j0 = low[0][0]
                cuts.append((ch[j0][0], ch[j0 - 1][-1], round(min(x[1] for x in low), 4)))
                mem = [P[x[0]] for x in low][-args.a1_k:]
                low = []
            continue
        mem = (mem + [P[x[0]] for x in low] + [p])[-args.a1_k:]
        low = []
    return cuts


def refine_cut(boxes, lo, hi):
    """frame in (lo, hi] with the lowest box IoU to the track's previous active frame"""
    fs = sorted(boxes)
    cand = [(fs[i], biou(boxes[fs[i - 1]], boxes[fs[i]])) for i in range(1, len(fs)) if lo < fs[i] <= hi]
    return min(cand, key=lambda x: x[1])[0] if cand else hi


# --------------------------------------------------------------------------- #
# A-2: link tracks
# --------------------------------------------------------------------------- #
class Unit:
    """one track segment after A-1"""
    def __init__(self, uid, ent, frames_all, sfr, X, sbox, origin, seg):
        self.uid, self.ent, self.origin, self.seg = uid, ent, origin, seg
        self.frames = frames_all                       # set of active frames
        self.first, self.last = min(frames_all), max(frames_all)
        self.sfr, self.sbox = sfr, sbox                # sampled frames / boxes
        ch = chunks(sfr, ARGS.chunk, ARGS.chunk_gap) if len(sfr) else []
        self.protos = np.stack([norm(X[c].mean(0)) for c in ch]) if ch else np.zeros((0, X.shape[1] if X.ndim == 2 else 1024))
        self.ch = ch


def memory(units, ref, k):
    """k tracklet prototypes (over the units of a group) nearest in time to frame ref;
    keyframes = per chosen tracklet its sample nearest to ref -> (protos, [(unit, sample idx)])"""
    items = []
    for u in units:
        for ci, c in enumerate(u.ch):
            d = min(abs(int(u.sfr[c[0]]) - ref), abs(int(u.sfr[c[-1]]) - ref))
            key = min(c, key=lambda i: abs(int(u.sfr[i]) - ref))
            items.append((d, u, ci, key))
    items.sort(key=lambda x: x[0])
    items = items[:k]
    return (np.stack([u.protos[ci] for _, u, ci, _ in items]) if items else None,
            [(u, key) for _, u, _, key in items])


SIFT = None


def register(ga, gb, excl_a, excl_b, gs):
    global SIFT
    if SIFT is None:
        SIFT = cv2.SIFT_create(nfeatures=1500)

    def mk(shape, boxes):
        m = np.full(shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            m[max(0, int(y1 * gs)):int(y2 * gs) + 1, max(0, int(x1 * gs)):int(x2 * gs) + 1] = 0
        return m
    ka, da = SIFT.detectAndCompute(ga, mk(ga.shape, excl_a))
    kb, db = SIFT.detectAndCompute(gb, mk(gb.shape, excl_b))
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    good = [m for m, n in (x for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2)
            if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, 0
    pa = np.float32([ka[m.queryIdx].pt for m in good]) / gs
    pb = np.float32([kb[m.trainIdx].pt for m in good]) / gs
    Hm, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0 / gs)
    return (Hm, int(inl.sum())) if Hm is not None else (None, 0)


def warp_box(Hm, b):
    pts = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]).reshape(-1, 1, 2)
    w = cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)
    return [w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max()]


def centre_dist(a, b, diag):
    return float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / diag)


def score_pair(G, b, ctx):
    """G: list of units (group), b: unit -> dict(vis, dist, inl, ...)"""
    gfr = sorted(int(f) for u in G for f in u.sfr)
    near_g = min(gfr, key=lambda f: abs(f - b.first))
    PG, kfs = memory(G, b.first, ARGS.a2_k)
    PB, _ = memory([b], near_g, ARGS.a2_k)
    if PG is None or PB is None:
        return None
    vis = float((PB @ PG.T).max())
    ib = int(np.argmin(np.abs(b.sfr - near_g)))
    fb, bb = int(b.sfr[ib]), b.sbox[ib].tolist()
    ga = min(((u, i) for u in G for i in range(len(u.sfr))), key=lambda x: abs(int(x[0].sfr[x[1]]) - b.first))
    fa, ba = int(ga[0].sfr[ga[1]]), ga[0].sbox[ga[1]].tolist()
    out = {'vis': round(vis, 4), 'fa': fa, 'fb': fb, 'gap': fb - fa,
           'raw_dist': round(centre_dist(ba, bb, ctx['diag']), 4), 'inliers': 0, 'keyframe': None}
    best = (None, 0, None)
    for u, i in kfs:
        fk = int(u.sfr[i])
        if fk not in ctx['gray'] or fb not in ctx['gray']:
            continue
        Hm, n = register(ctx['gray'][fk], ctx['gray'][fb], ctx['hands'].get(fk, []) + [u.sbox[i].tolist()],
                         ctx['hands'].get(fb, []) + [bb], ctx['gs'])
        if Hm is not None and n > best[1]:
            best = (Hm, n, (u, i))
    if best[0] is not None:
        u, i = best[2]
        out['inliers'], out['keyframe'] = best[1], int(u.sfr[i])
        out['cmp_dist'] = round(centre_dist(warp_box(best[0], u.sbox[i].tolist()), bb, ctx['diag']), 4)
    out['dist'] = out['cmp_dist'] if out['inliers'] >= ARGS.min_inliers else out['raw_dist']
    ha = {h for h, hb in ctx['hand_boxes'].get(fa, {}).items() if touch(ba, hb)}
    hb_ = {h for h, hb in ctx['hand_boxes'].get(fb, {}).items() if touch(bb, hb)}
    out['hand_same'] = sorted(ha & hb_)
    return out


def a2_link(units, ctx):
    """-> groups (list of lists of units), links, review"""
    groups, links, review = [], [], []
    gof = {}
    for b in sorted(units, key=lambda u: (u.first, u.uid)):
        cands = []
        if not len(b.protos):                              # no feature sample: cannot be compared
            groups.append([b])
            continue
        for gi, G in enumerate(groups):
            if G[0].ent != b.ent or min(u.first for u in G) >= b.first:
                continue
            if sum(len(u.frames & b.frames) for u in G) > ARGS.max_coexist:
                continue
            if not any(len(u.protos) for u in G):
                continue
            if any(u.origin == b.origin and u.seg == b.seg - 1 for u in G):
                continue                                   # never undo an A-1 cut
            s = score_pair(G, b, ctx)
            if s is None:
                continue
            s.update(group=G[0].uid, gi=gi)
            cands.append(s)
        auto = [s for s in cands if s['vis'] >= ARGS.a2_vis and s['dist'] <= ARGS.a2_dist]
        if auto:
            s = max(auto, key=lambda x: x['vis'])
            groups[s['gi']].append(b)
            links.append(dict({k: v for k, v in s.items() if k != 'gi'}, track=b.uid, into=s['group'],
                              decision='AUTO'))
            continue
        for s in sorted(cands, key=lambda x: -x['vis']):
            if s['vis'] >= ARGS.review_vis and (s['dist'] <= ARGS.review_dist or s['hand_same']):
                review.append(dict({k: v for k, v in s.items() if k != 'gi'}, track=b.uid, into=s['group'],
                                   decision='REVIEW'))
        groups.append([b])
    return groups, links, review


# --------------------------------------------------------------------------- #
# per video
# --------------------------------------------------------------------------- #
def next_id_factory(registry):
    n = defaultdict(int)
    for t in registry:
        p, _, k = t.partition('_')
        if k.isdigit():
            n[p] = max(n[p], int(k))

    def nxt(prefix):
        n[prefix] += 1
        return '%s_%03d' % (prefix, n[prefix])
    return nxt


def alias_ranges(renamed):
    """(src, frame) -> new  =>  src -> [[first, last, new], ...] (ranges over the src's active frames)"""
    per = defaultdict(list)
    for (t, f), s in sorted(renamed.items()):
        per[t].append((f, s))
    out = {}
    for t, lst in per.items():
        rng = []
        for f, s in lst:
            if rng and rng[-1][2] == s:
                rng[-1][1] = f
            else:
                rng.append([f, f, s])
        out[t] = rng
    return out


def process_video(path, enc, args):
    stem = os.path.basename(path).replace('_sam2_tracks.json', '')
    meta = json.load(open(path))
    W, H = meta['width'], meta['height']
    ent_of = {t: r['entity_type'] for t, r in meta['track_registry'].items()}
    want_ent = {'object'} if args.entities == 'object' else {'object', 'hand'}
    boxes = defaultdict(dict)
    hand_boxes = defaultdict(dict)
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        for r in fr['tracks']:
            if r['active'] and r['bbox']:
                boxes[r['track_id']][f] = r['bbox']
                if ent_of.get(r['track_id']) == 'hand':
                    hand_boxes[f][r['track_id']] = r['bbox']
    samples = [s for s in sample_records(meta, args.stride) if ent_of.get(s[1]) in want_ent]
    samples, X, gray, gs = features(meta, stem, samples, args, enc)
    per = defaultdict(list)
    for k, (f, t, r) in enumerate(samples):
        per[t].append(k)
    nxt = next_id_factory(meta['track_registry'])

    # ---- A-1
    cuts, units, segid = [], [], {}
    ent_new = dict(ent_of)
    for t in sorted(boxes):
        if ent_of.get(t) not in want_ent:
            continue
        ks = per.get(t, [])
        sfr = np.array([samples[k][0] for k in ks])
        found = a1_cuts(sfr, X[ks], args) if len(ks) >= 2 * args.chunk else []
        bounds, tcuts = [min(boxes[t])], []
        for i_new, i_last, sim in found:
            cf = refine_cut(boxes[t], int(sfr[i_last]), int(sfr[i_new]))
            if cf > bounds[-1]:
                bounds.append(cf)
                tcuts.append({'track': t, 'cut_frame': cf, 'last_match_frame': int(sfr[i_last]),
                              'first_mismatch_frame': int(sfr[i_new]), 'min_similarity': sim})
        bounds.append(max(boxes[t]) + 1)
        for si in range(len(bounds) - 1):
            lo, hi = bounds[si], bounds[si + 1]
            uid = t if si == 0 else nxt(t.split('_')[0])
            ent_new[uid] = ent_of[t]
            if si > 0:
                tcuts[si - 1]['new_id'] = uid
            fr_all = {f for f in boxes[t] if lo <= f < hi}
            sk = [k for k in ks if lo <= samples[k][0] < hi]
            u = Unit(uid, ent_of[t], fr_all, np.array([samples[k][0] for k in sk], int),
                     X[sk] if sk else np.zeros((0, X.shape[1])),
                     np.array([samples[k][2]['bbox'] for k in sk], np.float32).reshape(-1, 4), t, si)
            units.append(u)
            for f in fr_all:
                segid[(t, f)] = uid
        cuts += tcuts

    # ---- A-2
    ctx = {'gray': gray, 'gs': gs, 'diag': float(np.hypot(W, H)),
           'hands': {f: list(h.values()) for f, h in hand_boxes.items()}, 'hand_boxes': hand_boxes}
    groups, links, review = a2_link(units, ctx)
    final = {}
    for G in groups:
        root = min(G, key=lambda u: (u.first, u.uid)).uid
        for u in G:
            final[u.uid] = root

    # ---- rewrite
    uid_of = {}
    for (t, f), uid in segid.items():
        uid_of[(t, f)] = final[uid]
    renamed = {(t, f): n for (t, f), n in uid_of.items() if n != t}
    first_of = defaultdict(lambda: 10 ** 9)
    for (t, f), n in uid_of.items():
        first_of[n] = min(first_of[n], f)
    for t in boxes:
        if ent_of.get(t) not in want_ent:
            first_of[t] = min(first_of[t], min(boxes[t]))
    frames = []
    for fr in meta['frames']:
        f = int(fr['frame_idx'])
        act, seen = [], set()
        for r in fr['tracks']:
            if not (r['active'] and r['bbox']):
                continue
            n = uid_of.get((r['track_id'], f), r['track_id'])
            if n in seen:                                   # cannot happen (no coexistence); keep first
                continue
            seen.add(n)
            if n != r['track_id']:
                r = dict(r, track_id=n, idfix_source_track_id=r['track_id'])
            act.append(r)
        ph = [{'track_id': n, 'entity_type': ent_new.get(n, 'object'), 'bbox': None, 'mask_area': 0,
               'active': False, 'mask': None} for n in sorted(first_of) if first_of[n] <= f and n not in seen]
        frames.append(dict(fr, tracks=sorted(act, key=lambda r: r['track_id']) + ph))
    reg = {}
    used = set(first_of)
    for t, r in meta['track_registry'].items():
        if t in used:
            reg[t] = r
    for u in units:
        if u.seg > 0 and final[u.uid] == u.uid:
            reg[u.uid] = dict(meta['track_registry'][u.origin], created_frame_idx=u.first, split_from=u.origin)
    for root in set(final.values()):
        members = sorted({u.uid for u in units if final[u.uid] == root})
        if len(members) > 1 and root in reg:
            reg[root] = dict(reg[root], idfix_members=members)
    out = dict(meta, frames=frames, track_registry=dict(sorted(reg.items())))
    pp = dict(meta.get('post_processing') or {})
    pp['identity_fix'] = {
        'type': 'identity_fix_a1_a2',
        'source_tracking_json': os.path.abspath(path),
        'entities': sorted(want_ent),
        'feature': 'dinov2_vitl14_reg patch tokens, 10%%-padded box crop, mask-averaged; every %d-th frame' % args.stride,
        'params': {k: getattr(args, k) for k in ('stride', 'chunk', 'chunk_gap', 'a1_tau', 'a1_k', 'a1_persist',
                                                 'a2_k', 'a2_vis', 'a2_dist', 'min_inliers', 'max_coexist',
                                                 'review_vis', 'review_dist')},
        'a1_cuts': cuts,
        'a2_links': links,
        'num_tracks_before': len(meta['track_registry']),
        'num_tracks_after': len(reg),
        'alias': alias_ranges(renamed),
        'alias_format': 'source track -> [[first_frame, last_frame, new id], ...] over its active frames; '
                        'the dedup_v2 alias above refers to the ids BEFORE this step',
        'review_file': os.path.join(os.path.abspath(args.output_dir), 'review', stem + '.json'),
    }
    out['post_processing'] = pp
    rv = {'video': stem, 'a1_cuts': cuts, 'a2_review': review}
    print('%s  tracks %d -> %d | A-1 cuts %d | A-2 links %d, review %d'
          % (stem, len(meta['track_registry']), len(reg), len(cuts), len(links), len(review)), flush=True)
    if args.dry_run:
        return out, rv
    os.makedirs(os.path.join(args.output_dir, 'review'), exist_ok=True)
    with open(os.path.join(args.output_dir, os.path.basename(path)), 'w') as f:
        json.dump(out, f)
    with open(os.path.join(args.output_dir, 'review', stem + '.json'), 'w') as f:
        json.dump(rv, f, indent=1)
    if args.montage and (cuts or review):
        montage(meta, stem, cuts, review, segid, args)
    return out, rv


# --------------------------------------------------------------------------- #
# review montages
# --------------------------------------------------------------------------- #
def montage(meta, stem, cuts, review, segid, args):
    S = 160
    W, H = meta['width'], meta['height']
    recs = defaultdict(dict)
    for fr in meta['frames']:
        for r in fr['tracks']:
            if r['active'] and r['bbox'] and r.get('mask'):
                f = int(fr['frame_idx'])
                recs[segid.get((r['track_id'], f), r['track_id'])][f] = r
    pick = lambda fs: sorted({fs[i] for i in np.round(np.linspace(0, len(fs) - 1, min(4, len(fs)))).astype(int)}) if fs else []
    rows = []
    prev = {}
    for c in cuts:                                         # cuts of a track are in time order
        a, b = prev.get(c['track'], c['track']), c.get('new_id')
        if not b:
            continue
        prev[c['track']] = b
        before = sorted(f for f in recs[a] if f < c['cut_frame'])[-60:]
        rows.append(('cut %s->%s @%d' % (a, b, c['cut_frame']), (a, pick(before)), (b, pick(sorted(recs[b])[:45]))))
    for r in review:
        g, b = r['into'], r['track']
        ga = sorted(f for f in recs[g] if f <= r['fb'])[-60:] or sorted(recs[g])[-60:]
        rows.append(('link? %s->%s v%.2f d%.2f' % (b, g, r['vis'], r['dist']), (g, pick(ga)), (b, pick(sorted(recs[b])[:45]))))
    want = {f for _, x, y in rows for f in x[1] + y[1]}
    cap, imgs, i = cv2.VideoCapture(meta['video_path']), {}, 0
    while want and i <= max(want):
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            imgs[i] = im
        i += 1

    def cell(t, f, col):
        im = imgs[f].copy()
        r = recs[t][f]
        cs, _ = cv2.findContours(dec(r).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, col, 2)
        x1, y1, x2, y2 = square(r['bbox'], W, H, 0.5)
        c = im[y1:y2, x1:x2]
        k = S / max(c.shape[:2])
        c = cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))))
        o = np.zeros((S, S, 3), np.uint8)
        o[:c.shape[0], :c.shape[1]] = c
        cv2.putText(o, '%s f%d' % (t, f), (3, S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return o
    out_rows = []
    for title, (ta, fa), (tb, fb) in rows:
        lab = np.zeros((S, 210, 3), np.uint8)
        for k, s in enumerate([stem[:26]] + title.split(' ', 1)):
            cv2.putText(lab, s, (4, 24 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cells = [cell(ta, f, (255, 255, 0)) for f in fa] + [np.zeros((S, S, 3), np.uint8)] * (4 - len(fa))
        cells += [np.full((S, 6, 3), 255, np.uint8)]
        cells += [cell(tb, f, (255, 0, 255)) for f in fb] + [np.zeros((S, S, 3), np.uint8)] * (4 - len(fb))
        out_rows.append(np.hstack([lab] + cells))
    d = os.path.join(args.output_dir, 'review', 'mont')
    os.makedirs(d, exist_ok=True)
    for k in range(0, len(out_rows), 6):
        cv2.imwrite(os.path.join(d, '%s_%02d.jpg' % (stem, k // 6)), np.vstack(out_rows[k:k + 6]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tracks_dir', default=None,
                   help='read-only input (default: <train_gt_root>/%s)' % DEFAULT_TRACKS_SUBDIR)
    p.add_argument('--output_dir', default=None, help='(default: <train_gt_root>/%s)' % DEFAULT_OUTPUT_SUBDIR)
    p.add_argument('--video', default=None, help='one video stem; default every *_sam2_tracks.json')
    p.add_argument('--entities', choices=['object', 'all'], default='object',
                   help="'object' (default) or 'all' (hands too; thresholds were tuned on objects)")
    p.add_argument('--stride', type=int, default=3, help='feature every N-th frame (default: %(default)s)')
    p.add_argument('--chunk', type=int, default=4, help='samples per tracklet (default: %(default)s)')
    p.add_argument('--chunk_gap', type=int, default=15, help='frame gap that ends a tracklet (default: %(default)s)')
    p.add_argument('--a1_tau', type=float, default=0.6, help='A-1 cut: similarity to memory below this (default: %(default)s)')
    p.add_argument('--a1_k', type=int, default=3, help='A-1 memory size in tracklets (default: %(default)s)')
    p.add_argument('--a1_persist', type=int, default=2, help='A-1 consecutive low tracklets (default: %(default)s)')
    p.add_argument('--a2_k', type=int, default=5, help='A-2 memory size in tracklets (default: %(default)s)')
    p.add_argument('--a2_vis', type=float, default=0.7, help='A-2 AUTO: visual >= (default: %(default)s)')
    p.add_argument('--a2_dist', type=float, default=0.1, help='A-2 AUTO: distance / diagonal <= (default: %(default)s)')
    p.add_argument('--min_inliers', type=int, default=20, help='homography used when inliers >= (default: %(default)s)')
    p.add_argument('--max_coexist', type=int, default=6, help='A-2: shared active frames allowed (default: %(default)s)')
    p.add_argument('--review_vis', type=float, default=0.5, help='A-2 REVIEW: visual >= (default: %(default)s)')
    p.add_argument('--review_dist', type=float, default=0.3, help='A-2 REVIEW: distance <= (default: %(default)s)')
    p.add_argument('--feat_cache', default=None, help='dir of <video>.npz features (read if present, else written)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--montage', action='store_true', help='write review/mont/*.jpg for cuts and REVIEW pairs')
    p.add_argument('--dry_run', action='store_true', help='report only')
    return p.parse_args()


ARGS = None


def main():
    global ARGS
    ARGS = args = parse_args()
    args.tracks_dir = args.tracks_dir or path('train_gt_root', DEFAULT_TRACKS_SUBDIR)
    args.output_dir = args.output_dir or path('train_gt_root', DEFAULT_OUTPUT_SUBDIR)
    if os.path.abspath(args.output_dir) == os.path.abspath(args.tracks_dir):
        raise SystemExit('--output_dir must differ from --tracks_dir')
    if args.video:
        paths = [os.path.join(args.tracks_dir, '%s_sam2_tracks.json' % args.video)]
        if not os.path.isfile(paths[0]):
            raise FileNotFoundError(paths[0])
    else:
        paths = sorted(glob.glob(os.path.join(args.tracks_dir, '*_sam2_tracks.json')))
    print('input  : %s\noutput : %s\nvideos : %d' % (args.tracks_dir, args.output_dir, len(paths)))
    enc = LazyEncoder(args.device)
    tot = defaultdict(int)
    for p in paths:
        out, rv = process_video(p, enc, args)
        ii = out['post_processing']['identity_fix']
        tot['before'] += ii['num_tracks_before']; tot['after'] += ii['num_tracks_after']
        tot['cuts'] += len(ii['a1_cuts']); tot['links'] += len(ii['a2_links']); tot['review'] += len(rv['a2_review'])
    print('total: tracks %(before)d -> %(after)d | A-1 cuts %(cuts)d | A-2 links %(links)d, review pairs %(review)d' % tot)
    if not args.dry_run:
        json.dump(dict(tot), open(os.path.join(args.output_dir, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
