"""Full-trace auxiliary heads (config section aux, spark_g/configs/backbone_config.yaml): a role-conditioned spatial patch head
and a temporal relevance head on the LLM hidden states. In SPARK-G they are trained jointly with the grounder (auxiliary losses)
and their spatial head is shared by the interaction heads.

Features (shared with generation): LLM hidden states of the SAME teacher-forced forward (aux.feature_layer, default -1 =
the final hidden state): v_{t,p} at the video-pad positions (T x h x w, the post-merger grid), h_Q = mean over the question
tokens of the user turn (causal: they never see target tokens). Both losses back-propagate into the LLM layers and the
merger. No GT event / time / object is a head input; GT enters only the targets and the loss mask.

Role-conditioned spatial patch head (own projections):
  q_r = W_q^s h_Q + e_r (r = hand, tool, target);  v'_{t,p} = MLP^s(LN v_{t,p}) + pos2d;  z_{t,p,r} = <v', q_r>/sqrt(d) + b_r
  computed only at the supervised temporal patches T* (the GT trace's representative patches).
  Option aux.patch_frames: valid ('interaction-valid multi-frame'): heatmaps for every temporal patch,
  loss on T_sp = the union of every GT interaction's overlap-valid patches (label 'supervised_valid':
  one native frame per (interaction, patch), role unions over the interactions valid at the patch); per patch the loss is the
  mean over its supervised roles, and patches are weighted by w_t = sum_{k valid at t} 1/|P_k| (aux.patch_interaction_norm,
  default true): L = sum_t w_t l_t / sum_t w_t, every interaction weighs 1 in total (role mean first, so
  patches with more roles do not get more mass).
  target m_{t,p,r} = area fraction of patch p covered by the UNION of the role-r boxes of the interactions whose
  representative frame is at t (rasterised at 8x the grid, then averaged); supervised (t, r): hand / target always at t in
  T*, tool only when a selected interaction at t has a tool.
  L_patch = sum_{t,r} M_{t,r} sum_p WBCE / (P sum M), WBCE = -(w m log s + (1 - m) log(1 - s)),
  w = max(1, min(neg area / pos area, pos_weight_cap)) per (t, r).
Temporal relevance head (own projections):
  u_t = MLP^t([LN(W_v^t mean_p v_{t,p}); LN(W_q^t h_Q)]) -> a_t;  y_t = 1[patch timestamp in the union of GT intervals]
  L_temporal = sum_t w_t BCE(a_t, y_t) / T, w = max(1, min(n_neg / n_pos, pos_weight_cap)) on positives (1 if no positive).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ROLES = ('hand', 'tool', 'target')


def pos2d(h, w, d, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    k = torch.arange(d // 4, device=device)
    f = 1.0 / (10000 ** (k / max(d // 4, 1)))
    py, px = (y.flatten()[:, None] / max(h, 1)) * 100 * f, (x.flatten()[:, None] / max(w, 1)) * 100 * f
    return torch.cat([py.sin(), py.cos(), px.sin(), px.cos()], -1)          # (h*w, d)


def coverage(boxes, h, w, k=8, device='cpu'):
    """area fraction of each grid cell covered by the union of boxes (0-1000 normalized xyxy) -> (h, w)"""
    m = torch.zeros(h * k, w * k, device=device)
    for b in boxes:
        x0, y0 = int(math.floor(b[0] / 1000 * w * k)), int(math.floor(b[1] / 1000 * h * k))
        x1, y1 = int(math.ceil(b[2] / 1000 * w * k)), int(math.ceil(b[3] / 1000 * h * k))
        m[max(0, y0):min(h * k, y1), max(0, x0):min(w * k, x1)] = 1
    return F.avg_pool2d(m[None, None], k)[0, 0]


class FullTraceAux(nn.Module):
    def __init__(self, cfg, D):
        super().__init__()
        self.cfg = cfg
        d = cfg.get('d', 256)
        self.d = d
        h = cfg.get('heads', {})
        self.on = {'patch': 'patch' in h, 'temporal': 'temporal' in h}
        self.cap = cfg.get('pos_weight_cap', 10.0)
        # spatial (role-conditioned patch) head
        self.sv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d), nn.GELU(), nn.Linear(d, d))
        self.sq = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        # option aux.spatial_query_type: 'shared' (default, q_r = W_q h_Q + e_r) or 'role_specific'
        # (q_r = W_{q,r} h_Q + e_r, three independent projections; the setting of backbone_config.yaml). role_specific: the three
        # are copies of the shared projection as initialised above (same seed, no extra random draws, so every other parameter
        # starts as with 'shared'), then trained independently; the shared self.sq is removed.
        self.query_type = cfg.get('spatial_query_type', 'shared')
        if self.query_type == 'role_specific':
            import copy
            self.sq_roles = nn.ModuleList([copy.deepcopy(self.sq) for _ in range(3)])
            del self.sq
        elif self.query_type != 'shared':
            raise ValueError('aux.spatial_query_type: shared | role_specific, got ' + str(self.query_type))
        self.role_e = nn.Parameter(torch.randn(3, d) * 0.02)
        self.role_b = nn.Parameter(torch.zeros(3))
        # temporal relevance head
        self.tv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.tq = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        self.tmlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    @torch.no_grad()
    def patch_maps(self, V, hq):
        """label-free role heatmaps of EVERY temporal patch: V (T, h, w, D), hq (D,) -> sigmoid (T, 3, h, w) (hand, tool,
        target); for analysis, not used by the training loss"""
        T, h, w, D = V.shape
        v = self.sv(V.reshape(T, h * w, D)) + pos2d(h, w, self.d, V.device).to(V.dtype)[None]
        q = self.role_queries(hq)
        z = torch.einsum('npd,rd->nrp', v.float(), q.float()) / math.sqrt(self.d) + self.role_b.float()[None, :, None]
        return z.sigmoid().reshape(T, 3, h, w)

    def role_queries(self, hq):
        """(3, d) role queries q_r: shared W_q h_Q + e_r or role_specific W_{q,r} h_Q + e_r"""
        if self.query_type == 'role_specific':
            return torch.stack([m(hq) for m in self.sq_roles]) + self.role_e
        return self.sq(hq)[None] + self.role_e

    def forward(self, V, hq, lab):
        """V (T, h, w, D) hidden states at the video positions, hq (D,) question mean, lab: ftaux label"""
        T, h, w, D = V.shape
        dev = V.device
        if T != len(lab['tokens']):
            raise ValueError('{}: {} temporal patches, {} label tokens'.format(lab['question_id'], T, len(lab['tokens'])))
        out = {}
        valid = self.cfg.get('patch_frames', 'medoid') == 'valid'
        sup = lab['supervised_valid'] if valid else lab['supervised']
        if self.on['patch'] and sup:
            if valid:      # interaction-valid multi-frame: heatmaps of every temporal patch, loss on the valid patches
                v = self.sv(V.reshape(T, h * w, D)) + pos2d(h, w, self.d, dev).to(V.dtype)[None]   # (T, P, d)
                rows = [s['token'] for s in sup]
            else:          # medoid only: the supervised patches only
                toks = [s['token'] for s in sup]
                v = self.sv(V[torch.as_tensor(toks, device=dev)].reshape(len(toks), h * w, D)) + \
                    pos2d(h, w, self.d, dev).to(V.dtype)[None]
                rows = list(range(len(toks)))
            q = self.role_queries(hq)                                               # (3, d)
            z = torch.einsum('npd,rd->nrp', v.float(), q.float()) / math.sqrt(self.d) + self.role_b.float()[None, :, None]
            losses, wts, mon = [], [], {r: [] for r in ROLES}
            bg_fp, n_bg = 0., 0.
            fgb, bgb, nroles = [], [], []
            for i, s in zip(rows, sup):
                patch_l = []
                for r_i, r in enumerate(ROLES):
                    boxes = s['roles'][r]
                    if not boxes:                          # tool absent from the selected interactions: not supervised
                        continue
                    m = coverage(boxes, h, w, device=dev).flatten()
                    # ignore: cells covered by OTHER overlap-valid role-r objects at this patch that are not
                    # in the positive union and not positive themselves -> no background loss
                    ig = (s.get('ignore') or {}).get(r) or []
                    # area-aware: negative coefficient = the cell area covered by neither the positive union nor
                    # an ignore box; positive coefficient = the positive coverage m; a fully ignored cell has both 0
                    neg = 1 - coverage(boxes + ig, h, w, device=dev).flatten() if ig else 1 - m
                    keep = ((m + neg) > 0).float()
                    pos = m.sum()
                    wpos = torch.clamp(neg.sum() / pos.clamp(min=1e-6), 1.0, self.cap)
                    zz = z[i, r_i]
                    l = -(wpos * m * F.logsigmoid(zz) + neg * F.logsigmoid(-zz))
                    patch_l.append(l.sum() / keep.sum().clamp(min=1))
                    with torch.no_grad():
                        if (m > 0).any():
                            fgb.append(l[m > 0].mean())
                        if (neg >= 1 - 1e-6).any():
                            bgb.append(l[neg >= 1 - 1e-6].mean())
                    with torch.no_grad():
                        p = zz.sigmoid()
                        pm = m >= .5
                        if pm.any():
                            mon[r].append((p[pm] > .5).float().mean())
                        bgm = neg >= 1 - 1e-6
                        bg_fp += float((p[bgm] > .5).float().sum())
                        n_bg += float(bgm.sum())
                if patch_l:
                    if valid:   # valid frames: role mean within the patch, then interaction weights over patches
                        losses.append(torch.stack(patch_l).mean())
                        wts.append(float(s.get('weight', 1.0)) if self.cfg.get('patch_interaction_norm', True) else 1.0)
                    else:       # medoid only (as first implemented): every supervised (t, r) weighs 1
                        losses += patch_l
                        wts += [1.0] * len(patch_l)
                    nroles.append(len(patch_l))
            if losses:   # valid: sum_t w_t mean_{r in M_t} mean_p WBCE / sum_t w_t; medoid: mean over supervised (t, r)
                wt_ = torch.as_tensor(wts, device=dev, dtype=torch.float32)
                out['patch'] = (torch.stack(losses) * wt_).sum() / wt_.sum()
                for r in ROLES:
                    if mon[r]:
                        out['mon_patch_recall_' + r] = torch.stack(mon[r]).mean()
                out['mon_patch_bg_fp'] = torch.tensor(bg_fp / max(n_bg, 1), device=dev)
                if fgb:
                    out['mon_patch_fg_bce'] = torch.stack(fgb).mean().detach()
                if bgb:
                    out['mon_patch_bg_bce'] = torch.stack(bgb).mean().detach()
                out['mon_patch_roles_per_patch'] = torch.tensor(sum(nroles) / max(len(nroles), 1), device=dev)
                out['mon_patch_supervised_patches'] = torch.tensor(float(len(nroles)), device=dev)
        if self.on['temporal']:
            u = torch.cat([self.tv(V.reshape(T, h * w, D).mean(1)), self.tq(hq)[None].expand(T, -1)], -1)
            a = self.tmlp(u).squeeze(-1).float()
            y = torch.as_tensor(lab['relevance'], device=dev, dtype=torch.float32)
            npos = y.sum()
            wpos = torch.clamp((T - npos) / npos, 1.0, self.cap) if npos > 0 else torch.tensor(1.0, device=dev)
            wt = torch.where(y > 0, wpos, torch.ones_like(y))
            out['temporal'] = (wt * F.binary_cross_entropy_with_logits(a, y, reduction='none')).sum() / T
            with torch.no_grad():
                pr = a.sigmoid() > .5
                out['mon_temporal_acc'] = (pr == (y > 0)).float().mean()
                if npos > 0:
                    out['mon_temporal_recall'] = pr[y > 0].float().mean()
        return out
