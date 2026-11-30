"""Merge the segments of the verified captions into units, using the caption_merge_judge.py
labels (--source final run).

Input:  <final_dir>/<video>_final.json (verified caption + roles per segment; default
        <test_gt_root>/segment_captions/final) and caption_merge.json (pair labels and merge
        groups of every video; default <test_gt_root>/caption_merge/caption_merge.json).
Units:  the merge groups of caption_merge.json, chains of consecutive adjacent segments joined
        by a pair labelled same_action, contains or overlap. A unit of one segment keeps its id,
        caption and roles. A merged unit gets the id "<seg>+<seg>...", merged_from, the interval
        from the first start to the last end, and one caption built left to right over its
        pairs with the rules of gt_v2/finalize_units.py (A = the caption so far, B = the next
        segment):
          same_action           keep A
          contains, container A keep A
          contains, container B take B when A is exactly the previous segment's own caption,
                                otherwise generate
          overlap               generate one caption from A and B (finalize_units
                                MERGED_CAPTION_SYSTEM_PROMPT plus a no-pronoun line, as in the
                                verified captions; Qwen3.6-27B, text only, thinking off,
                                temperature 0, cached)
Roles:  follow the caption, pair by pair (A = the roles so far, B = the next segment's):
          keep A (same_action, contains A)   A's roles
          take B (contains B)                B's roles
          generated (overlap, or contains B after a generated A)
                                             the union of A and B, per role (hand / tool /
                                             target), in order of first appearance
Flags (per unit, for review):
  caption_ids_not_in_sources  the caption cites a track ID that none of its segments cites
  roled_not_in_caption        a roled track does not appear in the unit caption
  tool_and_target             a track is both tool and target in the unit roles

Output: <out_dir>/units/<video>_units.json and <out_dir>/merged_units_summary.json
(default <out_dir>: the folder of caption_merge.json).

--workers N (default 1, one video after another): N videos at once (speed only: the same requests,
captions and unit files; the chain of a merge group stays in order).

Usage:
    python build_merged_units.py                                  # all videos
    python build_merged_units.py --videos V1 V2 --out_dir /path/to/x   # some videos
    python build_merged_units.py --final_dir F --merge M.json --out_dir D --base_urls http://localhost:8004/v1
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))  # repo root
from egospark_paths import path as config_path, REPO  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'inference'))
sys.path.insert(0, os.path.join(REPO, 'data_pipeline', 'stage3_key_events'))
sys.path.insert(0, HERE)                                # caption_merge_judge.py next to this file
sys.path.insert(0, os.path.join(HERE, 'gt_v2'))
from finalize_units import MERGED_CAPTION_SYSTEM_PROMPT as FINALIZE_PROMPT, build_caption  # noqa: E402
from caption_merge_judge import Cache  # noqa: E402
from utils import extract_json  # noqa: E402
from openai_compat import post_chat, server_up  # noqa: E402  (--model gpt-...: the OpenAI API)

# finalize_units' prompt plus the caption format of the verified captions:
# every mention of an object repeats its name and track ID, no pronoun.
_KEEP = '- keeps every hand and object exactly as written, including the track IDs in parentheses ("the hand (H_001)", "the metal spoon (O_006)");'
assert _KEEP in FINALIZE_PROMPT
MERGED_CAPTION_SYSTEM_PROMPT = FINALIZE_PROMPT.replace(_KEEP, _KEEP + '\n- repeats the object\'s full name and track ID every time it is mentioned; never refers to an object with a pronoun such as "it" or "them";')
PROMPT_TAG = hashlib.sha1(MERGED_CAPTION_SYSTEM_PROMPT.encode()).hexdigest()[:12]
ROLES = ('hand', 'tool', 'target')
ID = re.compile(r'\b[HO]_\d{3}\b')


class Fuser:
    """the merged caption of A and B (finalize_units prompt), cached in <out_dir>"""

    def __init__(self, args, cache_path):
        self.args, self.cache, self.live, self.calls = args, Cache(cache_path), None, 0
        self.lock = threading.Lock()

    def __call__(self, a, b):
        key = hashlib.sha1(json.dumps([self.args.model, PROMPT_TAG, a, b]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return hit['caption']
        with self.lock:
            if self.live is None:
                self.live = [u for u in self.args.base_urls if server_up(u, self.args.model)]
                if not self.live:
                    sys.exit('no server up serving {} among {}'.format(self.args.model, self.args.base_urls))
        payload = {'model': self.args.model,
                   'messages': [{'role': 'system', 'content': MERGED_CAPTION_SYSTEM_PROMPT},
                                {'role': 'user', 'content': 'A: {}\nB: {}'.format(a, b)}],
                   'temperature': 0.0, 'max_completion_tokens': self.args.max_tokens, 'seed': 0,
                   'chat_template_kwargs': {'enable_thinking': False}}
        for _ in range(3):
            with self.lock:
                url = self.live[self.calls % len(self.live)]
                self.calls += 1
            raw = post_chat(url, payload, retries=2, timeout=120.)
            obj, _ = extract_json(raw['choices'][0]['message']['content'])
            if obj and isinstance(obj.get('caption'), str) and obj['caption'].strip():
                self.cache.put(key, {'caption': obj['caption'].strip()})
                return obj['caption'].strip()
        raise RuntimeError('no caption for A={!r} B={!r}'.format(a, b))


def union_roles(segs):
    out = OrderedDict((r, []) for r in ROLES)
    for s in segs:
        for r in ROLES:
            for t in (s.get('roles') or {}).get(r) or []:
                if t not in out[r]:
                    out[r].append(t)
    return out


def chain_roles(segs, rules):
    """the unit's roles, replaying the caption rules of build_caption over the pairs"""
    roles = union_roles(segs[:1])
    for rule, b in zip(rules, segs[1:]):
        action = rule.split(':')[1]
        if action == 'take_B':
            roles = union_roles([b])
        elif action == 'generated':
            roles = union_roles([{'roles': roles}, b])
    return roles


def main(args):
    args.final_dir = args.final_dir or config_path('test_gt_root', 'segment_captions', 'final')
    merge_path = args.merge or config_path('test_gt_root', 'caption_merge', 'caption_merge.json')
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(merge_path))
    os.makedirs(os.path.join(out_dir, 'units'), exist_ok=True)
    with open(merge_path) as f:
        merge = json.load(f)
    if merge['settings'].get('source', 'final') != 'final':
        sys.exit('{}: not a --source final run'.format(merge_path))
    pairs = {p['key']: p for p in merge['pairs']}
    fuse = Fuser(args, os.path.join(out_dir, 'merged_caption_cache.jsonl'))
    vids = [v for v in merge['videos'] if not args.videos or v in set(args.videos)]
    total, flags_total = Counter(), Counter()

    def one(v):
        """-> (counts, flags) of video v, whose units file it writes"""
        total, flags_total = Counter(), Counter()
        if 'merge_groups' not in merge['videos'][v]:   # a judge error left the video unfinished -> skip, picked up on a rerun
            total['merge_incomplete'] += 1; return total, flags_total
        with open(os.path.join(args.final_dir, v + '_final.json')) as f:
            segs = {s['segment_id']: s for s in json.load(f)['segments']}
        units = []
        for g in merge['videos'][v]['merge_groups']:
            ss = [segs[x] for x in g['segments']]
            ps = [pairs['|'.join([v, a, b])] for a, b in zip(g['segments'], g['segments'][1:])]
            if len(ss) == 1:
                caption, rules = ss[0]['caption'], ['single']
            else:
                caption, rules = build_caption(ss, [(p['label'], p.get('container')) for p in ps], fuse)
            roles = union_roles(ss) if len(ss) == 1 else chain_roles(ss, rules)
            flags = []
            if len(ss) > 1:
                src_ids = set(ID.findall(' '.join(s['caption'] for s in ss)))
                if set(ID.findall(caption)) - src_ids:
                    flags.append('caption_ids_not_in_sources')
                if {t for r in ROLES for t in roles[r]} - set(ID.findall(caption)):
                    flags.append('roled_not_in_caption')
                if set(roles['tool']) & set(roles['target']):
                    flags.append('tool_and_target')
            flags_total.update(flags)
            units.append(OrderedDict([
                ('unit_id', '+'.join(s['segment_id'] for s in ss)), ('merged_from', [s['segment_id'] for s in ss]),
                ('start_sec', ss[0]['start_sec']), ('end_sec', ss[-1]['end_sec']),
                ('caption', caption), ('roles', roles), ('caption_rule', rules),
                ('pair_labels', [p['label'] + ('(' + p['container'] + ')' if p.get('container') else '') for p in ps]),
                ('source_captions', [s['caption'] for s in ss] if len(ss) > 1 else []),
                ('source_roles', [s.get('roles') for s in ss] if len(ss) > 1 else []),
                ('flags', flags)]))
        total['videos'] += 1
        total['segments'] += len(segs)
        total['units'] += len(units)
        total['merged_units'] += sum(len(u['merged_from']) > 1 for u in units)
        total.update(r.split(':')[1] for u in units for r in u['caption_rule'] if ':' in r)
        with open(os.path.join(out_dir, 'units', v + '_units.json'), 'w') as f:
            json.dump(OrderedDict([('video', v), ('settings', OrderedDict([
                ('final_dir', args.final_dir), ('merge', merge_path),
                ('merge_labels', merge['settings'].get('merge_labels')),
                ('merged_caption_prompt', 'build_merged_units.MERGED_CAPTION_SYSTEM_PROMPT@' + PROMPT_TAG),
                ('roles', 'union over the merged segments, every label')])), ('units', units)]),
                f, indent=1, ensure_ascii=False)
        return total, flags_total

    # --workers > 1: several videos at once (a group's chain of captions stays in order inside one video)
    if args.workers > 1:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(one, vids))
    else:
        results = map(one, vids)
    for t, fl in results:
        total.update(t)
        flags_total.update(fl)

    summary = OrderedDict([('counts', dict(total)), ('flags', dict(flags_total)), ('caption_calls', fuse.calls),
                           ('merged_caption_prompt', MERGED_CAPTION_SYSTEM_PROMPT)])
    with open(os.path.join(out_dir, 'merged_units_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))
    print('-> ' + os.path.join(out_dir, 'units', '<video>_units.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--final_dir', default=None, help='default: <test_gt_root>/segment_captions/final')
    p.add_argument('--merge', default='', help='caption_merge.json of a --source final run')
    p.add_argument('--out_dir', default='', help='default: the folder of --merge')
    p.add_argument('--videos', nargs='+', default=[])
    p.add_argument('--base_urls', nargs='+', default=['http://localhost:{}/v1'.format(x) for x in (8004, 8005, 8045, 8010)])
    p.add_argument('--model', default='Qwen/Qwen3.6-27B')
    p.add_argument('--workers', type=int, default=1, help='videos at once (speed only; default one after another)')
    p.add_argument('--max_tokens', type=int, default=400,
                   help='reply budget of a generated caption (a long chain can need more than 400: the reply is cut)')
    main(p.parse_args())
