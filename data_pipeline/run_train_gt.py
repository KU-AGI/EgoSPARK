"""Automatic labelling pipeline (stages 1-3) for the videos of one split, run end to end.

Stages (--stages, in order; each skips the videos / questions whose output exists, unless --force):
  track    per video, on --track_lanes: HOI-DETR keyframes (stage1_entities/demo_video_keyframes.py)
           -> SAM 2.1 tracking (track_hoi_sam2_v1.py) -> duplicate removal (dedup_sam2_tracks_v2.py)
           -> identity fix (identity_fix_sam2_tracks.py: A-1 split, A-2 link, objects, default
           thresholds; its review list is written but not acted on)
           and at the same time, on --gebd_lanes: EfficientGEBD boundaries
           (stage2_event_units/inference_single_video.py)
  gebd     the GEBD boundaries alone, on --gebd_lanes (videos whose tracks come from elsewhere,
           e.g. questions/egoplan_question_clips.py)
  caption  per video, on --ports (--caption_lanes in flight): caption_segments_with_tracks.py
           --stage all --selection all --naming_mode context --output_order caption_first
           (no verified names: naming and captioning in one pass)
  final    the automatic captions as <video>_final.json (segment_id, start_sec, end_sec, caption,
           roles), the input format of the merge stage
  merge    caption_merge_judge.py --source final, then build_merged_units.py
  key      stage3_key_events/select_key_units.py --captions auto on train_questions.json, for the
           questions whose video has merged units
  (caption / merge / key: --llm_model gpt-5.4-mini sends their requests to the OpenAI API instead of the vLLM
  servers of --ports, video frames as images; stage3_key_events/openai_compat.py)
The settings of the HOI-DETR, SAM 2.1, GEBD and caption steps are those listed in config.sh.

External code and models (configs/paths.yaml):
  hoidetr_repo        HOI-DETR repository; demo_video_keyframes.py and demo_video_eocbench.py must be
                      copied into its demo/ folder
  hoidetr_checkpoint  HOI-DETR weights (epoch_5.pth)
  efficientgebd_repo  EfficientGEBD repository; inference_single_video.py must be copied into its root
  gebd_checkpoint     EfficientGEBD weights (x2x3x4_csn_eff model_best.pth)
  sam2_repo, sam2_checkpoint   read by track_hoi_sam2_v1.py
  python_hoi_detr, python_sam2, python_efficientgebd, python_pipeline
                      interpreters of the four environments (empty = the one running this script)

Layout under --root (questions/prepare_train_videos.py writes videos/, videos.json, train_questions.json):
  videos/<stem>.mp4
  hoi_keyframes/                                          HOI-DETR keyframes
  sam2_v1_hungarian_iou_mnon_qr_iou0p75/                  SAM 2.1 tracks
  sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2/         duplicate removal
  sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2_idfix/   identity fix  <- the tracks of the GT
  gebd/                                                   GEBD boundaries
  segment_captions/                                       segment captions
  segment_captions/final/<stem>_final.json                final
  caption_merge/caption_merge.json, units/                merge judge, merged units
  key_units/{raw,auto}/<question_id>...json               key units  <- the GT: key units, their roles' tracks
  logs/<stem>.<step>.log, logs/<stage>.log, status.json

Usage:
    python data_pipeline/run_train_gt.py --root $TRAIN_GT_ROOT                        # everything
    python data_pipeline/run_train_gt.py --root R --stages track --track_lanes 0 0 0 0 1 1 1 1 --gebd_lanes 0 1
    python data_pipeline/run_train_gt.py --root R --stages caption final merge key --ports 8004 8005 8006 8007
    python data_pipeline/run_train_gt.py --root R --videos <stem> ...                 # some videos
Several processes may run on one --root at once (say, track lanes on more GPUs as they free up):
a video is claimed (<root>/claims/<stem>.<track|gebd|cap>) while one works on it, and the others
skip it. A claim left by a killed process: delete <root>/claims/ while no process runs.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, OrderedDict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))  # repo root
from egospark_paths import path, REPO  # noqa: E402

STAGE1 = os.path.join(REPO, 'data_pipeline', 'stage1_entities')
STAGE2 = os.path.join(REPO, 'data_pipeline', 'stage2_event_units')
STAGE3 = os.path.join(REPO, 'data_pipeline', 'stage3_key_events')


def python_of(key):
    """interpreter of a separate environment (config key python_<env>); empty or unset = this interpreter"""
    try:
        exe = path(key)
    except KeyError:
        exe = ''
    return exe if exe and exe != 'None' else sys.executable


PY_HOI = python_of('python_hoi_detr')
PY_SAM2 = python_of('python_sam2')
PY_GEBD = python_of('python_efficientgebd')
PY_CAP = python_of('python_pipeline')
GEBD_OPTS = ['MODEL.BACKBONE.NAME', 'csn', 'MODEL.CAT_PREV', 'True', 'MODEL.FPN_START_IDX', '1',
             'MODEL.HEAD_CHOICE', '[3]', 'MODEL.IS_BASIC', 'False']
CAP_SUFFIX = '_segment_captions_native_frames_center_split_fps15_mf80'
TRACK = 'sam2_v1_hungarian_iou_mnon_qr_iou0p75'
NO_INTERACTION = 'No hand-object interaction is observable in this segment.'


def ram_reserve(root, gb, budget):
    """SAM2 keeps every decoded frame in RAM (about 13 GB per minute of video), so long clips in parallel run the host out of
    memory. One ledger per --root, shared by every run_train_gt process: wait until the reservation fits the budget. A clip larger
    than the budget runs alone."""
    import fcntl
    path = os.path.join(root, 'ram_ledger.json'); key = '{}_{}'.format(os.getpid(), threading.get_ident())
    while True:
        with open(path + '.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            led = json.load(open(path)) if os.path.exists(path) else {}
            for k in list(led):
                try:
                    os.kill(int(k.split('_')[0]), 0)
                except OSError:
                    del led[k]
            if not led or sum(led.values()) + gb <= budget:
                led[key] = gb
                json.dump(led, open(path, 'w'))
                return key
            json.dump(led, open(path, 'w'))
        time.sleep(20)


def ram_release(root, key):
    import fcntl
    path = os.path.join(root, 'ram_ledger.json')
    with open(path + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        led = json.load(open(path)) if os.path.exists(path) else {}
        led.pop(key, None)
        json.dump(led, open(path, 'w'))


class Paths:
    def __init__(self, root):
        self.root = root
        self.videos = os.path.join(root, 'videos')
        self.kf = os.path.join(root, 'hoi_keyframes')
        self.track = os.path.join(root, TRACK)
        self.dedup = self.track + '_dedup_v2'
        self.idfix = self.track + '_dedup_v2_idfix'
        self.gebd = os.path.join(root, 'gebd')
        self.cap = os.path.join(root, 'segment_captions')
        self.final = os.path.join(self.cap, 'final')
        self.merge = os.path.join(root, 'caption_merge')
        self.key = os.path.join(root, 'key_units')
        self.logs = os.path.join(root, 'logs')
        self.claims = os.path.join(root, 'claims')
        for d in (self.kf, self.track, self.dedup, self.idfix, self.gebd, self.cap, self.final, self.merge,
                  self.key, self.logs, self.claims):
            os.makedirs(d, exist_ok=True)

    def mp4(self, v):
        return os.path.join(self.videos, v + '.mp4')

    def out(self, step, v):
        return {'hoi': os.path.join(self.kf, v + '.json'),
                'sam2': os.path.join(self.track, v + '_sam2_tracks.json'),
                'dedup': os.path.join(self.dedup, v + '_sam2_tracks.json'),
                'idfix': os.path.join(self.idfix, v + '_sam2_tracks.json'),
                'gebd': os.path.join(self.gebd, v + '_long.json'),
                'cap': os.path.join(self.cap, v + CAP_SUFFIX + '.json'),
                'final': os.path.join(self.final, v + '_final.json')}[step]


class Runner:
    def __init__(self, args):
        self.args, self.p = args, Paths(args.root)
        self.p.key = os.path.join(args.root, args.key_dir)
        self.status, self.lock = Counter(), threading.Lock()
        self.failed = []
        self.dropped = []   # --final_skip_empty_captions

    def say(self, msg):
        with self.lock:
            print('[{}] {}'.format(time.strftime('%H:%M:%S'), msg), flush=True)

    def run(self, step, v, cwd, cmd, gpu=None):
        """one step of one video; True when its output exists afterwards"""
        out = self.p.out(step, v)
        if os.path.exists(out) and not self.args.force:
            with self.lock:
                self.status[step + ':cached'] += 1
            return True
        env = dict(os.environ)
        for k in ('PYTHONPATH', 'PYTHONHOME'):
            env.pop(k, None)
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                  'OPENCV_FOR_THREADS_NUM'):
            env[k] = str(self.args.step_threads)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        log = os.path.join(self.p.logs, '{}.{}.log'.format(v, step))
        if self.args.dry_run:
            self.say('DRY {} {}: (cd {} && {})'.format(step, v, cwd, ' '.join(cmd)))
            return True
        rkey = None
        if step == 'sam2' and self.args.ram_budget_gb:     # option, default off
            rkey = ram_reserve(self.p.root, 10 + 18 * self.frames.get(v, 0) / 15 / 60, self.args.ram_budget_gb)
        t0 = time.time()
        try:
            with open(log, 'w') as f:
                rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        finally:
            if rkey:
                ram_release(self.p.root, rkey)
        ok = rc == 0 and os.path.exists(out)
        with self.lock:
            self.status[step + (':ok' if ok else ':fail')] += 1
            if not ok:
                self.failed.append({'step': step, 'video': v, 'rc': rc, 'log': log})
        self.say('{:<5} {} {} ({:.0f}s{})'.format(step, 'ok  ' if ok else 'FAIL', v, time.time() - t0,
                                                  '' if ok else ', ' + log))
        return ok

    # ── steps ──────────────────────────────────────────────────────────────
    def hoi(self, v, gpu):
        # runs inside the HOI-DETR repository (demo_video_keyframes.py + demo_video_eocbench.py copied into demo/)
        return self.run('hoi', v, path('hoidetr_repo'), [
            PY_HOI, 'demo/demo_video_keyframes.py', '--video_path', self.p.mp4(v), '--output_dir', self.p.kf,
            '--fps', '3.0', '--score_thr', '0.3', '--nms_iou', '0.5', '--checkpoint', path('hoidetr_checkpoint'),
            '--device', 'cuda:0'], gpu)

    def sam2(self, v, gpu):
        return self.run('sam2', v, STAGE1, [
            PY_SAM2, 'track_hoi_sam2_v1.py', '--video_path', self.p.mp4(v), '--hoi_dir', self.p.kf,
            '--output_dir', self.p.track, '--match_mode', 'hungarian', '--new-object-mode', 'iou_and_m_non',
            '--det_score_thr', '0.4', '--hand_iou_thr', '0.4', '--object_iou_thr', '0.5',
            '--m-non-threshold', '0.7', '--quality_reconst', '--quality_reconst_iou_thr', '0.75',
            '--device', 'cuda:0'], gpu)

    def dedup(self, v, gpu):
        return self.run('dedup', v, STAGE1, [
            PY_CAP, 'dedup_sam2_tracks_v2.py', '--tracks_dir', self.p.track, '--output_dir', self.p.dedup,
            '--video', v], gpu)

    def idfix(self, v, gpu):
        return self.run('idfix', v, STAGE1, [
            PY_CAP, 'identity_fix_sam2_tracks.py', '--tracks_dir', self.p.dedup, '--output_dir', self.p.idfix,
            '--video', v, '--device', 'cuda:0'], gpu)

    def gebd(self, v, gpu):
        # runs inside the EfficientGEBD repository (inference_single_video.py copied into its root)
        return self.run('gebd', v, path('efficientgebd_repo'), [
            PY_GEBD, 'inference_single_video.py', '--config-file', 'config-files/baseline.yaml',
            '--video', self.p.mp4(v), '--mode', 'long', '--resume', path('gebd_checkpoint'), '--threshold', '0.5',
            '--max-sample-fps', '10', '--device', 'cuda', '--output-dir', self.p.gebd] + GEBD_OPTS, gpu)

    def caption(self, v, port):
        for step in ('gebd', 'idfix'):
            if not os.path.exists(self.p.out(step, v)) and not self.args.dry_run:
                with self.lock:
                    self.status['cap:no_input'] += 1
                return False
        return self.run('cap', v, STAGE2, [
            PY_CAP, 'caption_segments_with_tracks.py', '--boundaries', self.p.out('gebd', v),
            '--tracks_dir', self.p.idfix, '--output_dir', self.p.cap,
            '--stage', 'all', '--selection', 'all', '--naming_mode', 'context', '--output_order', 'caption_first',
            '--track_mode', 'native_frames', '--target_fps', '15', '--max_frames', '80',
            '--port', str(port), '--timeout', '600'] + (['--batch_decode'] if self.args.cap_batch_decode else []) +
            self.model_arg(), '')

    # ── claims: several run_train_gt.py processes on the same --root (e.g. one per GPU group,
    # started as GPUs free up) never work on the same video and kind at once ─────────────
    def claim(self, kind, v):
        path = os.path.join(self.p.claims, '{}.{}'.format(v, kind))
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            with self.lock:
                self.status[kind + ':claimed_elsewhere'] += 1
            self.say('SKIP {} {}: claim file exists ({}); delete it if no process is working on this video'.format(kind, v, path))
            return None
        return path

    def claimed(self, kind, fn):
        def run(v, spec):
            path = self.claim(kind, v)
            if path is None:
                return
            try:
                fn(v, spec)
            finally:
                os.remove(path)
        run.__name__ = fn.__name__
        return run

    # ── lanes ──────────────────────────────────────────────────────────────
    def lanes(self, videos, specs, fn):
        q = queue.Queue()
        for v in videos:
            q.put(v)

        def lane(spec):
            while True:
                try:
                    v = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    fn(v, spec)
                except Exception as e:                       # one video never stops a lane
                    with self.lock:
                        self.failed.append({'step': fn.__name__, 'video': v, 'error': repr(e)})
        ts = [threading.Thread(target=lane, args=(s,)) for s in specs]
        for t in ts:
            t.start()
        return ts

    def stage_track(self, videos):
        def chain(v, gpu):
            for step in (self.hoi, self.sam2, self.dedup, self.idfix):
                if not step(v, gpu):
                    return
        # longest first, so a long video does not finish last
        order = sorted(videos, key=lambda v: (1 if self.args.short_first else -1) * self.frames.get(v, 0))
        ts = (self.lanes(order, self.args.track_lanes, self.claimed('track', chain)) +
              self.lanes(order, self.args.gebd_lanes, self.claimed('gebd', self.gebd)))
        for t in ts:
            t.join()

    def stage_gebd(self, videos):
        """GEBD boundaries alone, on --gebd_lanes (videos whose tracks come from elsewhere, e.g. egoplan_question_clips.py)"""
        order = sorted(videos, key=lambda v: -self.frames.get(v, 0))
        for t in self.lanes(order, self.args.gebd_lanes, self.claimed('gebd', self.gebd)):
            t.join()

    def stage_caption(self, videos):
        order = sorted(videos, key=lambda v: -self.frames.get(v, 0))
        specs = [p for _ in range(self.args.caption_lanes) for p in self.args.ports]
        for t in self.lanes(order, specs, self.claimed('cap', self.caption)):
            t.join()

    def stage_final(self, videos):
        for v in videos:
            src, out = self.p.out('cap', v), self.p.out('final', v)
            if not os.path.exists(src) or (os.path.exists(out) and not self.args.force):
                self.status['final:' + ('cached' if os.path.exists(out) else 'no_input')] += 1
                continue
            with open(src) as f:
                d = json.load(f)
            segs, bad = [], []
            for s in d['segments']:
                co = s.get('caption_output') or {}
                if not isinstance(co.get('caption'), str) or not co['caption'].strip():
                    bad.append(s['segment_id'])
                    continue
                segs.append(OrderedDict([('segment_id', s['segment_id']), ('start_sec', s['start_sec']),
                                         ('end_sec', s['end_sec']), ('caption', co['caption'].strip()),
                                         ('roles', co.get('roles') or {'hand': [], 'tool': [], 'target': []})]))
            if bad and (not self.args.final_skip_empty_captions or not segs):   # a hole would merge across it: leave the video out (all empty: nothing to keep)
                self.status['final:missing_caption'] += 1
                self.failed.append({'step': 'final', 'video': v, 'segments_without_caption': bad})
                continue
            meta = [('video', v), ('source', src), ('verified', False)]
            if bad:   # option --final_skip_empty_captions: the empty segments are dropped (never merge / key-unit input)
                meta.append(('dropped_empty_segments', bad))
                self.status['final:ok_dropped_empty'] += 1
                self.status['final:dropped_segments'] += len(bad)
                self.dropped.append({'video': v, 'n_segments': len(d['segments']), 'dropped': bad})
            with open(out, 'w') as f:
                json.dump(OrderedDict(meta + [('segments', segs)]), f, indent=1, ensure_ascii=False)
            self.status['final:ok'] += 1

    def python_stage(self, name, cmd, cwd):
        log = os.path.join(self.p.logs, name + '.log')
        self.say('{} -> {}'.format(name, log))
        if self.args.dry_run:
            self.say('DRY ' + ' '.join(cmd))
            return True
        with open(log, 'w') as f:
            rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
        self.status[name + (':ok' if rc == 0 else ':fail')] += 1
        if rc:
            self.failed.append({'step': name, 'rc': rc, 'log': log})
        return rc == 0

    def model_arg(self):
        """--model for the caption / merge / key steps: none = each script's default (Qwen3.6-27B on --ports);
        an OpenAI model (e.g. gpt-5.4-mini) sends their requests to the OpenAI API (stage3_key_events/openai_compat.py)"""
        return ['--model', self.args.llm_model] if self.args.llm_model else []

    def stage_merge(self, videos):
        finals = [v for v in videos if os.path.exists(self.p.out('final', v))]
        if not finals:
            self.say('merge: no final captions')
            return
        urls = ['http://localhost:{}/v1'.format(p) for p in self.args.ports]
        merge_json = os.path.join(self.p.merge, 'caption_merge.json')
        # --merge_all_finals: every <stem>_final.json in the final dir, without listing them on the command
        # line (tens of thousands of stems exceed ARG_MAX)
        vids = [] if self.args.merge_all_finals else ['--videos'] + finals
        if self.python_stage('merge_judge', [PY_CAP, 'caption_merge_judge.py', '--source', 'final',
                                             '--final_dir', self.p.final] + vids +
                             ['--json', merge_json, '--base_urls'] + urls + self.model_arg(), STAGE2):
            self.python_stage('merge_units', [PY_CAP, 'build_merged_units.py', '--final_dir', self.p.final,
                                              '--merge', merge_json, '--out_dir', self.p.merge] +
                              vids + ['--base_urls'] + urls + self.model_arg() +
                              (['--workers', str(self.args.merge_workers)] if self.args.merge_workers > 1 else []),
                              STAGE2)

    def stage_key(self, videos):
        with open(self.args.questions_json or os.path.join(self.p.root, 'train_questions.json')) as f:
            qs = json.load(f)
        ready = [q for q in qs if q['video'] in set(videos)
                 and os.path.exists(os.path.join(self.p.merge, 'units', q['video'] + '_units.json'))]
        self.status['key:questions_ready'] = len(ready)
        self.status['key:questions_waiting'] = sum(q['video'] in set(videos) for q in qs) - len(ready)
        if not ready:
            self.say('key: no question with merged units')
            return
        os.makedirs(self.p.key, exist_ok=True)
        qfile = os.path.join(self.p.key, 'questions_ready.json')
        with open(qfile, 'w') as f:
            json.dump(ready, f, indent=1, ensure_ascii=False)
        self.python_stage('key_units', [PY_CAP, 'select_key_units.py', '--questions_file', qfile,
                                        '--units_dir', os.path.join(self.p.merge, 'units'), '--out_dir', self.p.key,
                                        '--captions', 'auto', '--workers', str(self.args.key_workers),
                                        '--base_urls'] + ['http://localhost:{}/v1'.format(p) for p in self.args.ports] +
                          (['--balance'] if self.args.key_balance else []) + self.model_arg() +
                          (['--num_seeds', str(self.args.key_num_seeds)] if self.args.key_num_seeds else []),
                          STAGE3)

    def main(self):
        with open(self.args.videos_json or os.path.join(self.p.root, 'videos.json')) as f:
            meta = json.load(f)
        videos = [v for v in meta if not self.args.videos or v in set(self.args.videos)]
        self.frames = {v: meta[v].get('frames', 0) for v in videos}
        self.say('{} videos, stages {}'.format(len(videos), ' '.join(self.args.stages)))
        for stage in self.args.stages:
            t0 = time.time()
            getattr(self, 'stage_' + stage)(videos)
            self.say('stage {} done in {:.0f}s'.format(stage, time.time() - t0))
        status = OrderedDict([('time', time.strftime('%Y-%m-%d %H:%M:%S')), ('videos', len(videos)),
                              ('stages', self.args.stages), ('counts', dict(sorted(self.status.items()))),
                              ('failed', self.failed)])
        with open(os.path.join(self.p.logs, 'status.json'), 'w') as f:
            json.dump(status, f, indent=1)
        print(json.dumps(status['counts'], indent=1))
        if self.dropped and self.args.final_dropped_log:
            with open(self.args.final_dropped_log, 'x') as f:
                json.dump(self.dropped, f, indent=1)
        if self.failed:
            print('{} failures, see {}'.format(len(self.failed), os.path.join(self.p.logs, 'status.json')))
        return 1 if self.failed else 0


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--stages', nargs='+', default=['track', 'caption', 'final', 'merge', 'key'],
                   choices=['track', 'gebd', 'caption', 'final', 'merge', 'key'])
    p.add_argument('--videos', nargs='*', default=[], help='only these stems')
    p.add_argument('--track_lanes', nargs='+', default=['0', '0', '0', '0'],
                   help='one GPU per lane (HOI-DETR -> SAM 2.1 -> dedup -> identity fix); repeat a GPU for several lanes')
    p.add_argument('--gebd_lanes', nargs='*', default=['0'], help='one GPU per GEBD lane (none: no GEBD)')
    p.add_argument('--ports', nargs='+', default=['8004', '8005', '8006', '8007'], help='vLLM servers')
    p.add_argument('--llm_model', default='',
                   help='model of the caption / merge / key steps: empty = the scripts\' default (vLLM on --ports); '
                        'gpt-5.4-mini = the OpenAI API (paid; --ports then only sets the caption lanes)')
    p.add_argument('--caption_lanes', type=int, default=8, help='caption requests in flight per server')
    p.add_argument('--cap_batch_decode', action='store_true',
                   help='caption: pass --batch_decode (same requests and outputs, less CPU time per video)')
    p.add_argument('--key_workers', type=int, default=32)
    p.add_argument('--key_num_seeds', type=int, default=0,
                   help='key: --num_seeds (1 = one reply per question, its key units as they are; default: 3 seeds, vote)')
    p.add_argument('--key_dir', default='key_units',
                   help='key: the key-units folder under --root (another one for another --key_num_seeds)')
    p.add_argument('--key_balance', action='store_true',
                   help='key: pass --balance (requests spread over the servers; same requests and outputs)')
    p.add_argument('--merge_workers', type=int, default=1,
                   help='merge: build_merged_units.py --workers (videos at once; same captions and units)')
    p.add_argument('--step_threads', type=int, default=2, help='CPU threads per step process')
    p.add_argument('--ram_budget_gb', type=float, default=0, help='option: admission budget for SAM2 RAM across processes on this root (0: off)')
    p.add_argument('--short_first', action='store_true', help='option: track the shortest videos first (default longest first)')
    p.add_argument('--videos_json', default='', help='instead of <root>/videos.json')
    p.add_argument('--questions_json', default='', help='instead of <root>/train_questions.json')
    p.add_argument('--merge_all_finals', action='store_true',
                   help='merge: every final caption in the final dir instead of listing the videos')
    p.add_argument('--final_skip_empty_captions', action='store_true',
                   help='option (default off): final drops caption segments with an empty caption instead of leaving the video out; '
                        'dropped ids go to the final json (dropped_empty_segments) and to --final_dropped_log')
    p.add_argument('--final_dropped_log', default='', help='with --final_skip_empty_captions: json list of per-video dropped segments')
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry_run', action='store_true')
    sys.exit(Runner(p.parse_args()).main())
