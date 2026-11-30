"""One test annotation file from the evaluation QA datasets, in the record format of
build_train_annotations.py, with a check that every video is available locally and a check of
what it shares with a train annotation file.

Dataset roots come from configs/paths.yaml (egotaskqa_root, procobject_root, ego4d_root,
hourvideo_root, egotempo_root, videgothink_root, egoplan2_root).

Sources (TEST_SOURCES):
  EgoTaskQA       <egotaskqa_root>/qa/direct/test_qas.json
                    explanatory / counterfactual / prediction / intent, as the train file
                    (build_train_annotations.py --extended: type / category, reference direct or indirect)
                  video: qa_videos_h264/<interval with '|' -> '_'>.mp4
  ProcObject-10K  <procobject_root>/testing.json (both groups, Needle-in-a-Haystack and Multi-hop
                  Reasoning; the group goes to meta_info.test_group)
                    counterfactual  qa_type == 'counterfact'
                    mistake         qa_type == 'mistake'
                  video: as the train file (LOCAL_LAYOUT)
  HourVideo       (not written by default: --datasets ... HourVideo to add it)
                  <hourvideo_root>/v1.0_release/json/dev_v1.0_annotations.json and samples_v1.0.json (the splits with answers;
                  test_v1.0.json has none; a qid in both is taken once, from dev), task 'reasoning/counterfactual'
                  (counterfactual). Multiple choice:
                  answer = the text of correct_answer_label, the options under meta_info.options
                  video: <ego4d_root>/v2/full_scale/<video_uid>.mp4 (the whole video, about an hour)
  EgoTempo        <egotempo_root>/egotempo_openQA.json, question_type 'future action prediction'
                  (future_action_prediction); open answer
                  video: <ego4d_root>/v2/full_scale/<video_uid>.mp4, the clip of clip_id
                  ({video_uid}_{start}_{end}) as meta_info.clip_start / clip_end (seconds)
  VidEgoThink     (not written by default: --datasets ... VidEgoThink to add it)
                  <videgothink_root>/data/final_hp_h2m.json and final_hp_m2l.json (hierarchy planning:
                  high-level goal -> next mid-level step, mid-level step -> low-level action list;
                  meta_info.hp_level h2m / m2l). The files have no id: '<hp_level>_<index in its file>'
                  video: <ego4d_root>/v2/full_scale/<video_uid>.mp4, start_time / end_time as clip_start / clip_end
  EgoPlan-Bench2  <egoplan2_root>/EgoPlan-Bench2.json (egoplan); multiple choice; the question
                  is the benchmark's template (EgoPlan-Bench2 repo, eval.py) on task_goal
                  video: <ego4d_root>/v2/full_scale/<video uid of sample_id>.mp4; task_start_frame and
                  current_observation_frame as in the annotation (meta_info)

Record (as build_train_annotations.py): id '<dataset>/<original id>', dataset, video_path, source,
question, answer, qa_type [subset names], meta_info (every other field of the original annotation,
plus annotation_file and video_available).

Overlap with --train (test_train_overlap.json): per test dataset, the questions whose id, whose
(video, question, answer), or whose (video, question) is in the train file, and the test videos
(Ego4D: video uid) that train questions also use. An Ego4D video is recognised by its uid and the
string 'Ego4D' in its path, so ego4d_root should contain 'Ego4D'.

Usage:
    python data_pipeline/questions/build_test_annotations.py --out_dir DIR [--train TRAIN_ANNOTATIONS]
    (default --train: train_annotations in configs/paths.yaml; --train "" skips the overlap check)
"""
import argparse
import json
import os
import re
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

from build_train_annotations import EGOTASKQA, PROCOBJECT, check_video, procobject_path
from egospark_paths import path   # the repo root is on sys.path through build_train_annotations

EGO4D = path('ego4d_root', 'v2', 'full_scale')
HOURVIDEO = path('hourvideo_root', 'v1.0_release', 'json')
EGOTEMPO = path('egotempo_root', 'egotempo_openQA.json')
VIDEGOTHINK = path('videgothink_root', 'data')
EGOPLAN2 = path('egoplan2_root', 'EgoPlan-Bench2.json')
EGOPLAN2_QUESTION = ('Considering the progress shown in the video and my current observation in the last frame, '
                     'what action should I take next in order to {}?')     # EgoPlan-Bench2 repo/eval.py
EGOTASKQA_SUBSETS = OrderedDict([
    ('explanatory', lambda q: 'explanatory' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('counterfactual', lambda q: 'counterfactual' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('prediction', lambda q: 'prediction' in q['type'] and q['reference'] in ('direct', 'indirect')),
    ('intent', lambda q: 'intent' in q['category'] and q['reference'] in ('direct', 'indirect')),
])
PROCOBJECT_SUBSETS = OrderedDict([('counterfactual', lambda q: q['qa_type'] == 'counterfact'),
                                  ('mistake', lambda q: q['qa_type'] == 'mistake')])


def rec(dataset, rid, path, source, question, answer, types, meta, annotation_file):
    meta = OrderedDict(meta)
    meta['annotation_file'] = annotation_file
    return OrderedDict([('id', '{}/{}'.format(dataset, rid)), ('dataset', dataset), ('video_path', path),
                        ('source', source), ('question', question), ('answer', answer),
                        ('qa_type', types), ('meta_info', meta)])


def egotaskqa():
    fn = os.path.join(EGOTASKQA, 'qa', 'direct', 'test_qas.json')
    with open(fn) as f:
        data = json.load(f)
    for q in data:
        types = [n for n, keep in EGOTASKQA_SUBSETS.items() if keep(q)]
        if types:
            yield rec('EgoTaskQA', q['question_id'],
                      os.path.join(EGOTASKQA, 'qa_videos_h264', q['interval'].replace('|', '_') + '.mp4'), 'LEMMA',
                      q['question'], q['answer'], types,
                      [(k, v) for k, v in q.items() if k not in ('question', 'answer')], fn)


def procobject():
    fn = os.path.join(PROCOBJECT, 'testing.json')
    with open(fn) as f:
        data = json.load(f)
    for group, qs in data.items():
        for q in qs:
            types = [n for n, keep in PROCOBJECT_SUBSETS.items() if keep(q)]
            if types:
                meta = [(k if k != 'video_path' else 'video_path_original', v) for k, v in q.items()
                        if k not in ('question', 'answer', 'source')] + [('test_group', group)]
                yield rec('ProcObject-10K', q['id'], procobject_path(q['video_path']), q['source'],
                          q['question'], q['answer'], types, meta, fn)


def hourvideo():
    seen = set()                                        # samples_v1.0 repeats dev questions: dev first
    for name in ('dev_v1.0_annotations.json', 'samples_v1.0.json'):
        fn = os.path.join(HOURVIDEO, name)
        with open(fn) as f:
            data = json.load(f)
        for uid, v in data.items():
            for q in v['benchmark_dataset']:
                if q['task'] != 'reasoning/counterfactual' or q['qid'] in seen:
                    continue
                seen.add(q['qid'])
                options = OrderedDict()
                for line in q['mcq_test'].split('\n'):
                    m = re.match(r'^\s*([A-E])\.\s*(.*)$', line)
                    if m:
                        options[m.group(1)] = m.group(2).strip()
                meta = [(k, v2) for k, v2 in q.items() if k not in ('question',)] + [
                    ('options', options), ('video_metadata', v.get('video_metadata')), ('split', name.split('_')[0])]
                yield rec('HourVideo', q['qid'], os.path.join(EGO4D, q['video_uid'] + '.mp4'), 'Ego4D',
                          q['question'], options[q['correct_answer_label']], ['counterfactual'], meta, fn)


def egotempo():
    with open(EGOTEMPO) as f:
        data = json.load(f)['annotations']
    for q in data:
        if q['question_type'] != 'future action prediction':
            continue
        uid, start, end = q['clip_id'][:36], *map(float, q['clip_id'][37:].split('_'))
        meta = [(k, v) for k, v in q.items() if k not in ('question', 'answer')] + [
            ('video_uid', uid), ('clip_start', start), ('clip_end', end)]
        yield rec('EgoTempo', q['question_id'], os.path.join(EGO4D, uid + '.mp4'), 'Ego4D', q['question'], q['answer'],
                  ['future_action_prediction'], meta, EGOTEMPO)


def videgothink():
    for level in ('h2m', 'm2l'):
        fn = os.path.join(VIDEGOTHINK, 'final_hp_{}.json'.format(level))
        with open(fn) as f:
            data = json.load(f)
        for i, q in enumerate(data):
            meta = [(k if k != 'video_path' else 'video_path_original', v) for k, v in q.items()
                    if k not in ('question', 'answer')] + [('clip_start', q['start_time']), ('clip_end', q['end_time']),
                                                           ('hp_level', level)]
            yield rec('VidEgoThink', '{}_{}'.format(level, i), os.path.join(EGO4D, q['video_uid'] + '.mp4'), 'Ego4D',
                      q['question'], q['answer'], ['hierarchy_planning'], meta, fn)


def egoplan2():
    with open(EGOPLAN2) as f:
        data = json.load(f)
    for q in data:
        uid = q['sample_id'].rsplit('_', 1)[0]
        meta = [(k, v) for k, v in q.items() if k != 'answer'] + [('video_uid', uid), ('question_template', 'repo/eval.py')]
        yield rec('EgoPlan-Bench2', q['sample_id'], os.path.join(EGO4D, uid + '.mp4'), 'Ego4D',
                  EGOPLAN2_QUESTION.format(q['task_goal']), q['answer'], ['egoplan'], meta, EGOPLAN2)


TEST_SOURCES = OrderedDict([('EgoTaskQA', egotaskqa), ('ProcObject-10K', procobject), ('HourVideo', hourvideo),
                            ('EgoTempo', egotempo), ('VidEgoThink', videgothink), ('EgoPlan-Bench2', egoplan2)])


def video_key(r):
    """the video a record uses: the Ego4D uid when it is an Ego4D video, else the path"""
    p = r['video_path']
    m = re.search(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})', p)
    return ('ego4d', m.group(1)) if m and 'Ego4D' in p else ('path', p)


def norm(s):
    return re.sub(r'\s+', ' ', json.dumps(s, ensure_ascii=False) if not isinstance(s, str) else s).strip().lower()


def overlap(test, train):
    ids = {r['id'] for r in train}
    qa = {(video_key(r), norm(r['question']), norm(r['answer'])) for r in train}
    qv = {(video_key(r), norm(r['question'])) for r in train}
    vids = Counter(video_key(r) for r in train)
    train_ds = {}
    for r in train:
        train_ds.setdefault(video_key(r), set()).add(r['dataset'])
    out = OrderedDict()
    for ds in TEST_SOURCES:
        rs = [r for r in test if r['dataset'] == ds]
        if not rs:
            continue
        tv = {video_key(r) for r in rs}
        shared = tv & set(vids)
        out[ds] = OrderedDict([
            ('questions', len(rs)),
            ('same_id', sum(r['id'] in ids for r in rs)),
            ('same_video_question_answer', sum((video_key(r), norm(r['question']), norm(r['answer'])) in qa for r in rs)),
            ('same_video_question', sum((video_key(r), norm(r['question'])) in qv for r in rs)),
            ('videos', len(tv)), ('videos_also_in_train', len(shared)),
            ('questions_on_a_train_video', sum(video_key(r) in shared for r in rs)),
            ('train_datasets_on_shared_videos', dict(Counter(d for v in shared for d in train_ds[v]))),
            ('examples_same_video_question', [r['id'] for r in rs if (video_key(r), norm(r['question'])) in qv][:10])])
    return out


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    out, counts = [], Counter()
    for ds, gen in TEST_SOURCES.items():
        if ds not in args.datasets:
            continue
        for r in gen():
            out.append(r)
            counts[ds] += 1
            counts.update('{}:{}'.format(ds, t) for t in r['qa_type'])
    assert len({r['id'] for r in out}) == len(out), 'duplicate ids'
    videos = sorted({r['video_path'] for r in out})
    with ThreadPoolExecutor(args.workers) as pool:
        problem = dict(zip(videos, pool.map(check_video, videos)))
    for r in out:
        r['meta_info']['video_available'] = problem[r['video_path']] is None
    missing = [v for v in videos if problem[v]]
    per_video = Counter(r['video_path'] for r in out)
    info = {r['video_path']: (r['dataset'], r['source']) for r in out}

    ann = os.path.join(args.out_dir, 'test_annotations.json')
    with open(ann, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out_dir, 'test_missing_videos.txt'), 'w') as f:
        for v in missing:
            f.write('{}\t{}\t{}\t{}\t{}\n'.format(v, *info[v], per_video[v], problem[v]))
    summary = OrderedDict([
        ('questions', len(out)), ('by_subset', dict(counts)), ('videos', len(videos)), ('missing_videos', len(missing)),
        ('questions_with_missing_video', sum(per_video[v] for v in missing)),
        ('missing_reasons', dict(Counter(problem[v] for v in missing)))])
    with open(os.path.join(args.out_dir, 'test_annotations_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    if args.train:
        with open(args.train) as f:
            train = json.load(f)
        ov = OrderedDict([('train', args.train), ('by_test_dataset', overlap(out, train))])
        with open(os.path.join(args.out_dir, 'test_train_overlap.json'), 'w') as f:
            json.dump(ov, f, indent=1)
        print(json.dumps(ov, indent=1))
    print(json.dumps(summary, indent=1))
    print('->', ann)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir', required=True)
    p.add_argument('--train', default=None,
                   help='train annotations to check the overlap with (default: train_annotations in '
                        'configs/paths.yaml; "" = no check)')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--datasets', nargs='+', default=[d for d in TEST_SOURCES if d not in ('HourVideo', 'VidEgoThink')],
                   choices=list(TEST_SOURCES),
                   help='sources to write (default: all but HourVideo and VidEgoThink)')
    args = p.parse_args()
    if args.train is None:
        args.train = path('train_annotations')
    main(args)
