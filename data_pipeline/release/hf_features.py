"""Explicit schema of train.jsonl / eval.jsonl of build_hf_jsonl.py (the json builder infers types from the first rows, where e.g.
video.source_frames is always null). Used by the dataset card (dataset_info.features, printed by `python hf_features.py`) and by
local load checks, e.g. datasets.load_dataset('json', data_files=..., features=FEATURES)."""
from datasets import Features, Sequence, Value

BOX = {'frame': Value('int32'), 'time': Value('float64'), 'bbox': Sequence(Value('int32'))}
FEATURES = Features({
    'question_id': Value('string'), 'question': Value('string'), 'answer': Value('string'),
    'video': {'clip_id': Value('string'), 'source_path': Value('string'), 'clip_start': Value('float64'), 'clip_end': Value('float64'),
              'source_frames': Sequence(Value('int64')), 'fps': Value('float64'), 'num_frames': Value('int32'),
              'width': Value('int32'), 'height': Value('int32'), 'num_tokens': Value('int32')},
    'source': {'dataset': Value('string'), 'source_question_id': Value('string'), 'video_dataset': Value('string')},
    'grounding': {
        'events': [{'event_id': Value('string'), 'start': Value('float64'), 'end': Value('float64'), 'description': Value('string')}],
        'interactions': [{'interaction_id': Value('string'), 'event_id': Value('string'), 'description': Value('string'),
                          'participants': [{'track_id': Value('string'), 'role': Value('string'), 'boxes': [BOX]}]}],
        'dependencies': [{'source': Value('string'), 'target': Value('string'), 'type': Value('string')}]},
    'meta_info': {'split': Value('string'), 'is_gold': Value('bool'), 'capability': Value('string'), 'question_type': Sequence(Value('string')),
                  'recording_id': Value('string'), 'num_events': Value('int32'), 'num_interactions': Value('int32'),
                  'annotation_version': Value('string')},
})

if __name__ == '__main__':
    import yaml
    print(yaml.safe_dump({'dataset_info': {'features': FEATURES._to_yaml_list()}}, sort_keys=False))
