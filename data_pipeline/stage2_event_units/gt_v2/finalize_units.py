"""Caption of a merged event unit (used by build_merged_units.py).

A merged unit gets one caption built left to right over its pairs (A = the caption so far, B = the next segment):
  same_action          keep A (the earliest segment's caption: the two describe the same units)
  contains, container A keep A
  contains, container B take B when A's caption is exactly the last segment's own (B then
                       covers everything); otherwise generate
  overlap              generate one caption from A and B (MERGED_CAPTION_SYSTEM_PROMPT: each
                       action once, the shared action not repeated, nothing added, track IDs kept)
build_merged_units.py adds one line to MERGED_CAPTION_SYSTEM_PROMPT and generates the caption with Qwen3.6-27B
(text only, thinking off, temperature 0, cached).
"""

MERGED_CAPTION_SYSTEM_PROMPT = """You merge the captions of two consecutive segments of an egocentric video into one caption for the combined segment.

The two segments were judged to be parts of one continuing activity: they share at least one action unit (the same action on the same object), and each may also describe actions of its own.

Write one caption that:
- describes every action of A and of B, in chronological order (A's actions before B's, except that an action shared by both is described once, where it continues);
- describes a shared action only once, never twice;
- adds nothing that is in neither caption: no new objects, actions, results, or intentions;
- keeps every hand and object exactly as written, including the track IDs in parentheses ("the hand (H_001)", "the metal spoon (O_006)");
- uses the same style as the inputs: present tense, third person, one to three sentences.

Return ONLY one valid JSON object: {"caption": "..."}"""


def build_caption(segs, pairs, fuse):
    """segs: the unit's segments; pairs: their final (label, container) -> (caption, rule)"""
    caption, own_last, rules = segs[0]['caption'], True, []
    for (label, container), b in zip(pairs, segs[1:]):
        if label == 'same_action' or (label == 'contains' and container == 'A'):
            rules.append('{}:keep'.format(label if label == 'same_action' else 'contains_A'))
            own_last = own_last and label == 'same_action'
        elif label == 'contains' and own_last:
            caption, own_last = b['caption'], True
            rules.append('contains_B:take_B')
        else:
            caption, own_last = fuse(caption, b['caption']), False
            rules.append('{}:generated'.format('contains_B' if label == 'contains' else label))
    return caption, rules
