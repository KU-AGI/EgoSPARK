"""Model inputs of one example: the chat prompt (system, video + question) with the generation prompt of the
non-thinking mode, as the benchmark inference sends it (enable_thinking False), then the target trace and
<|im_end|>. The target is appended as text after the template, so the chat template cannot rewrite its
<think> block. Labels: the target tokens and <|im_end|>; everything before is -100.

Video budget (total_pixels): lowered from video.total_pixels until the sequence fits max_seq_len. Its text length is
  default                the example's own prompt + target
  reserve_target_tokens  the prompt + this many target tokens (then lowered further if the real target is longer)
  budget_ref             {system: <prompt>}: the text of a reference format, that prompt + the trace as generated
                         (target_original), in place of this one; with reserve_target_tokens as well, exactly the
                         resolution a run of that format gets.
                         A text longer than the reference's may then exceed max_seq_len by its few extra tokens
"""
import re

import torch
from torch.utils.data import Dataset
from transformers.video_utils import VideoMetadata

from .prompts import SYSTEM_PROMPTS, USER_TEMPLATE
from .video import load_video, video_tokens

EVIDENCE_BLOCK = re.compile(r'<evidence(?:\s+[^>]*)?>.*?</evidence>', re.S)
# role_event_interleaved_v3 (a target with <event id=...>): the evidence section is its grounding, the <t> times and
# <box> tags (the prose around them, inside or outside the event blocks, is reasoning)
V3_GROUNDING = re.compile(r'<t>[^<>]*</t>|<box role="[a-z]+">[^<>]*</box>')
# event span (option data.event_span_section, default off): the event declaration of a v3 trace, i.e.
# each event header with its interval and its description line (<event id="E1"><t>a</t> <t>b</t> The hand ...).
# Not: the box instants, boxes, relations, answer, </grounding>.
V4_EVENT_HEAD = re.compile(r'<event id="[^"]*"><event_start>[^<>]*</event_start><event_end>[^<>]*</event_end>')
V3_EVENT_SPAN = re.compile(r'<event id="[^"]*">\s*<t>[^<>]*</t>\s*<t>[^<>]*</t>[^\n<]*')
IGNORE = -100
END = '<|im_end|>'
PATCH_TEXT_TOKENS = 9            # per temporal patch: "<12.5 seconds>" (~7 tokens) + <|vision_start|> + <|vision_end|>


def prompt_text(processor, system, question, user_text=None, video=True):
    # user_text (option): the verbatim user message instead of USER_TEMPLATE(question)
    # video=False (option): no video placeholder
    text = USER_TEMPLATE.format(question=question) if user_text is None else user_text
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': ([{'type': 'video'}] if video else []) + [{'type': 'text', 'text': text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class TraceDataset(Dataset):
    def __init__(self, examples, processor, cfg):
        self.examples, self.processor, self.cfg = examples, processor, cfg
        self.system = SYSTEM_PROMPTS[cfg['prompt']['system']]
        tok = processor.tokenizer
        self.im_start = tok.convert_tokens_to_ids('<|im_start|>')
        p = prompt_text(processor, self.system, 'x')
        # tokens of the generation prompt after the last <|im_start|> ("assistant\n<think>\n\n</think>\n\n")
        self.gen_len = len(tok('<|im_start|>' + p.rsplit('<|im_start|>', 1)[1], add_special_tokens=False).input_ids)

    def __len__(self):
        return len(self.examples)

    def process(self, frames, meta, text, total_pixels):
        v = self.cfg['video']
        return self.processor(text=[text], videos=[frames], video_metadata=[VideoMetadata(**meta)],
                              do_sample_frames=False, return_tensors='pt',
                              size={'longest_edge': int(total_pixels), 'shortest_edge': v['min_pixels']})

    def sections(self, target, n_labels):
        """a section id per target token: 0 evidence (inside an <evidence> block, wherever it is), 2 answer (from
        <answer> on, <|im_end|> included), 1 reason (the rest); None when the target alone does not tokenize to the
        labelled tokens (then no section losses for this example)"""
        enc = self.processor.tokenizer(target + END, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc['input_ids']) != n_labels:
            return None
        pattern = V3_GROUNDING if '<event id="' in target else EVIDENCE_BLOCK
        spans = [(m.start(), m.end()) for m in pattern.finditer(target)]
        ans = target.find('<answer>')
        if ans < 0:
            return None
        ids = []
        v3 = pattern is V3_GROUNDING                     # v3: a token overlapping a tag (e.g. "\n<") is grounding
        for a, z in enc['offset_mapping']:
            # evidence first: the free-form format holds its evidence inside <answer> (no other format does)
            inside = any(a < e and z > s for s, e in spans) if v3 else any(s <= a < e for s, e in spans)
            ids.append(0 if inside else 2 if a >= ans else 1)
        if v3 and self.cfg.get('event_stop_section'):    # option: E = v4 event header with start/end
            # times; D = see below
            ev = [(m.start(), m.end()) for m in V4_EVENT_HEAD.finditer(target)]
            # D: the tag prefix that identifies the branch after </event>: '<eve' (next event),
            # '<rel' (relations), '</ev' (end of the evidence list) -> the tokens covering those 4 chars
            ev += [(m.end(), m.end() + 4) for m in re.finditer(r'</event>\s*', target)]
            ids = [3 if any(a < e and z > s for s, e in ev) else k for k, (a, z) in zip(ids, enc['offset_mapping'])]
            if '<event id="' in target and 3 not in ids:
                raise ValueError('event_stop_section: events in the target but no E/D token')
        if v3 and self.cfg.get('event_span_section'):    # section 3 'event_span' overrides the other ids
            ev = [(m.start(), m.end()) for m in V3_EVENT_SPAN.finditer(target)]
            ids = [3 if any(a < e and z > s for s, e in ev) else k for k, (a, z) in zip(ids, enc['offset_mapping'])]
            if '<event id="' in target and 3 not in ids:
                raise ValueError('event_span_section: events in the target but no event-span token')
        return ids

    def question_positions(self, ids, start, ex):
        """positions of the question words in the user turn: the user text after the last <|vision_end|> before the
        target ends at the next <|im_end|>; its tokens must equal the tokenized user text (checked); the "Question: "
        prefix tokens are excluded (a token counts when it overlaps the question span, e.g. " Considering")"""
        tok = self.processor.tokenizer
        ve, ie = tok.convert_tokens_to_ids('<|vision_end|>'), tok.convert_tokens_to_ids(END)
        ids_l = ids.tolist()
        v = max(k for k in range(start) if ids_l[k] == ve)
        e = next(k for k in range(v + 1, start) if ids_l[k] == ie)
        user = ex.get('user_text') or USER_TEMPLATE.format(question=ex['question'])
        enc = tok(user, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc['input_ids'])
        if ids_l[e - n:e] != enc['input_ids']:
            raise ValueError('question_positions: user text tokens not found before <|im_end|> ' + ex['question_id'])
        q0 = user.rfind(ex['question'])
        if q0 < 0:
            raise ValueError('question_positions: question not in the user text ' + ex['question_id'])
        pos = [e - n + k for k, (a, z) in enumerate(enc['offset_mapping']) if z > q0 and z > a]   # tokens overlapping the question
        if not pos:
            raise ValueError('question_positions: no question token ' + ex['question_id'])
        return pos

    def interaction_positions(self, target, ids, start):
        """input_ids positions for the llm_side heads: per instant box of a v3 event, the position whose
        hidden state predicts the token holding the first coordinate digit (no coordinate read yet); per event, the
        last token of </event>. Checked against the real input ids (target tokens = ids[start:])."""
        enc = self.processor.tokenizer(target + END, add_special_tokens=False, return_offsets_mapping=True)
        if enc['input_ids'] != ids[start:].tolist():
            raise ValueError('interaction_positions: target tokens differ from the input ids')
        off = enc['offset_mapping']
        def tok_of(c):                                     # index of the token containing char c
            return next(k for k, (a, z) in enumerate(off) if a <= c < z)
        anchors, events = [], []
        for m in re.finditer(r'<event id="([^"]+)">(.*?)</event>', target, re.S):
            eid, body0 = m.group(1), m.start(2)
            v1_header = m.group(2).startswith('<t>')       # v1: the interval is the first <t> pair of the body
            hv = re.match(r'<event_start>([0-9.]+)</event_start><event_end>([0-9.]+)</event_end>', m.group(2)) or \
                re.match(r'<t>([0-9.]+)</t> <t>([0-9.]+)</t>', m.group(2))
            es, ee = (float(hv.group(1)), float(hv.group(2))) if hv else (None, None)
            units = [(u.start(), u.group(1)) for u in re.finditer(r'<interaction id="([^"]+)">', m.group(2))]
            for line in re.finditer(r'<t>([0-9.]+)</t>([^\n]*)', m.group(2)):
                if v1_header and line.start() == 0:        # the header interval line, not an instant line
                    continue
                prev = [u for u in units if u[0] < line.start()]
                iid = prev[-1][1] if prev else None
                nth = m.group(2)[prev[-1][0]:line.start()].count('\n<t>') if prev else 0   # instant lines before it
                t = float(line.group(1))
                ph = None if es is None else max(0, min(2, int(3 * (t - es) / max(ee - es, 1e-6))))   # event third
                for b in re.finditer(r'<box role="([a-z]+)"(?: track="([^"<>]*)")?>\[(\d+), (\d+), (\d+), (\d+)\]</box>',
                                     line.group(2)):
                    c = body0 + line.start(2) + b.start(3)  # first coordinate digit
                    k = tok_of(c)
                    if off[k - 1][1] > c:
                        raise ValueError('interaction_positions: token before the coordinates reads a digit')
                    anchors.append((start + k - 1, eid, b.group(1), t, [int(b.group(x)) for x in (3, 4, 5, 6)],
                                    iid, nth, b.group(2), ph))
                    # (pos, event, role, time, box, interaction id, endpoint slot (line index in the interaction),
                    #  track id (v4f), event-time third)
            events.append((start + tok_of(m.end() - 1), eid))
        return dict(anchors=anchors, events=events)

    def __getitem__(self, i):
        ex = self.examples[i]
        v = self.cfg['video']
        frames, meta = load_video(ex, v['context_fps'])
        # prompt_question (optional): the question text as prompted (e.g. question + predicted evidence); the
        # meta question (aux-head question embedding, answer judge) stays the original question
        prompt = prompt_text(self.processor, self.system, ex.get('prompt_question') or ex['question'], ex.get('user_text'))
        text = prompt + ex['target'] + END
        n_text = len(self.processor.tokenizer(text, add_special_tokens=False).input_ids)
        extra = 0                                            # text tokens the length checks below add to this text's
        reserve = self.cfg.get('reserve_target_tokens')
        ref = self.cfg.get('budget_ref')
        if ref:                                              # the video budget of the reference format, exactly: its
            ref_prompt = prompt_text(self.processor, SYSTEM_PROMPTS[ref['system']], ex['question'])   # prompt and
            ref_text = ref_prompt + ex.get('target_original', ex['target']) + END   # the trace as generated stand in
            n_ref = len(self.processor.tokenizer(ref_text, add_special_tokens=False).input_ids)   # for this text in
            extra, n_text = n_ref - n_text, n_ref            # every budget step (the video tokens do not depend on
            prompt = ref_prompt                              # the text), so the resolution is the reference run's
        if reserve:                                          # the video budget does not depend on this target's length,
            n_text = len(self.processor.tokenizer(prompt, add_special_tokens=False).input_ids) + reserve   # so formats
            # with shorter targets do not get a higher video resolution (a longer target: lowered below if needed)
        n_patch = (len(frames) + 1) // 2
        total = v['total_pixels']
        # video tokens that fit: max_seq_len minus the text and the per-patch "<t seconds>" + vision start / end
        budget = self.cfg['max_seq_len'] - n_text - n_patch * PATCH_TEXT_TOKENS
        n_vid = video_tokens(len(frames), meta['height'], meta['width'], total, v['min_pixels'])
        if n_vid > budget:                                   # never truncate: lower the pixel budget instead
            total = max(v['min_pixels'], int(total * max(budget, 1) / n_vid * 0.97))
        out = self.process(frames, meta, text, total)
        while out['input_ids'].shape[1] + extra > self.cfg['max_seq_len'] and total > v['min_pixels']:
            total = max(v['min_pixels'], int(total * 0.9))   # still too long (rounding of the resize): lower again
            out = self.process(frames, meta, text, total)
        if out['input_ids'].shape[1] > self.cfg['max_seq_len']:   # the text alone does not fit: kept, reported
            print('WARNING: {} {}: {} tokens > max_seq_len {} at the minimum pixel budget'.format(
                ex['question_id'], ex['type'], out['input_ids'].shape[1], self.cfg['max_seq_len']), flush=True)
        ids = out['input_ids'][0]
        starts = (ids == self.im_start).nonzero().flatten()
        start = int(starts[-1]) + self.gen_len               # first target token
        labels = torch.full_like(ids, IGNORE)
        labels[start:] = ids[start:]
        if ex.get('loss_char_span'):                         # option (infilling): CE only on the target tokens that
            a, b = ex['loss_char_span']                      # overlap the char span [a, b) (the missing event); the rest
            enc = self.processor.tokenizer(ex['target'] + END, add_special_tokens=False, return_offsets_mapping=True)
            if enc['input_ids'] != ids[start:].tolist():     # (other events, <|im_end|>) is not supervised
                raise ValueError('loss_char_span: target tokens differ from the input ids ' + ex['question_id'])
            keep = [k for k, (x, y) in enumerate(enc['offset_mapping']) if x < b and y > a and k < len(enc['input_ids']) - 1]
            if not keep:
                raise ValueError('loss_char_span: no token in the span ' + ex['question_id'])
            span_text = self.processor.tokenizer.decode([enc['input_ids'][k] for k in keep])
            if span_text.strip() != ex['target'][a:b].strip():
                raise ValueError('loss_char_span: span tokens decode to {!r}, expected {!r}'.format(
                    span_text[:80], ex['target'][a:b][:80]))
            m = torch.full_like(labels, IGNORE)
            idx = torch.as_tensor([start + k for k in keep], dtype=torch.long)
            m[idx] = labels[idx]
            labels = m
        out = {k: v for k, v in out.items()}
        out['labels'] = labels[None]
        out['target_start'] = start
        out['target_sections'] = self.sections(ex['target'], len(ids) - start)
        if self.cfg.get('relation_label_tokens'):          # option: target-token index + class of
            import re as _re                                 # every <relation>Ei R Ej</relation> label word (one token)
            enc = self.processor.tokenizer(ex['target'] + END, add_special_tokens=False, return_offsets_mapping=True)
            if enc['input_ids'] != ids[start:].tolist():
                raise ValueError('relation_label_tokens: target tokens differ from the input ids ' + ex['question_id'])
            cls = {'before': 0, 'causes': 1, 'enables': 2}
            rel = []
            for m in _re.finditer(r'<relation>E\d+ (causes|enables|before) E\d+</relation>', ex['target']):
                a_, b_ = m.start(1), m.end(1)
                ks = [k for k, (x, y) in enumerate(enc['offset_mapping']) if x < b_ and y > a_]
                if len(ks) != 1 or self.processor.tokenizer.decode([enc['input_ids'][ks[0]]]).strip() != m.group(1):
                    raise ValueError('relation_label_tokens: label is not one token ' + ex['question_id'])
                rel.append((ks[0], cls[m.group(1)]))
            out['rel_tokens'] = rel
        if self.cfg.get('question_positions'):             # full-trace aux heads (option): input positions of the question
            out['q_positions'] = self.question_positions(ids, start, ex)   # tokens of the user turn (prompt side)
        if self.cfg.get('interaction_positions'):          # llm_side heads (option; default off)
            out['interaction'] = self.interaction_positions(ex['target'], ids, start)
        out['index'] = i
        out['meta'] = {k: ex[k] for k in ('question_id', 'type', 'rollout', 'dataset', 'capability', 'question',
                                          'gt_answer', 'target')}
        out['meta']['total_pixels'] = total
        if ex.get('key_events'):                             # option: key events text (descriptions)
            out['meta']['key_events'] = ex['key_events']
        if self.cfg.get('aux_labels_dir'):                   # optional: aux-head labels (one <question_id>.json per question)
            import json
            import os
            with open(os.path.join(self.cfg['aux_labels_dir'], ex['question_id'] + '.json')) as f:
                out['aux'] = json.load(f)
        return out


def collate(batch):
    """micro batch 1: the one example as is (the video sequences differ too much to pad together)"""
    if len(batch) != 1:
        raise ValueError('micro_batch_size must be 1 (got {})'.format(len(batch)))
    return batch[0]
