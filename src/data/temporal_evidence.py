"""Temporal-only evidence format (key events with their intervals and descriptions).

Output: <evidence> with one <event id="Ek"><start/><end/><description/></event> per key event, chronological, no boxes,
relations or answer. Two input tasks share TEMPORAL_SYSTEM_PROMPT:
  GTA     user text "Question: {question}"; target = the full GT evidence set (CE on every target token)
  infill  user text = INFILL_USER_PROMPT with the partial evidence (one <missing_event id="Ek"/>); target = the SAME full
          evidence set; CE only on the missing event's <event>...</event> span (collator option loss_char_span)
"""
import re

SCHEMA = 'temporal_evidence_v1'

TEMPORAL_SYSTEM_PROMPT = """You are an egocentric video question-answering assistant.

Given a video, a question, and optional partial evidence, identify and temporally ground the key events needed to answer the question.

# Tasks
1. Analyze the question to determine what visual evidence is needed, such as actions, interactions, prerequisites, or state changes.
2. Examine the video to locate relevant events. If partial evidence is provided, use the given events and their intervals to locate the missing event.
3. Select all events needed to answer the question and identify their temporal boundaries based on visual evidence.

# Rules
- Ground only observed events, including for hypothetical, counterfactual, and anticipation questions.
- Keep each interval focused on the relevant event while preserving the context needed to interpret it.
- Describe each event concisely using observable actions or state changes.
- In partial evidence, <missing_event> marks an omitted event. Output the complete evidence set, replacing it with a grounded <event> and retaining all given events.
- List events chronologically with sequential IDs (E1, E2, ...). Use timestamps in seconds.
- Output only the specified structure, without additional reasoning or answers.

# Output Format
<evidence>
  <event id="E1">
    <start>...</start>
    <end>...</end>
    <description>...</description>
  </event>
  ...
</evidence>"""

GTA_USER_PROMPT = """Question: {question}"""

INFILL_USER_PROMPT = """Question: {question}

Partial evidence:
{partial_evidence}

Use the provided events to locate and temporally ground the event marked by <missing_event> in the video. Output the complete evidence set in chronological order, retaining the given events and replacing <missing_event> with the recovered event."""


def event_block(eid, start, end, desc):
    return ('  <event id="{}">\n    <start>{:.1f}</start>\n    <end>{:.1f}</end>\n    <description>{}</description>\n'
            '  </event>').format(eid, start, end, desc)


def serialize(events, missing=None):
    """events: [(id, start, end, description)] chronological -> (text, char span of the missing event's block or None).
    missing: index of the event replaced by <missing_event id="Ek"/> (partial evidence) -- returns the partial text"""
    parts, span, pos = ['<evidence>'], None, len('<evidence>\n')
    for i, (eid, s, e, d) in enumerate(events):
        blk = '  <missing_event id="{}"/>'.format(eid) if i == missing else event_block(eid, s, e, d)
        parts.append(blk)
    parts.append('</evidence>')
    return '\n'.join(parts)


def missing_span(target, eid):
    """char span [a, b) of <event id="eid">...</event> in a serialized target (the indentation before it excluded)"""
    m = re.search(r'<event id="{}">.*?</event>'.format(re.escape(eid)), target, re.S)
    if not m:
        raise ValueError('no event {} in target'.format(eid))
    return [m.start(), m.end()]


_EV = re.compile(r'<event id="(E\d+)">\s*<start>\s*([0-9]+(?:\.[0-9]+)?)\s*</start>\s*<end>\s*([0-9]+(?:\.[0-9]+)?)\s*</end>'
                 r'\s*<description>(.*?)</description>\s*</event>', re.S)


def parse_temporal(reply, duration=float('inf')):
    """-> dict(format_ok, events=[(id, start, end, desc)], intervals, parse_error) (+ the keys the loader checks)"""
    text = (reply or '').strip()
    m = re.fullmatch(r'<evidence>\s*(.*?)\s*</evidence>', text, re.S)
    out = dict(format_ok=False, events=[], intervals=[], parse_error=None, answer='', evidence_null=False,
               evidence_valid=False)
    if not m:
        out['parse_error'] = 'expected <evidence>...</evidence> only'
        evs = [(a, float(b), float(c), d.strip()) for a, b, c, d in _EV.findall(text)]   # partial (truncated) credit
        out.update(events=evs, intervals=[[s, e] for _, s, e, _ in evs if e > s])
        return out
    body = m.group(1)
    evs = [(a, float(b), float(c), d.strip()) for a, b, c, d in _EV.findall(body)]
    rest = _EV.sub('', body).strip()
    out.update(events=evs, intervals=[[s, e] for _, s, e, _ in evs if e > s])
    if rest:
        out['parse_error'] = 'unexpected content: ' + rest[:60]
    elif not evs:
        out['parse_error'] = 'no event'
    elif any(not (0 <= s < e <= duration + 1.0) for _, s, e, _ in evs):
        out['parse_error'] = 'invalid interval'
    elif [a for a, _, _, _ in evs] != ['E{}'.format(i + 1) for i in range(len(evs))]:
        out['parse_error'] = 'event ids not sequential'
    else:
        out['format_ok'] = out['evidence_valid'] = True
    return out

# self-verification / single-pass prompt variants (diagnostics; not used by the released code)
VERIFY_SYSTEM_PROMPT = """You are an egocentric video evidence verification assistant.

Given a video, a question, and candidate events, identify which candidates provide visual evidence needed to answer the question.

# Tasks
1. Determine what evidence is needed to answer the question.
2. Examine the video and assess each candidate against the question.
3. Select the candidates that provide the required evidence.

# Rules
- Base your decisions on observed video evidence, not semantic similarity alone.
- Consider relevant actions, prerequisites, interactions, and state changes.
- Select all candidates needed to answer the question.
- Use only the provided candidate IDs.
- Do not assume that the number of relevant events is known.
- If none of the candidates provides sufficient evidence, output <selected>none</selected>.
- Output only the selected IDs in chronological order.

# Output Format
<selected>C1,C3</selected>"""

VERIFY_USER_PROMPT = """Question: {question}

Candidate events:
{candidate_events}"""

SINGLE_PASS_SYSTEM_PROMPT = TEMPORAL_SYSTEM_PROMPT.replace("""# Tasks
1. Analyze the question to determine what visual evidence is needed, such as actions, interactions, prerequisites, or state changes.
2. Examine the video to locate relevant events. If partial evidence is provided, use the given events and their intervals to locate the missing event.
3. Select all events needed to answer the question and identify their temporal boundaries based on visual evidence.""", """# Tasks
1. Analyze the question to identify the visual evidence needed to answer it.
2. Examine the video to identify candidate events, including relevant actions, prerequisites, and state changes.
3. Verify which events provide the required visual evidence and check whether any necessary events are missing.
4. Output the selected events with their temporal boundaries.""")
assert SINGLE_PASS_SYSTEM_PROMPT != TEMPORAL_SYSTEM_PROMPT


def parse_selected(reply, valid_ids):
    """'<selected>C1,C3</selected>' -> (ids, status): status ok / none / invalid_format / invalid_id"""
    m = re.fullmatch(r'\s*<selected>(.*?)</selected>\s*', reply or '', re.S)
    if not m:
        return [], 'invalid_format'
    body = m.group(1).strip()
    if body.lower() == 'none':
        return [], 'none'
    ids = [x.strip() for x in body.split(',') if x.strip()]
    bad = [x for x in ids if x not in valid_ids]
    ids = [x for x in ids if x in valid_ids]
    return list(dict.fromkeys(ids)), ('invalid_id' if bad else 'ok')
