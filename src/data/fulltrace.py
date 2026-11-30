"""Full-trace format (key events, grounded interactions, answer) of the training rows ('gt_evidence' / target of the fulltrace rows).

Input : video + question only (user text "Question: {question}", as the temporal format); chat template with enable_thinking False
        (the template's empty <think></think> precedes the reply; the reply has no further think tags).
Output: <evidence> (temporal_evidence_v1 serialization, src/data/temporal_evidence.py) -> <grounding> (per event, per interaction one <t> and the
        role boxes) -> <answer>. No relations.
"""
import re

SCHEMA = 'fulltrace_v1'

FULLTRACE_SYSTEM_PROMPT = """You are an egocentric video question-answering assistant.

Given a video and a question, identify and temporally ground the key events needed to answer the question, ground the hand-object interactions in each key event, and answer the question.

# Definitions
- Hand: a hand of the person wearing the camera.
- Tool: an object held by a hand and used on another object, such as a knife, a spoon, or a cloth.
- Target: the object acted on, directly by a hand or through a tool.
- Interaction: a hand manipulating a target, either directly or with a tool it holds.

# Tasks
1. Analyze the question to determine what visual evidence is needed, such as actions, interactions, prerequisites, or state changes.
2. Examine the video to locate relevant events. Select all events needed to answer the question and identify their temporal boundaries based on visual evidence.
3. In each key event, find each distinct interaction. For each interaction, choose one representative moment at which the manipulation is observed, and locate the hand, the tool if one is used, and the target in that frame.
4. Answer the question based on the evidence.

# Rules
- Ground only observed events, including for hypothetical, counterfactual, and anticipation questions.
- Keep each interval focused on the relevant event while preserving the context needed to interpret it.
- Describe each event concisely using observable actions or state changes.
- List events chronologically with sequential IDs (E1, E2, ...). Use timestamps in seconds.
- In <grounding>, keep the event IDs and order of <evidence>. Number the interactions of each event I1, I2, ... in time order and write each distinct interaction once. Write an event with no interaction as an empty block.
- Write each interaction's moment in <t> as the timestamp of the temporal patch in which it is observed, between the event's start and end, in seconds with one decimal.
- Write a box for the hand, for the tool only if one is used, and for the target, each as integers [x_min, y_min, x_max, y_max] normalized to 0-1000 of the frame width and height from the top-left, as the entity appears at that moment.
- Give each entity a track ID that stays the same within an event, even if its role changes: H1, H2, ... for hands, U1, ... for tools, O1, ... for targets.
- Output only the specified structure.

# Output Format
<evidence>
  <event id="E1">
    <start>...</start>
    <end>...</end>
    <description>...</description>
  </event>
  ...
</evidence>
<grounding>
  <event id="E1">
    <interaction id="I1">
      <t>...</t>
      <box role="hand" track="H1">[x_min, y_min, x_max, y_max]</box>
      <box role="tool" track="U1">[x_min, y_min, x_max, y_max]</box>
      <box role="target" track="O1">[x_min, y_min, x_max, y_max]</box>
    </interaction>
  </event>
  <event id="E2"></event>
  ...
</grounding>
<answer>...</answer>"""

_EV = re.compile(r'<event id="(E\d+)">(.*?)</event>', re.S)
_INT = re.compile(r'<interaction id="(I\d+)">(.*?)</interaction>', re.S)
_T = re.compile(r'<t>\s*([0-9]+(?:\.[0-9]+)?)\s*</t>')
_BOX = re.compile(r'<box role="(hand|tool|target)"(?: track="([^"<>]*)")?>\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*</box>')


def parse_fulltrace(reply):
    """-> dict(evidence_text, grounding {event id: [dict(iid, t, boxes [(role, track, [x0,y0,x1,y1])])]}, answer,
    format_ok). Lenient: what is complete is returned."""
    ev = re.search(r'<evidence>.*?</evidence>', reply, re.S)
    gr = re.search(r'<grounding>(.*?)(?:</grounding>|$)', reply, re.S)
    an = re.search(r'<answer>(.*?)</answer>', reply, re.S)
    G = {}
    if gr:
        for m in _EV.finditer(gr.group(1)):
            items = []
            for i in _INT.finditer(m.group(2)):
                t = _T.search(i.group(2))
                boxes = [(b.group(1), b.group(2), [int(b.group(k)) for k in (3, 4, 5, 6)]) for b in _BOX.finditer(i.group(2))]
                items.append(dict(iid=i.group(1), t=float(t.group(1)) if t else None, boxes=boxes))
            G.setdefault(m.group(1), items)
    ok = bool(ev and gr and an and '</grounding>' in reply and '<relation' not in reply)
    return dict(evidence_text=ev.group(0) if ev else '', grounding=G, answer=an.group(1).strip() if an else None,
                format_ok=ok)


def parse_fulltrace_target(target, duration=None):
    """training-target check (data loader): evidence parses as temporal evidence, grounding events = evidence events in
    order, every <t> inside its event interval, boxes valid, an answer, no relations"""
    from .temporal_evidence import parse_temporal
    p = parse_fulltrace(target)
    err = None
    ev = parse_temporal(p['evidence_text'], duration if duration is not None else float('inf'))
    if not p['format_ok'] or not ev['format_ok']:
        err = 'format'
    else:
        bounds = {e: (s, t) for e, s, t, _ in ev['events']}
        if list(p['grounding']) != [e for e, _, _, _ in ev['events']]:
            err = 'grounding events differ from evidence events'
        for e, items in p['grounding'].items():
            for it in items:
                s, t = bounds.get(e, (None, None))
                if it['t'] is None or s is None or not (s - 1e-6 <= it['t'] <= t + 1e-6):
                    err = err or 'time outside event {} {}'.format(e, it['t'])
                roles = [r for r, _, _ in it['boxes']]
                if 'hand' not in roles or 'target' not in roles:
                    err = err or 'interaction without hand / target'
                for _, _, b in it['boxes']:
                    if not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000):
                        err = err or 'invalid box'
    return dict(format_ok=err is None, answer=p['answer'], evidence_null=False, evidence_valid=err is None,
                parse_error=err)
