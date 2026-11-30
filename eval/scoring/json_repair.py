"""Rule-based recovery of minor format errors in model JSON replies, applied identically to every model.
repair_parse(text) -> dict or None: (1) the first {...} parsed as is; (2) otherwise the longest prefix that ends after a complete element
('}' / ']' outside strings), with dangling commas removed and the open brackets closed in order; (3) answer_of(text) also takes a
'"answer": "..."' string by regex when the JSON cannot be parsed. Nothing is invented: content not in the reply stays missing."""
import json, re
ANS = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def repair_parse(text):
    t = text or ''; i = t.find('{')
    if i < 0: return None
    m = re.search(r'\{.*\}', t, re.S)
    if m:
        try: return json.loads(m.group(0))
        except Exception: pass
    s = t[i:]; stack = []; cuts = []; ins = esc = False
    for k, ch in enumerate(s):
        if ins:
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == '"': ins = False
            continue
        if ch == '"': ins = True
        elif ch in '{[': stack.append(ch)
        elif ch in '}]':
            if stack: stack.pop()
            cuts.append((k + 1, ''.join(stack)))
    for pos, st in reversed(cuts[-400:]):
        body = re.sub(r'[\s,]+$', '', s[:pos])
        try: return json.loads(body + ''.join('}' if c == '{' else ']' for c in reversed(st)))
        except Exception: continue
    return None


def answer_of(text):
    o = repair_parse(text)
    if isinstance(o, dict) and str(o.get('answer', '') or ''):
        return str(o['answer'])
    m = ANS.search(text or '')
    return json.loads('"' + m.group(1) + '"', strict=False) if m else ''   # strict=False: raw control chars (newline) inside the answer string
