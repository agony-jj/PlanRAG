"""Deterministic reading order and conservative educational grouping rules."""
import re

QUESTION = re.compile(r"^\s*(?:第\s*[0-9一二三四五六七八九十]+\s*题|\d{1,3}[.、．](?!\d))")
OPTION = re.compile(r"^\s*[A-HＡ-Ｈ][.、．)）]")
CONTINUED = re.compile(r"^\s*(?:\(?\s*continued\s*\)?|[（(]?续(?:上页|前页|题)?[）)]?)\s*[:：]?\s*", re.I)


def role(text):
    if QUESTION.match(text):
        return "question_stem"
    if OPTION.match(text):
        return "option"
    if re.match(r"^\s*(?:答案|参考答案|Answer)\s*[:：]",text,re.I):
        return "answer"
    if re.match(r"^\s*(?:解析|解答|Explanation)\s*[:：]",text,re.I):
        return "explanation"
    if re.match(r"^\s*(?:图\s*\d+|Fig(?:ure)?\.?\s*\d+)",text,re.I):
        return "figure_caption"
    return None


def rectangle(block):
    boxes = block.location.bounding_boxes
    if not boxes:
        return None
    return (min(b.x0 for b in boxes),min(b.y0 for b in boxes),max(b.x1 for b in boxes),max(b.y1 for b in boxes))


def reading_order(blocks, width):
    """Two-column bands separated by heading / wide blocks; otherwise y then x."""
    positioned = [b for b in blocks if rectangle(b)]
    unpositioned = [b for b in blocks if not rectangle(b)]
    spans = sorted([b for b in positioned if b.kind == "heading" or rectangle(b)[2]-rectangle(b)[0] > width*.72],
                   key=lambda b:(rectangle(b)[1],rectangle(b)[0]))
    remaining = [b for b in positioned if b not in spans]
    def band(items):
        xs = sorted(set(round(rectangle(b)[0],1) for b in items))
        candidates = [(r-l,l,r) for l,r in zip(xs,xs[1:]) if r-l > width*.2]
        if candidates:
            _,left,right = max(candidates)
            cut = (left+right)/2
            lhs = [b for b in items if rectangle(b)[0] <= left]
            rhs = [b for b in items if rectangle(b)[0] >= right]
            if len(lhs)>=2 and len(rhs)>=2 and len(lhs)+len(rhs)==len(items) and max(rectangle(b)[2] for b in lhs)<right:
                return sorted(lhs,key=lambda b:(rectangle(b)[1],rectangle(b)[0]))+sorted(rhs,key=lambda b:(rectangle(b)[1],rectangle(b)[0]))
        return sorted(items,key=lambda b:(rectangle(b)[1],rectangle(b)[0]))
    ordered=[]
    for span in spans:
        before=[b for b in remaining if rectangle(b)[1]<rectangle(span)[1]]
        ordered.extend(band(before))
        remaining=[b for b in remaining if b not in before]
        ordered.append(span)
    return ordered+band(remaining)+unpositioned


def duplicate_ocr(candidate, native):
    normalize=lambda t:re.sub(r"\s+","",t).casefold()
    text=normalize(candidate.content.text)
    rect=rectangle(candidate)
    if not text or rect is None:
        return False
    for block in native:
        other=rectangle(block)
        if other is None or text != normalize(block.content.text):
            continue
        intersection=max(0,min(rect[2],other[2])-max(rect[0],other[0]))*max(0,min(rect[3],other[3])-max(rect[1],other[1]))
        area=min((rect[2]-rect[0])*(rect[3]-rect[1]),(other[2]-other[0])*(other[3]-other[1]))
        if area>0 and intersection/area>=.5:
            return True
    return False
