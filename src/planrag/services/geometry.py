"""Image-local coordinates to original resource coordinates."""
import math

from planrag.schemas.parsing import BoundingBox


def rotated_box(rect, width, height):
    if not isinstance(rect, list) or len(rect) != 5:
        raise ValueError("Invalid rotated rectangle")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in rect):
        raise ValueError("Non-finite rotated rectangle")
    cx, cy, w, h, angle = rect
    if w <= 0 or h <= 0 or not -90 <= angle <= 90:
        raise ValueError("Invalid rectangle extent or angle")
    radians = math.radians(angle)
    dx = (abs(w * math.cos(radians)) + abs(h * math.sin(radians))) / 2
    dy = (abs(w * math.sin(radians)) + abs(h * math.cos(radians))) / 2
    # A rotated box may extend beyond the image. Clip its enclosing rectangle.
    return BoundingBox(x0=max(0, cx-dx), y0=max(0, cy-dy), x1=min(width, cx+dx),
                       y1=min(height, cy+dy), space="pixel", canvas_width=width, canvas_height=height)


def map_box(box, affine, width, height, space="pixel"):
    a, b, c, d, e, f = affine
    points = [(a*x+c*y+e, b*x+d*y+f) for x in (box.x0, box.x1) for y in (box.y0, box.y1)]
    return BoundingBox(x0=max(0, min(x for x,y in points)), y0=max(0, min(y for x,y in points)),
        x1=min(width, max(x for x,y in points)), y1=min(height, max(y for x,y in points)),
        space=space, canvas_width=width, canvas_height=height)


def exif_to_original(orientation, width, height):
    return {1:(1,0,0,1,0,0), 2:(-1,0,0,1,width,0), 3:(-1,0,0,-1,width,height),
            4:(1,0,0,-1,0,height), 5:(0,1,1,0,0,0), 6:(0,-1,1,0,0,height),
            7:(0,-1,-1,0,width,height), 8:(0,1,-1,0,width,0)}.get(orientation, (1,0,0,1,0,0))
