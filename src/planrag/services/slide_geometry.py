"""OOXML group and shape transforms, using homogeneous column-vector matrices."""
import math
import numpy as np


def translate(x,y):
    return np.array([[1.,0.,x],[0.,1.,y],[0.,0.,1.]])


def scale(x,y):
    return np.diag([float(x),float(y),1.])


def rotate(angle):
    a=math.radians(angle)
    return np.array([[math.cos(a),-math.sin(a),0.],[math.sin(a),math.cos(a),0.],[0.,0.,1.]])


def shape_matrix(shape,parent):
    x,y,w,h=shape.left,shape.top,shape.width,shape.height
    xf=shape._element.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}xfrm")
    flipx=-1 if xf is not None and xf.get("flipH") in ("1","true") else 1
    flipy=-1 if xf is not None and xf.get("flipV") in ("1","true") else 1
    return parent@translate(x+w/2,y+h/2)@rotate(shape.rotation)@scale(flipx,flipy)@translate(-w/2,-h/2)@scale(w,h)


def group_matrix(shape,parent):
    xf=shape._element.grpSpPr.xfrm
    # shape_matrix maps the unit square to the group's displayed rectangle.
    return shape_matrix(shape,parent)@scale(1/max(1,xf.chExt.cx),1/max(1,xf.chExt.cy))@translate(-xf.chOff.x,-xf.chOff.y)


def rect(matrix,x0=0,y0=0,x1=1,y1=1):
    points=[matrix@np.array([x,y,1.]) for x in (x0,x1) for y in (y0,y1)]
    return min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)
