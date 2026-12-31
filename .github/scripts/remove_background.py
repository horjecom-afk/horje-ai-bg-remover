import hashlib
import json
ENGINE = "HORJE-CORE-1"
import io
import os
import sys
import subprocess
import tempfile
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/horje-yolo")

import time
import urllib.error
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageOps, PngImagePlugin
MAX_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 2048
OUT = Path("output/horje-result.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

MODEL_MAP = {
    "birefnet-general": "birefnet-general",
    "birefnet-portrait": "birefnet-portrait",
    "birefnet-general-lite": "birefnet-general-lite",
}
REFINEMENTS = {"fine", "balanced", "off"}

SUPPORT = {13, 56, 57, 59, 60}


def download_input(url):
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS image URL.")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HORJE-AI/4"})
            with urllib.request.urlopen(req, timeout=35) as response:
                data = response.read(MAX_BYTES + 1)
            if not data or len(data) > MAX_BYTES:
                raise ValueError("Empty image or over 30 MB.")
            return data
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2 or getattr(exc, "code", 500) in (400,401,403,404):
                raise RuntimeError("Could not fetch signed image") from None
            time.sleep(2 ** attempt)


def prepare_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds 50 megapixels.")
        if getattr(im,"is_animated",False):
            print("Animated input: extracting the first frame as a still PNG")
            im.seek(0)
        original = ImageOps.exif_transpose(im).convert("RGBA")
    small = original.copy()
    small.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    image = Image.new("RGB", small.size, "white")
    image.paste(small, mask=small.getchannel("A"))
    return image, original


def predict(image, name):
    from rembg import remove, new_session
    session = new_session(name, providers=["CPUExecutionProvider"])
    mask = remove(image, session=session, only_mask=True, post_process_mask=False)
    return np.asarray(mask.convert("L").resize(image.size), dtype=np.float32) / 255


def detect(image):
    from ultralytics import YOLO
    result = YOLO("yolov8s-seg.pt").predict(
        source=image, imgsz=1024, conf=.24, iou=.55, device="cpu",
        verbose=False, retina_masks=True, max_det=32)[0]
    if result.masks is None:
        return []
    return [(int(c), float(q), m.cpu().numpy() > .5)
            for c, q, m in zip(result.boxes.cls, result.boxes.conf, result.masks.data)]


def legacy_select(items, shape):
    h, w = shape
    candidates = [(c,q,m,int(m.sum())) for c,q,m in items if m.shape == shape]
    people = [v for v in candidates if v[0] == 0 and v[1] >= .29 and v[3] >= h*w*.001]
    chosen = []
    animals = False
    if people:
        largest = max(v[3] for v in people)
        for _, q, mask, size in people:
            rows = np.flatnonzero(mask.any(axis=1))
            # Suppress small cropped bystanders above a much larger group.
            if size < largest*.12 and rows[-1] < .22*h and rows[0] < .06*h:
                continue
            if size >= largest*.025 or q >= .77:
                chosen.append(mask)
    else:
        objects = [v for v in candidates if v[0] not in SUPPORT and v[1] >= .32 and v[3] >= h*w*.001]
        if objects:
            largest = max(v[3] for v in objects)
            pets = [v for v in objects if 14 <= v[0] <= 23 and v[3] >= largest*.25]
            animals = bool(pets)
            if animals:
                chosen = [v[2] for v in objects if 14<=v[0]<=23 and v[3]>=largest*.04]
            else:
                chosen = [v[2] for v in objects if v[3] >= largest*.12]
    subject = np.logical_or.reduce(chosen) if chosen else None
    support = np.zeros(shape, bool)
    for c,q,m,size in candidates:
        if c in SUPPORT:
            support |= m
    if subject is None:
        return None, support, "general"
    print("Selected instances:", len(chosen))
    return subject, support, "people" if people else ("animals" if animals else "objects")


def clean(alpha, people, refinement):
    # Label opaque regions and preserve feathering around retained regions.
    labels, count = nd.label(alpha > .12, np.ones((3,3)))
    if not count:
        return alpha
    sizes = np.bincount(labels.ravel())
    largest = sizes[1:].max()
    keep = sizes >= min(largest, max(3, largest*(.001 if people else .000025)))
    keep[0] = False
    if people:
        h = alpha.shape[0]
        for i, bounds in enumerate(nd.find_objects(labels), 1):
            if bounds[0].stop < .22*h and sizes[i] < largest*.03 and bounds[0].start < .06*h:
                keep[i] = False
    out = alpha * nd.binary_dilation(keep[labels], iterations=2)
    if refinement != "off":
        # Smooth only the transition, retaining partially transparent hair.
        out = nd.gaussian_filter(out, .55 if refinement == "fine" else .75)
    out[out < .022] = 0
    out[out > .985] = 1
    return out


def combine(base, subject, support, mode, refinement, portrait=None):
    if subject is None:
        # An unrecognised product may be sitting on a recognised table.
        # Keep furniture itself if it is the only salient object.
        if support is not None and support.any():
            visible = base > .55
            other = visible & ~nd.binary_dilation(support, iterations=3)
            if other.sum() > .35 * visible.sum() and visible[support].sum() > .04 * visible.sum():
                base = base * ~support
        return clean(base, False, refinement)
    radius = max(1, round(max(base.shape)/512))
    if refinement == "fine":
        radius *= 2
    elif refinement == "off":
        radius = 1
    core = nd.binary_erosion(subject, iterations=radius, border_value=1)
    allow = nd.binary_dilation(subject, iterations=radius)
    allow &= ~support | core
    if portrait is not None:
        # Independent portrait evidence can recover people missed by saliency.
        # Reduce uncertain outer pixels without forcing opaque interiors.
        base = np.maximum(portrait, base*np.where(core, .96, .38)).astype(np.float32)
        allow |= (portrait > .65) & ~support & nd.binary_dilation(subject, iterations=radius*3)
    mask = base * nd.gaussian_filter(allow.astype(np.float32), .8)
    if not (mask > .12).any():
        if mode == "objects":
            return clean(base, False, refinement)
        raise ValueError("No overlapping person pixels in segmentation masks.")
    return clean(mask, mode == "people", refinement)


def refine_people(image, alpha, refinement, support=None):
    """Reclassify uncertain edges using nearby foreground/background samples."""
    from scipy.spatial import cKDTree
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    size = max(alpha.shape)
    unit = max(.35, size / 1024)
    strong = alpha > .68
    if min(alpha.shape) < 48 or not strong.any() or strong.all():
        return alpha
    inside = nd.distance_transform_edt(strong)
    outside = nd.distance_transform_edt(~strong)
    # Close only to identify narrow missing sections. Never paint a closing
    # directly into the output because real gaps must remain transparent.
    span = 2 * round(32*unit) + 1
    bridge = nd.minimum_filter(nd.maximum_filter(strong, span), span)
    repair = ~strong & (outside < 31*unit)
    # Furniture can overlap a real silhouette. Require stronger evidence there.
    fg = (inside > 13*unit) & (inside < 50*unit)
    bg = (outside > 32*unit) & (outside < 60*unit)

    if fg.sum() < 30 or bg.sum() < 30:
        return alpha
    band = ((alpha > .005) & (inside <= 14*unit)) | repair
    if not band.any():
        return alpha

    def features(mask):
        y,x = np.nonzero(mask)
        colors = rgb[y,x]
        # Chroma improves separation of coloured backgrounds in shadow.
        chroma = colors - colors.mean(axis=1,keepdims=True)
        return np.column_stack((colors + .55*chroma, y*.73/unit,x*.73/unit))

    samples = features(band)
    def nearest(mask):
        tree = cKDTree(features(mask)[::max(1,round(unit*9))])
        return tree.query(samples, k=1, eps=.08)[0]
    f, b = nearest(fg), nearest(bg)
    # Check for repeated background colours in the outer band.
    common = cKDTree(features(bg)[::7,:3]).query(samples[:,:3],eps=.1)[0]
    near = nearest((alpha>.87) & (inside > 2*unit) & (inside < 32*unit))
    old = alpha[band]
    new = old.copy()
    # Only suppress a pixel when the estimated background wins clearly.
    remove = np.clip((f - 1.35*b - 7)/14,0,1) * np.clip((60-b)/25,0,1)
    # Compare against an extended set of nearby person samples before removal.
    remove *= np.clip((near-12)/10,0,1) + (common < 10)
    remove = np.maximum(remove, np.clip((f-2*common-30)/20,0,1) * (common<12) * (b<54))
    remove = np.minimum(remove,1)
    new *= 1-remove
    f = near
    recover = np.clip((b - 1.25*f - 12)/16,0,1) * np.clip((48-f)/20,0,1)
    recover *= np.clip((common-8)/12,0,1)
    new = np.maximum(new, recover * repair[band])
    # Background colours repeated over a large surface may also show up in
    # tight gaps, where no local background seed was available.
    palette = features((outside > 5*unit) & (outside < 80*unit))[::6,:3]
    def frequency(colors):
        # Count support for each colour cell, including adjacent shades.
        ix = np.clip(np.floor((colors+128)/16).astype(int),0,31)
        return tuple(ix.T)
    hist = np.zeros((32,32,32))
    np.add.at(hist, frequency(palette), 1)
    counts = nd.uniform_filter(hist,3,mode="constant")[frequency(samples[:,:3])]*27
    repeated = (counts > len(palette)*.009) & (np.ptp(samples[:,:3],axis=1)>64)
    distant = nearest((inside>27*unit) & (inside<48*unit)) if inside.max()>28*unit else near
    # Restore compact breaks with foreground evidence from opposing sides.
    # Similar dark hair and fabric frequently have low global colour contrast.
    reach = round(48*unit)
    above = nd.maximum_filter1d(strong, 2*reach+1, axis=0, origin=reach,mode='constant')
    below = nd.maximum_filter1d(strong, 2*reach+1, axis=0, origin=-reach,mode='constant')
    left = nd.maximum_filter1d(strong, 2*reach+1, axis=1, origin=reach,mode='constant')
    right = nd.maximum_filter1d(strong, 2*reach+1, axis=1, origin=-reach,mode='constant')
    enclosed = ((above & below) | (left & right))[band]
    close = repair[band] & (enclosed | (bridge[band] & (b>30))) & (near < 28) & (b > near*.8)
    # Let matching fabric continue a short way past the end of a gap.
    anchor = np.zeros_like(strong)
    anchor[band] = close & enclosed & (outside[band] > 9*unit)
    continuation = nd.maximum_filter(anchor, 2*round(unit*20)+1)[band]
    close |= continuation & (near < 33) & (b > near*.72)
    new[close] = 1
    if support is not None:
        new[support[band] & ~close & (old < .5)] = 0
    new[repeated & (distant > 71)] = 0
    result = alpha.copy()
    result[band] = new
    tight = nd.minimum_filter(nd.maximum_filter(result,5),5)
    result = np.maximum(result, tight * repair)
    # Fill very small internal pinholes only.
    filled = nd.binary_fill_holes(result > .75)
    holes, n = nd.label(filled & (result <= .75))
    if n:
        counts = np.bincount(holes.ravel())
        result[(holes>0) & (counts[holes] <= 85*unit*unit)] = 1
    return clean(result, True, refinement)


def trim_edge_support(rgb, mask, spill, unit):
    """Look for an attached rigid support extending to the bottom of the frame.
    Work in both directions. Require a shelf, background above it and a
    continuous colour seam separating the extension from the main subject.
    """
    h,w = mask.shape
    step = max(3, round(6*unit))
    if min(h,w) < 12*step:
        return
    solid = mask > .55
    start = np.where(solid.any(1), solid.argmax(1), w)
    for y in range(h-1, max(2*step,int(h*.76)), -1):
        if h-y < 3*step:
            continue
        x = int(np.median(start[y-2*step:y-step]))
        outer = int(np.median(start[y:y+step]))
        width = x-outer
        if not 5*step <= width <= .17*w or x+3*step >= w:
            continue
        if start[y] > outer+step or np.ptp(start[y-2*step:y-step]) > step:
            continue
        if np.mean(spill[y-3*step:y-step,outer:x]) < .56:
            continue
        if np.mean(solid[y:y+2*step,outer+step:x]) < .76:
            continue
        if np.any(start[y:] > x+step) or np.mean(solid[y:,x+2*step]) < .94:
            continue
        # Find a smooth, nearly vertical boundary with dynamic programming.
        radius = min(3*step,width//3)
        cols = np.arange(x-radius,x+radius+1)
        block = rgb[y:,cols,:]
        if np.mean(np.ptp(rgb[y+step:,outer+step:x],axis=2) < 46) < .65:
            continue
        edge = np.linalg.norm(nd.gaussian_filter1d(block, max(.8,unit),
                              axis=1,order=1),axis=2)
        edge = np.minimum(edge,55)
        cost = -3.0*np.abs(cols-x)
        paths = []
        for row in edge:
            padded = np.pad(cost,1,constant_values=-np.inf)
            options = np.stack([padded[:-2]-4,padded[1:-1],padded[2:]-4])
            paths.append(options.argmax(0)-1)
            cost = options.max(0)+row-.35*np.abs(cols-x)
        p = int(cost.argmax())
        seam = []
        for delta in paths[::-1]:
            seam.append(p)
            p += delta[p]
        seam = np.asarray(seam[::-1])
        if np.mean(edge[np.arange(h-y),seam] > 11) < .62:
            continue
        boundary = cols[seam]
        if np.any(boundary <= start[y:]) or np.mean(boundary-start[y:]) < 2*step:
            continue
        cutoff = np.r_[np.full(step,boundary[0]),boundary]
        fade = np.clip((np.arange(x+radius+1)[None,:]-cutoff[:,None])/max(1,unit)+.5,0,1)
        mask[y-step:,:x+radius+1] *= fade
        print("Trimmed attached edge support")
        break


def finish_people(image, alpha):
    """Estimate dominant background hues from the photo, including shadow tones."""
    rgb = np.asarray(image, dtype=np.float32)
    unit = max(.35,max(alpha.shape)/1024)
    solid = alpha > .5
    if min(alpha.shape)<64 or solid.all() or not solid.any():
        return alpha
    inside = nd.distance_transform_edt(solid)
    outside = nd.distance_transform_edt(~solid)
    r,g,b = rgb.transpose(2,0,1)
    hue = np.floor(np.arctan2(1.73205*(g-b),2*r-g-b)*36/np.pi).astype(int)%72
    saturation = np.ptp(rgb,axis=2)
    def histogram(zone):
        hist = np.bincount(hue[zone & (saturation>58)],minlength=72)
        return nd.uniform_filter1d(hist.astype(float),5,mode="wrap")*5/max(1,zone.sum())
    bg = histogram((outside>4*unit)&(outside<95*unit))
    fg = histogram(inside>20*unit)
    # Suppress common background tones only where they are rare inside people.
    dominant = (bg>.035)&(bg>fg*6+.015)
    spill = dominant[hue] & (saturation>34)
    mask = alpha.copy()
    for direction in (1,-1):
        trim_edge_support(rgb[:,::direction],mask[:,::direction],spill[:,::direction],unit)
    # Only remove connected spill that reaches the existing contour.
    # Bright fabric can lie close to the background hue. Require stronger
    # palette evidence for vivid pixels than for dark shadow colours.
    vivid = (saturation > 130) & (rgb.max(axis=2)>215)
    reliable = nd.minimum_filter1d(dominant,3,mode="wrap")
    candidate = spill & (inside<22*unit) & (~vivid | reliable[hue])
    leak = nd.binary_propagation(candidate & (inside==0),mask=candidate)
    mask[leak] = 0
    changes = nd.maximum_filter(mask<alpha,3)
    soft = nd.gaussian_filter(mask,max(.55,.65*unit))
    mask[changes] = np.minimum(alpha[changes],soft[changes])
    # Fade low-opacity haze well outside the opaque silhouette.
    weak = np.clip((.52-mask)/.22,0,1)
    mask *= 1-weak*np.clip((outside/unit-2)/5,0,1)
    mask[mask<.035] = 0
    return mask if mask.sum()>.93*alpha.sum() else alpha


def object_alpha(base, subject, support, refinement):
    """Retain connected fine details beyond coarse detector outlines."""
    size = max(base.shape)
    radius = max(1,round(size/300))
    if subject is None:
        # A table, bed or chair may itself be the product.
        return combine(base, None, support, "general", refinement)
    overlap = (base>.45) & subject
    salient = base>.45
    if overlap.sum() < .06*salient.sum() and subject.sum()<.025*subject.size:
        # A tiny recognised accessory must not hide an unlabelled product.
        return combine(base, None, support, "general", refinement)
    if not overlap.any():
        return clean(base,False,refinement)
    allowed = ~support | subject
    labels, count = nd.label((base>.12) & allowed,np.ones((3,3)))
    hits = np.bincount(labels[overlap], minlength=count+1)
    area = np.bincount(labels.ravel(), minlength=count+1)
    keep = (hits>0) & (hits>=area*.18)
    keep[0] = False
    extended = keep[labels] | subject
    zone = nd.binary_dilation(extended,iterations=radius) & allowed
    edge = nd.gaussian_filter(zone.astype(np.float32),.7)
    return clean(base*edge,False,refinement)


def edge_color(image, alpha):
    """Reduce colour spill only in partially covered transition pixels."""
    arr = np.asarray(image.convert("RGB"),dtype=np.float32)
    core = (alpha>.97).astype(np.float32)
    empty = (alpha<.03).astype(np.float32)
    sigma = max(1.,max(alpha.shape)/550)
    fc = nd.gaussian_filter(core,sigma)
    bc = nd.gaussian_filter(empty,sigma)
    edge = (alpha>.03)&(alpha<.95)&(fc>.13)&(bc>.13)
    if not edge.any():
        return image
    def colours(mask,weight):
        return np.stack([nd.gaussian_filter(mask*arr[:,:,i],sigma)[edge]
                         for i in range(3)],axis=1)/weight[edge,None]
    front,back = colours(core,fc),colours(empty,bc)
    delta = back-front
    norm = np.sum(delta*delta,axis=1)
    part = np.sum((arr[edge]-front)*delta,axis=1)/(norm+1)
    # Only correct pixels consistent with local foreground/background mixing.
    residual = np.linalg.norm(arr[edge]-front-part[:,None]*delta,axis=1)
    amount = np.minimum(np.clip(part,0,.6),1-alpha[edge])
    amount *= np.clip(1-residual/35,0,1)*(norm>1600)
    result = arr.copy()
    result[edge] -= amount[:,None]*delta*.75
    return Image.fromarray(np.uint8(np.clip(np.rint(result),0,255)))


def clear_residue(image, alpha):
    """Trim repeated, flat, low-chroma background patches on a person mask."""
    scale = max(alpha.shape)/2048
    if scale < .12 or not np.any(alpha>.8):
        return alpha
    distance = nd.distance_transform_edt(alpha>.45)
    yy,xx = np.nonzero(alpha>.1)
    depth = distance[yy,xx]/scale
    edge = (depth>1)&(depth<=9)
    core = depth>48
    if min(edge.sum(),core.sum())<150:
        return alpha
    pix = np.asarray(image)[yy,xx,:3].astype(np.float32)
    r,g,b = pix.T
    light = (r+2*g+b)*.25
    # Large colour differences across a narrow edge often indicate a
    # separate accessory. Preserve independent foreground pieces.
    components,_ = nd.label(alpha>.3, np.ones((3,3)))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    main = sizes.argmax()
    component = components[yy,xx]
    dominant = component==main
    if sizes[main]<.67*len(yy):
        return alpha
    edge &= dominant
    core &= dominant
    if min(edge.sum(),core.sum())<150:
        return alpha
    # Compare chroma across brightness levels to include shadows.
    idx = tuple(np.clip(np.floor((channel+128)/8),0,31).astype(int)
                for channel in (light-128,r-g,g-b))
    def distribution(region):
        hist = np.zeros((32,32,32))
        np.add.at(hist,tuple(k[region] for k in idx),1)
        return nd.uniform_filter(hist,(5,3,3),mode='constant')*45/region.sum()
    outer,inner = distribution(edge),distribution(core)
    score = outer[idx]
    rare = score > 10*inner[idx]+.015
    grey = (np.ptp(pix,axis=1)<48)&(light>55)&(light<208)
    seed = rare & grey & edge & (score>.04)
    if seed.sum()<edge.sum()*.04:
        return alpha
    # Avoid acting on a single small accessory.
    zones = np.unique((yy[seed]//max(1,round(180*scale)))*32+xx[seed]//max(1,round(180*scale)))
    if zones.size<4:
        return alpha
    ok = dominant & grey & (depth<56) & (score>4*inner[idx]+.005)
    candidate = np.zeros(alpha.shape,bool)
    candidate[yy,xx] = ok
    seeds = np.zeros_like(candidate)
    seeds[yy,xx] = seed
    regions = nd.binary_propagation(seeds,mask=candidate)
    labels,n = nd.label(regions)
    areas = np.bincount(labels.ravel())
    retain = areas > max(5,round(50*scale*scale))
    retain[0] = False
    regions = retain[labels]
    if regions.sum()>.09*len(yy) or not regions.any():
        return alpha
    fade = nd.gaussian_filter(regions.astype(np.float32),max(.48,.65*scale))
    result = alpha * np.clip(1.06-1.25*fade,0,1)
    # Remove specks split off during cleanup, leaving the original
    # detached elements untouched. Keep a feather around retained hair.
    pieces,_ = nd.label(result>.3,np.ones((3,3)))
    counts = np.bincount(pieces.ravel())
    small = (counts[pieces]<max(8,350*scale**2)) & (pieces>0)
    around = nd.maximum_filter(regions,2*max(1,round(6*scale))+1)
    broken = np.unique(pieces[small & around & (components==main)])
    discard = np.isin(pieces,broken)
    safe = nd.maximum_filter((pieces>0)&~discard,3)
    result[nd.maximum_filter(discard,5)&~safe] = 0
    result[(components!=main)&(components>0)] = alpha[(components!=main)&(components>0)]
    result[around & ~safe & (result<=.3)] = 0
    return result


def retain_detail(alpha, base, portrait, support):
    """Revisit narrow breaks only when the source model supports a link."""
    scale=max(alpha.shape)/2048
    labels, count=nd.label(alpha>.25,np.ones((3,3)))
    if count<2:
        return alpha
    sizes=np.bincount(labels.ravel())
    sizes[0]=0
    main=sizes.argmax()
    tiny=max(3,round(16*scale**2))
    # Remove isolated specks but preserve fine strands near a larger component.
    small=(labels>0)&(sizes[labels]<=tiny)
    nearby=nd.maximum_filter(sizes[labels]>tiny,5)
    result=alpha.copy()
    result[nd.maximum_filter(small,3)&~nearby]=0
    candidates=np.flatnonzero((sizes>max(tiny, sizes[main]*.001)) & (sizes<sizes[main]*.18))
    if base is None or not candidates.size:
        return result
    radius=max(3,round(scale*26))
    primary=labels==main
    dist=nd.distance_transform_edt(~primary)
    evidence=base if portrait is None else np.maximum(base,portrait)
    for part in sorted(candidates,key=lambda i:-sizes[i])[:8]:
        secondary=labels==part
        gap=dist[secondary].min()
        if gap>radius:
            continue
        other=nd.distance_transform_edt(~secondary)
        corridor=(dist+other <= gap+max(2,scale*6)) & ~support
        # A complete high-confidence path must join both ends. Never draw
        # a connection across a blank region or guess a missing stem.
        path=corridor & ((evidence>.72)|primary|secondary)
        connected=nd.binary_propagation(path & secondary,mask=path,structure=np.ones((3,3)))
        if (connected & primary).any():
            blend=nd.gaussian_filter(connected.astype(np.float32),.55)
            result=np.maximum(result,blend*evidence)
    return result


def finish_edges(original, mask):
    """Suppress fringe colour at native size without eroding thin silhouettes."""
    unit = np.clip(max(original.size)/1300, .75, 4.)
    radius = max(2,round(4*unit))
    pad = radius*4+3
    w,h = original.size
    output = original.copy()
    matte = mask.copy()
    for y in range(0,h,640):
        for x in range(0,w,640):
            rect = (max(0,x-pad),max(0,y-pad),min(w,x+640+pad),min(h,y+640+pad))
            mat = np.asarray(mask.crop(rect),dtype=np.float32)/255
            solid = mat>.88
            if solid.all() or not solid.any():
                continue
            inside = nd.distance_transform_edt(solid)
            core = inside>radius
            if not core.any():
                continue
            dist,nearest = nd.distance_transform_edt(~core,return_indices=True)
            rim = (mat>.02)&(dist>0)&(dist<=radius*2.4)
            if not rim.any():
                continue
            pix = np.array(original.crop(rect))
            colors = pix[:,:,:3].astype(np.float32)
            edge = colors[rim]
            inner = colors[nearest[0][rim],nearest[1][rim]]
            # Chromatic deviations are measured relative to nearby opaque
            # material. Preserve brightness and texture, particularly in hair.
            delta = edge-inner
            chroma = delta-delta.mean(axis=1,keepdims=True)
            strength = np.linalg.norm(chroma,axis=1)
            r,g,b = edge.T
            green = (g-r) + .42*(r-b)
            excess = chroma[:,1]-chroma[:,2]*.5
            neutralize = np.clip((strength-7)/22,0,1)*np.clip((excess-2)/10,0,1)
            neutralize *= np.clip((green+6)/14,0,1)
            weight = np.clip((dist[rim]-.4)/(radius*.72),0,1)
            correction = weight * neutralize
            rgb = edge - correction[:,None]*(chroma+.65*delta.mean(axis=1,keepdims=True))
            pix[rim,:3] = np.uint8(np.clip(np.rint(rgb),0,255))
            # Light feathering on hard steps only. No inward expansion.
            light = nd.gaussian_filter(mat,max(.5,unit*.48))
            mat[rim] = np.minimum(mat[rim],light[rim]+.05)
            mat[rim] *= 1-.28*correction
            local=(x-rect[0],y-rect[1],min(x+640,w)-rect[0],min(y+640,h)-rect[1])
            output.paste(Image.fromarray(pix).crop(local),(x,y))
            matte.paste(Image.fromarray(np.uint8(np.rint(mat*255))).crop(local),(x,y))
    return output,matte


# The detector is advisory. Category-independent foreground masks are always
# available to the router, including for products outside any COCO class.
def valid_mask(mask, shape):
    if mask is None or mask.shape != shape or not np.isfinite(mask).all():
        return False
    return bool(np.count_nonzero(mask > .12) >= max(3, int(mask.size*.000005))
                and mask.max() > .25 and mask.min() >= 0 and mask.max() <= 1)


def mask_quality(a):
    """A modest heuristic for rejecting degenerate masks, not a confidence score."""
    foreground = a > .45
    area=float(foreground.mean())
    uncertain=float(((a>.12)&(a<.8)).mean())
    extremes = min(1.,area/.003) * min(1.,(1-area)/.02)
    return extremes - .25*uncertain


def foreground_agreement(a,b):
    a,b=a>.45,b>.45
    return float((a&b).sum())/max(1,int((a|b).sum()))


def merge_opinions(first, second):
    if second is None:
        return first
    if mask_quality(first)<.35 and mask_quality(second)>.6:
        return second
    if foreground_agreement(first,second)<.65:
        # Disagreement is not proof that either image is wrong. Keep the
        # general model's complete silhouette rather than erasing it.
        return first
    # Blend uncertain edges only; keep confident material intact.
    edge = ((first>.025)&(first<.97))|((second>.025)&(second<.97))
    return np.where(edge,first*.74+second*.26,first).astype(np.float32)


def classify(base, items):
    shape=base.shape
    salient=base>.42
    weighted=np.maximum(base-.25,0)
    total=max(float(weighted.sum()),1)
    candidates=[]
    for c,q,m in items:
        if m.shape!=shape or q<.28:
            continue
        area=int(m.sum())
        if area<max(8,shape[0]*shape[1]*.00045):
            continue
        focus=float(weighted[m].sum())
        confidence=focus/max(area,.001)
        if confidence<.20:
            continue
        candidates.append((c,q,m,area,focus))
    zero=np.zeros(shape,bool)
    if not candidates:
        return None,zero,"general"
    people=[v for v in candidates if v[0]==0]
    animals=[v for v in candidates if 14<=v[0]<=23]
    objects=[v for v in candidates if v[0]!=0]
    support=zero.copy()
    for c,q,m,area,focus in candidates:
        if c in SUPPORT:
            support |= m

    def union(values):
        return np.logical_or.reduce([v[2] for v in values]) if values else zero.copy()
    persons=union(people)
    animal=union(animals)
    person_share=float(weighted[persons].sum())/total
    animal_share=float(weighted[animal].sum())/total
    obj_share=float(weighted[union(objects)].sum())/total

    # A large face on the surface of an independently salient rectangular
    # object can still have high detector confidence. If the person is
    # surrounded on every side by the object, retain the full object.
    printed=False
    if persons.any() and salient.any():
        sy,sx=np.where(salient)
        py,px=np.where(persons)
        boxarea=(sy.max()-sy.min()+1)*(sx.max()-sx.min()+1)
        margin=max(2,round(max(shape)/125))
        inset=(py.min()>sy.min()+margin and py.max()<sy.max()-margin and
               px.min()>sx.min()+margin and px.max()<sx.max()-margin)
        printed=bool(inset and salient.sum()/boxarea>.82 and person_share<.83)
    # Reject detections of people that explain only a small part of a product,
    # screen, poster or other salient foreground. Strong competing objects
    # can also override a printed human detection.
    if not printed and people and person_share>=.43 and (person_share>=obj_share*.90 or person_share>=.64):
        selected,_,mode=legacy_select([(c,q,m) for c,q,m,_,_ in people],shape)
        if mode=="people" and selected is not None:
            return selected,support,"people"
    if animals and animal_share>=.40 and animal_share>=person_share:
        return animal,support & ~animal,"animals"
    # Furniture and unrecognised objects are legal foreground subjects.
    # Never crop a product to a subset of its recognised parts.
    if objects and obj_share>=.5:
        goods=union([v for v in objects if v[0] not in SUPPORT])
        good_share=float(weighted[goods].sum())/total
        support_share=float(weighted[support & ~goods].sum())/total
        if good_share>=.48 and good_share>support_share*1.25:
            return goods,support & ~goods,"objects"
        return union(objects),zero,"objects"
    return None,support,"general"


def guarded_people(image,base,subject,support,refinement,portrait):
    # Start from the tested person pipeline only when the semantic decision
    # is convincing. If it loses too much of the selected people, use general.
    alpha=combine(base,subject,support,"people",refinement,portrait)
    protected=nd.binary_erosion(subject,iterations=max(1,round(max(base.shape)/512))) & (base>.75)
    if protected.any() and (alpha[protected]>.3).mean()<.94:
        return base,"general-safety"
    initial=alpha.copy()
    try:
        enhanced=refine_people(image,alpha,refinement,support)
        ratio=float(enhanced.sum())/max(1,float(alpha.sum()))
        if .8<ratio<1.2:
            alpha=enhanced
        alpha=finish_people(image,alpha)
        alpha=clear_residue(image,alpha)
        if refinement!="off":
            alpha=retain_detail(alpha,base,portrait,support)
        # In the confident interior, keep source-supported person detail.
        # Newly recovered material must remain near the detector silhouette.
        # This bounds accidental growth into similarly coloured backgrounds.
        distance=nd.distance_transform_edt(~subject)
        reach=max(3,round(max(base.shape)/128))
        far=distance>reach
        alpha[far]=np.minimum(alpha[far],initial[far])
        interior=nd.binary_erosion(subject,iterations=max(2,round(max(base.shape)/200))) & (base>.72)
        alpha[interior]=np.maximum(alpha[interior],initial[interior])
        if not valid_mask(alpha,base.shape) or alpha.sum()<initial.sum()*.78:
            return initial,"conservative"
        if protected.any() and (alpha[protected]>.3).mean()<.93:
            return initial,"conservative"
        return alpha,"people"
    except Exception as exc:
        print("Optional person refinement skipped:",type(exc).__name__,flush=True)
        return initial,"conservative"


def general_cleanup(base,subject,support,mode,refinement):
    # Preserve the category-independent mask, including transparent objects,
    # multi-part products and accessories. Remove support only with strong
    # instance AND independent saliency evidence.
    a=base.copy()
    if mode=="animals" and subject is not None:
        try:
            a=object_alpha(base,subject,support,refinement)
            if not valid_mask(a,base.shape) or a.sum()<base.sum()*.65:
                a=base.copy()
        except Exception:
            a=base.copy()
    if mode=="objects" and subject is not None and support.any():
        expanded=nd.binary_dilation(subject,iterations=max(2,round(max(base.shape)/250)))
        unwanted=support&~expanded
        if a[unwanted].sum()<a.sum()*.38:
            a*=1-nd.gaussian_filter(unwanted.astype(np.float32),.7)
    # Remove truly isolated noise, with a tiny size relative to foreground.
    label,n=nd.label(a>.1,np.ones((3,3)))
    if n:
        counts=np.bincount(label.ravel())
        counts[0]=0
        rare=(label>0)&(counts[label]<=max(2,round(counts.max()*.000015)))
        allowed=nd.maximum_filter((label>0)&~rare,3)
        a[nd.maximum_filter(rare,3)&~allowed]=0
    a[a<.005]=0
    return a


class IsolatedModels:
    """Each inference owns its memory. A failed/terminated worker is recoverable."""
    def __init__(self,image):
        self.temp=tempfile.TemporaryDirectory(prefix="horje-")
        self.root=Path(self.temp.name)
        self.src=self.root/"input.png"
        image.save(self.src)
    def __enter__(self): return self
    def __exit__(self,*args): self.temp.cleanup()
    def run(self,kind,name,timeout):
        dst=self.root/("mask.png" if kind=="mask" else "instances.npz")
        dst.unlink(missing_ok=True)
        print("Starting",kind,name,flush=True)
        try:
            python=os.environ.get("HORJE_DETECTOR_PYTHON",sys.executable) if kind=="detect" else sys.executable
            subprocess.run([python,str(Path(__file__).resolve()),
                            "--worker",kind,name,str(self.src),str(dst)],
                           timeout=timeout,check=True)
            if kind=="mask":
                with Image.open(dst) as im:
                    return np.asarray(im.convert("L"),dtype=np.float32)/255
            with np.load(dst,allow_pickle=False) as data:
                return [(int(c),float(q),m.astype(bool)) for c,q,m in zip(data["classes"],data["scores"],data["masks"])]
        except (subprocess.SubprocessError,OSError,ValueError,KeyError) as exc:
            print("Optional or failed inference",kind,name,type(exc).__name__,flush=True)
            return None


def worker(kind,name,source,dest):
    with Image.open(source) as f:
        im=f.convert("RGB")
    if kind=="mask":
        a=predict(im,name)
        if not valid_mask(a,(im.height,im.width)):
            raise ValueError("Model produced no usable foreground")
        Image.fromarray(np.uint8(np.rint(a*255))).save(dest)
    else:
        items=detect(im)
        if items:
            np.savez_compressed(dest,classes=[c for c,q,m in items],scores=[q for c,q,m in items],masks=[m for c,q,m in items])
        else:
            np.savez_compressed(dest,classes=[],scores=[],masks=[])


def extract(image,source_alpha,model_name,refinement,models,reference=None):
    shape=(image.height,image.width)
    original_mask=np.asarray(source_alpha.resize(image.size,Image.Resampling.LANCZOS),dtype=np.float32)/255
    semi=bool(original_mask.min()<.05 and original_mask.max()>.1)
    plan=["birefnet-general-lite" if model_name=="birefnet-general-lite" else "birefnet-general",
          "isnet-general-use","u2net"]
    first=None
    used=[]
    # Fine uses a second independent model. Balanced/off use it only if
    # necessary; a failed first model cannot prevent fallback.
    for name in plan:
        candidate=models.run("mask",name,185)
        if not valid_mask(candidate,shape):
            continue
        used.append(name)
        if first is None:
            first=candidate
            if refinement!="fine" and mask_quality(first)>.55:
                break
        else:
            first=merge_opinions(first,candidate)
            if mask_quality(first)>.55:
                break
    if first is None:
        if semi and valid_mask(original_mask,shape):
            return original_mask,"general","source-alpha"
        raise RuntimeError("No segmentation model returned a usable mask. See model steps in Actions.")
    items=models.run("detect","yolov8s-seg",145) or []
    subject,support,mode=classify(first,items)
    if semi and mode=="people":
        visible=original_mask>.5
        if visible.mean()<.9 and (visible & subject).sum()>.63*visible.sum() and (visible & subject).sum()>.7*subject.sum():
            try:
                return clear_residue(reference if reference is not None else image,original_mask),"people","existing"
            except Exception:
                return original_mask,"people","source-alpha"
    if mode=="people":
        portrait=None
        if refinement=="fine":
            p=models.run("mask","birefnet-portrait",185)
            if valid_mask(p,shape):
                portrait=p
        a,cleanup=guarded_people(image,first,subject,support,refinement,portrait)
        if cleanup=="general-safety":
            mode="general"
    else:
        a=general_cleanup(first,subject,support,mode,refinement)
        cleanup="fallback" if used[0]!=plan[0] else "general"
    if not valid_mask(a,shape):
        a,mode,cleanup=first,"general","fallback"
    if mask_quality(a)<.25:
        cleanup="review"
    print("General models used:",",".join(used),flush=True)
    return a,mode,cleanup


def make_output(image,original,model_name,refinement):
    from PIL import ImageChops
    source_alpha=original.getchannel("A")
    with IsolatedModels(image) as models:
        alpha,mode,cleanup=extract(image,source_alpha,model_name,refinement,models,original.resize(image.size,Image.Resampling.LANCZOS).convert("RGB"))
    print(ENGINE,"mode",mode,"cleanup",cleanup,"refinement",refinement,flush=True)
    mask=Image.fromarray(np.uint8(np.rint(np.clip(alpha,0,1)*255))).resize(original.size,Image.Resampling.BICUBIC)
    if cleanup in {"existing","source-alpha"}:
        prior=np.asarray(source_alpha.resize(image.size,Image.Resampling.LANCZOS),dtype=np.float32)/255
        ratio=np.clip(np.divide(alpha,prior,out=np.ones_like(alpha),where=prior>0),0,1)
        mask=ImageChops.multiply(source_alpha,Image.fromarray(np.uint8(np.rint(ratio*255))).resize(original.size,Image.Resampling.BILINEAR))
    else:
        mask=ImageChops.darker(source_alpha,mask)
    if not mask.getbbox():
        raise ValueError("No visible subject found.")
    if mode=="people" and refinement!="off":
        try:
            original,mask=finish_edges(original,mask)
        except Exception as exc:
            print("Optional edge finishing skipped:",type(exc).__name__)
    elif refinement!="off" and original.size==image.size and source_alpha.getextrema()[0]==255:
        try:
            original=edge_color(image,alpha).convert("RGBA")
        except Exception as exc:
            print("Optional colour processing skipped:",type(exc).__name__)
    original.putalpha(mask)
    original.paste((0,0,0,0),mask=mask.point(lambda a:255 if a==0 else 0))
    metadata=PngImagePlugin.PngInfo()
    tag=hashlib.sha256(os.environ.get("REQUEST_ID","unknown").strip().encode()).hexdigest()[:16]
    metadata.add_text("HORJE","|".join((ENGINE,tag,mode,cleanup,refinement)))
    original.save(OUT,format="PNG",compress_level=5,pnginfo=metadata)
    return mode


def self_test():
    """No weights or network needed; runs before processing each live job."""
    shape=(160,200)
    def box(x,y,w,h):
        a=np.zeros(shape,bool)
        a[y:y+h,x:x+w]=1
        return a
    product=box(45,30,110,110)
    printed=box(70,70,24,38)
    table=box(0,130,200,30)
    image=Image.new("RGB",shape[::-1],"white")
    source=Image.new("L",shape[::-1],255)
    class Fake:
        def __init__(self,masks,items):
            self.masks=masks; self.items=items; self.calls=[]
        def run(self,kind,name,timeout):
            self.calls.append((kind,name))
            return self.items if kind=="detect" else self.masks.get(name)
    base=product.astype(np.float32)
    # Unknown product, printed face, recognised packaging, furniture subject.
    for detections in ([],[(0,.98,printed)],[(0,.98,printed),(39,.8,product)],[(0,.98,box(56,41,88,88))],[(56,.95,product)]):
        fake=Fake({"birefnet-general":base,"isnet-general-use":base},detections)
        a,mode,cleanup=extract(image,source,"birefnet-general","fine",fake)
        assert mode!="people" and a[40,50]>.95 and a[135,140]>.95 and a[10,10]==0
    # A recognised product on a separate table and a table as the product.
    shelf=box(5,140,190,20)
    a=(product|shelf).astype(np.float32)
    fake=Fake({"birefnet-general":a,"isnet-general-use":a},[(39,.9,product),(60,.9,shelf)])
    out,mode,_=extract(image,source,"birefnet-general","fine",fake)
    assert mode=="objects" and out[40,50]>.95 and out[155,100]<.05
    # Primary model failure, detector failure, and totally invalid mask.
    fake=Fake({"birefnet-general":np.zeros(shape),"isnet-general-use":base},None)
    a,mode,cleanup=extract(image,source,"birefnet-general","balanced",fake)
    assert cleanup=="fallback" and a[50,50]>.95
    try:
        extract(image,source,"birefnet-general","fine",Fake({},[]))
    except RuntimeError: pass
    else: raise AssertionError("Missing subject must fail clearly")
    # Animal with foreground fur outside the detector's outline.
    animal=box(40,35,110,90); fur=box(30,55,12,22)
    a=(animal|fur).astype(np.float32)
    fake=Fake({"birefnet-general":a,"isnet-general-use":a},[(16,.98,animal)])
    out,mode,_=extract(image,source,"birefnet-general","fine",fake)
    assert mode=="animals" and out[65,31]>.9
    # Four people, a background table and a tiny high confidence detection.
    group=[box(15,35,40,90),box(60,25,42,105),box(105,70,23,55),box(132,30,54,105)]
    fg=np.logical_or.reduce(group+[table])
    detections=[(0,.95,m) for m in group]+[(60,.95,table)]
    subj,sup,mode=classify(fg.astype(np.float32),detections)
    assert mode=="people" and all((subj&m).sum()==m.sum() for m in group)
    print(ENGINE,"self-test passed",flush=True)


def main():
    url = os.environ.get("INPUT_IMAGE_URL", "").strip()
    if not url and os.environ.get("GITHUB_EVENT_PATH"):
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        url = event["inputs"]["image_url"].strip()
    request_id = os.environ.get("REQUEST_ID", "unknown").strip()
    model = os.environ.get("MODEL_NAME", "birefnet-general").strip()
    refinement = os.environ.get("REFINEMENT", "fine").strip().lower()
    if model not in MODEL_MAP:
        raise ValueError("Unsupported BiRefNet model.")
    if refinement not in REFINEMENTS:
        raise ValueError("Unsupported refinement value.")
    if not url:
        raise ValueError("INPUT_IMAGE_URL is missing.")

    print(f"HORJE-CORE-1 subject extraction starting, commit={os.environ.get('GITHUB_SHA','local')[:12]}")
    data = download_input(url)
    image, original = prepare_image(data)
    mode = make_output(image, original, MODEL_MAP[model], refinement)
    print(f"Extraction mode: {mode}")
    print(f"Input dimensions: {original.width}x{original.height}")
    print(f"Output: {OUT} ({OUT.stat().st_size} bytes)")
    with Image.open(OUT) as check:
        if check.mode != "RGBA" or check.size != original.size or not check.info.get("HORJE","").startswith(ENGINE+"|"):
            raise ValueError("Result verification failed.")
        check.verify()
    print("Completed.")


if __name__ == "__main__":
    try:
        if len(sys.argv)>1 and sys.argv[1]=="--worker":
            worker(*sys.argv[2:])
        elif len(sys.argv)>1 and sys.argv[1]=="--self-test":
            self_test()
        else:
            main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
