import hashlib
import json
ENGINE = "HORJE-V8"
import io
import os
import sys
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
        verbose=False, retina_masks=True, max_det=48)[0]
    if result.masks is None:
        return []
    return [(int(c), float(q), m.cpu().numpy() > .5)
            for c, q, m in zip(result.boxes.cls, result.boxes.conf, result.masks.data)]


def select(items, shape):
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


def make_output(image, original, model_name, refinement):
    subject, support, mode = select(detect(image), (image.height, image.width))
    source_alpha = original.getchannel("A")
    reduced_alpha = source_alpha.resize(image.size,Image.Resampling.BICUBIC)
    visible = np.asarray(reduced_alpha)>127
    existing = (mode=="people" and visible.mean()<.9 and
                (visible & subject).sum() > .63*visible.sum() and
                (visible & subject).sum() > .7*subject.sum())
    if existing and mode=="people":
        # Reuse transparency for an existing cutout instead of segmenting
        # its white preview again. Never invent missing RGB pixels.
        alpha = np.asarray(reduced_alpha,dtype=np.float32)/255
        prior = alpha.copy()
        cleanup = "existing"
    else:
        if mode != "people" and model_name == "birefnet-portrait":
            model_name = "birefnet-general"
        base = predict(image, model_name)
        portrait = None
        if mode == "people" and model_name != "birefnet-portrait":
            try:
                portrait = predict(image, "birefnet-portrait")
            except Exception as exc:
                print("Portrait pass unavailable, using general mask:", type(exc).__name__)
        cleanup = "general"
        if mode == "people":
            alpha = combine(base, subject, support, mode, refinement, portrait)
            # Subject cleanup is independent of the optional softening setting.
            enhanced = refine_people(image, alpha, refinement, support)
            ratio = float(enhanced.sum()) / max(float(alpha.sum()), 1)
            cleanup = "people"
            if .8 < ratio < 1.2:
                alpha = enhanced
            else:
                print("Large area change: retaining initial silhouette for spill cleanup.")
                cleanup = "conservative"
            alpha = finish_people(image, alpha)
        else:
            alpha = object_alpha(base,subject,support,refinement)
            if subject is not None:
                cleanup = "instance"
    if mode=="people":
        reference = original.resize(image.size,Image.Resampling.LANCZOS).convert("RGB") if existing else image
        alpha = clear_residue(reference,alpha)
    print(ENGINE, "mode", mode, "cleanup", cleanup, "refinement", refinement, flush=True)
    mask = Image.fromarray(np.uint8(np.rint(alpha*255))).resize(original.size, Image.Resampling.BICUBIC)
    from PIL import ImageChops
    if existing:
        # Apply only the opacity reduction at native resolution.
        ratio = np.divide(alpha,prior,out=np.ones_like(alpha),where=prior>0)
        reduction = Image.fromarray(np.uint8(np.rint(ratio*255))).resize(original.size,Image.Resampling.BILINEAR)
        mask = ImageChops.multiply(source_alpha,reduction)
    else:
        mask = ImageChops.darker(mask, source_alpha)
    if not mask.getbbox():
        raise ValueError("No visible subject found.")
    if refinement != "off" and original.size == image.size and original.getchannel("A").getextrema()[0]==255:
        original = edge_color(image,alpha).convert("RGBA")
    original.putalpha(mask)
    # Do not leave the source background recoverable under fully clear pixels.
    original.paste((0,0,0,0), mask=mask.point(lambda a: 255 if a == 0 else 0))
    metadata = PngImagePlugin.PngInfo()
    request = os.environ.get("REQUEST_ID","unknown").strip()
    tag = hashlib.sha256(request.encode()).hexdigest()[:16]
    metadata.add_text("HORJE", "|".join((ENGINE,tag,mode,cleanup,refinement)))
    original.save(OUT, format="PNG", compress_level=5,pnginfo=metadata)
    return mode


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

    print(f"HORJE-V8 subject extraction starting, commit={os.environ.get('GITHUB_SHA','local')[:12]}")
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
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
