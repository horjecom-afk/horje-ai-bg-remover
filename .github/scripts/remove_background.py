import hashlib
import json
ENGINE = "HORJE-UNIVERSAL-2"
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


def valid_mask(mask,shape):
    return (mask is not None and mask.shape==shape and np.isfinite(mask).all()
            and mask.min()>=0 and mask.max()<=1 and
            np.count_nonzero(mask>.12)>=max(3,int(mask.size*.000002))
            and mask.max()>.23)

def agreement(a,b):
    aa,bb=a>.48,b>.48
    return float((aa&bb).sum())/max(1,int((aa|bb).sum()))

def needs_arbitration(a,b):
    if agreement(a,b)<.88:return True
    # Small isolated false positives can occupy less than 1% of the photo
    # yet be conspicuous in the transparent output.
    for first,second in ((a,b),(b,a)):
        disputed=(first>.70)&(second<.15)
        labels,n=nd.label(disputed,np.ones((3,3)))
        if n:
            sizes=np.bincount(labels.ravel());sizes[0]=0
            if sizes.max()>=max(8,int((first>.5).sum()*.00025)):
                return True
    return False

def quality(a):
    area=float((a>.45).mean())
    # Near-full-frame subjects are possible. These scores are only retry hints.
    return min(1.,area/.001)*min(1.,(1-area)/.008)

def union(items,shape):
    out=np.zeros(shape,bool)
    for m in items: out|=m
    return out

def semantic_route(base,items):
    """Detection is evidence, not a stencil. Never suppress unknown classes."""
    shape=base.shape
    weights=np.maximum(base-.2,0)
    total=max(float(weights.sum()),1.)
    candidates=[]
    for c,q,m in items:
        if m.shape!=shape or q<.27 or m.sum()<max(5,m.size*.00015): continue
        if weights[m].mean()<.10: continue
        candidates.append((c,q,m))
    persons=union([m for c,q,m in candidates if c==0],shape)
    pets=union([m for c,q,m in candidates if 14<=c<=23],shape)
    goods=union([m for c,q,m in candidates if c!=0 and c not in SUPPORT],shape)
    support=union([m for c,q,m in candidates if c in SUPPORT],shape)
    share=lambda m: float(weights[m].sum())/total
    ps,gs,as_=share(persons),share(goods),share(pets)
    # A photograph of a person printed inside packaging must not turn
    # the packaging into a portrait extraction.
    salient=base>.5
    printed=False
    if persons.any() and salient.any():
        y,x=np.where(salient); yp,xp=np.where(persons)
        margin=max(2,round(max(shape)/125))
        rect=(y.max()-y.min()+1)*(x.max()-x.min()+1)
        printed=(yp.min()>y.min()+margin and yp.max()<y.max()-margin
                 and xp.min()>x.min()+margin and xp.max()<x.max()-margin
                 and salient.sum()/rect>.80 and ps<.87)
    if not printed and ps>=.40 and (ps>=gs*.9 or ps>=.65):
        # Pets held by people and attached accessories remain eligible.
        return "people",persons|pets,support & ~(persons|pets)
    if as_>=.40 and as_>=ps: return "animals",pets,support&~pets
    if gs>=.48 and gs>share(support)*1.25:
        return "objects",goods,support&~goods
    # Furniture alone, unknown products, and mixed scenes use full saliency.
    return "general",np.zeros(shape,bool),np.zeros(shape,bool)

def fuse_masks(masks, subject, support, mode):
    """Blend boundaries; recover confident missing material; suppress only
    regions opposed by independent evidence. No color-specific object rules."""
    primary=masks[0]
    stack=np.stack(masks).astype(np.float32)
    high=(stack>.72).sum(axis=0)
    low=(stack<.18).sum(axis=0)
    maximum=stack.max(axis=0)
    median=np.median(stack,axis=0).astype(np.float32)
    a=primary.copy()
    radius=max(2,round(max(a.shape)/170))
    if len(masks)>=2:
        # Only use the ensemble to alter uncertain boundaries or where two
        # independent models support material outside the primary silhouette.
        boundary=(a>.025)&(a<.975)
        a[boundary]=.55*a[boundary]+.45*median[boundary]
        confirmed=high>=2
        a[confirmed]=np.maximum(a[confirmed],median[confirmed])
        # A detection can confirm real content that one saliency model missed.
        # Preserve full disconnected people; never force a coarse opaque mask.
        if subject.any():
            near=nd.binary_dilation(subject,iterations=radius)
            recovery=near & (maximum>.67) & ((primary>.08)|(high>=1))
            a[recovery]=np.maximum(a[recovery],maximum[recovery]*.96)
        # For hair/straps/wings, recover nearby soft or strong evidence only.
        strong=(a>.66) | confirmed
        near_core=nd.binary_dilation(strong,iterations=radius)
        extra=near_core & (maximum>.72)& (a<.35)& (low<len(masks)-1)
        a[extra]=np.maximum(a[extra],median[extra])
        # Isolated or peninsular false foreground suppressed when both
        # alternate masks disagree, unless semantically protected.
        if len(masks)>=3:
            protected=nd.binary_dilation(subject,iterations=radius) if subject.any() else subject
            opposed=(low>=2)&~protected
            a[opposed]=np.minimum(a[opposed],np.maximum(median[opposed],primary[opposed]*.12))
    if support.any() and subject.any():
        # Remove furniture only when another strongly salient subject is
        # identified and the support is outside its outline. Keep touching
        # material conservative to avoid cutting hands, clothes or packaging.
        guard=nd.binary_dilation(subject,iterations=radius*2)
        unwanted=support&~guard
        if a[unwanted].sum()<a.sum()*.42:
            a*=1-nd.gaussian_filter(unwanted.astype(np.float32),.65)
    # Remove disconnected specks only when there is no independent evidence.
    labels,n=nd.label(a>.055,np.ones((3,3)))
    if n:
        areas=np.bincount(labels.ravel());areas[0]=0
        largest=areas.max()
        confirmed=(high>=2)|subject
        hits=np.bincount(labels[confirmed],minlength=n+1)
        limit=max(5,round(largest*.00035))
        discard=(areas<=limit)&(hits==0);discard[0]=False
        # Preserve thin pieces in close proximity to other foreground.
        big=(labels>0)&~discard[labels]
        small=(labels>0)&discard[labels]
        a[small & ~nd.binary_dilation(big,iterations=radius*2)]=0
    a[a<.006]=0
    a[a>.994]=1
    return np.clip(a,0,1)

def native_edges(original,mask,refinement):
    """Tiled RGB-guided alpha refinement and gentle, hue-independent
    decontamination. Confident interior and isolated thin structures protected."""
    out=original.copy(); matte=mask.copy()
    w,h=original.size
    radius=max(2,min(8,round(max(w,h)/900)))
    pad=radius*5+4
    for y in range(0,h,640):
        for x in range(0,w,640):
            rect=(max(0,x-pad),max(0,y-pad),min(w,x+640+pad),min(h,y+640+pad))
            a=np.array(mask.crop(rect),dtype=np.float32)/255
            if a.min()>=.98 or a.max()<=.02:continue
            rgba=np.array(original.crop(rect))
            rgb=rgba[:,:,:3].astype(np.float32)/255
            fg=a>.94; bg=a<.025
            if not fg.any() or not bg.any():continue
            # Refine only a narrow unknown band, with a local linear
            # relationship between image luminance and mask alpha.
            window=radius*2+1
            box=lambda v: nd.uniform_filter(v,size=window,mode="nearest")
            guide=rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114
            mg,ma=box(guide),box(a)
            variance=np.maximum(box(guide*guide)-mg*mg,0)
            k=(box(guide*a)-mg*ma)/(variance+.0025)
            guided=np.clip(box(k)*guide+box(ma-k*mg),0,1)
            df=nd.distance_transform_edt(~fg);db=nd.distance_transform_edt(~bg)
            unknown=(a>.02)&(a<.98)&(df<=radius*3)&(db<=radius*3)
            strength=.65 if refinement=="fine" else .35
            a[unknown]=a[unknown]*(1-strength)+guided[unknown]*strength
            # Estimate local background/foreground colors only near both
            # regions; no destructive green/yellow/gray clothing rules.
            sigma=max(1.,radius*.8)
            fw=nd.gaussian_filter(fg.astype(np.float32),sigma)
            bw=nd.gaussian_filter(bg.astype(np.float32),sigma)
            rim=unknown&(a>.08)&(a<.9)&(fw>.04)&(bw>.04)
            if rim.any():
                colors=lambda m,weight: np.stack([nd.gaussian_filter(m*rgb[:,:,c],sigma)[rim]/weight[rim] for c in range(3)],axis=1)
                f,b=colors(fg,fw),colors(bg,bw)
                current=rgb[rim];delta=b-f
                length=np.sum(delta*delta,axis=1)
                fraction=np.sum((current-f)*delta,axis=1)/(length+1e-6)
                residual=np.linalg.norm(current-f-fraction[:,None]*delta,axis=1)
                amount=np.minimum(np.clip(fraction,0,.45),1-a[rim])*np.clip(1-residual/.13,0,1)*(length>.035)
                corrected=np.clip(current-amount[:,None]*delta*.85,0,1)
                rgba[rim,:3]=np.uint8(np.rint(corrected*255))
            local=(x-rect[0],y-rect[1],min(x+640,w)-rect[0],min(y+640,h)-rect[1])
            out.paste(Image.fromarray(rgba).crop(local),(x,y))
            matte.paste(Image.fromarray(np.uint8(np.rint(a*255))).crop(local),(x,y))
    return out,matte

class IsolatedModels:
    """Each inference owns its memory. A failed/terminated worker is recoverable."""
    def __init__(self,image):
        self.deadline=time.monotonic()+720
        self.temp=tempfile.TemporaryDirectory(prefix="horje-")
        self.root=Path(self.temp.name)
        self.src=self.root/"input.png"
        image.save(self.src)
    def __enter__(self): return self
    def __exit__(self,*args): self.temp.cleanup()
    def run(self,kind,name,timeout):
        remaining=self.deadline-time.monotonic()
        if remaining<20:
            print("Inference budget reached; keeping available masks",flush=True)
            return None
        timeout=min(timeout,remaining)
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
    prior=np.asarray(source_alpha.resize(image.size,Image.Resampling.LANCZOS),dtype=np.float32)/255
    semi=bool(prior.min()<.025 and (prior<.025).mean()>.025 and prior.max()>.25)
    primary="birefnet-general-lite" if model_name=="birefnet-general-lite" else "birefnet-general"
    masks=[]; names=[]
    def infer(name,timeout=165):
        if name in names:return
        result=models.run("mask",name,timeout)
        if valid_mask(result,shape):
            masks.append(result);names.append(name)
    infer(primary)
    if refinement=="fine" or not masks or quality(masks[0])<.55:infer("isnet-general-use",150)
    if not masks or quality(masks[0])<.55:infer("u2net",125)
    if not masks:
        if semi and valid_mask(prior,shape):return prior,"general","source-alpha"
        raise RuntimeError("No usable segmentation mask. Review the GitHub runner model logs.")
    if len(masks)==1 and refinement=="fine":infer("u2net",125)
    # Prefer a plausible nondegenerate alternate over an all-frame or
    # nearly empty first mask, but still retain it as disagreement evidence.
    if quality(masks[0])<.35:
        best=max(range(len(masks)),key=lambda i:quality(masks[i]))
        if quality(masks[best])>.6:
            masks[0],masks[best]=masks[best],masks[0]
            names[0],names[best]=names[best],names[0]
    base=masks[0]
    items=models.run("detect","yolov8s-seg",110) or []
    route=np.maximum.reduce(masks)
    mode,subject,support=semantic_route(route,items)
    disagree=len(masks)>1 and needs_arbitration(masks[0],masks[1])
    # Independent portrait evidence is helpful only for a convincing people
    # scene. Third general model arbitrates substantial disagreements.
    if refinement=="fine":
        if mode=="people":
            infer("birefnet-portrait",145)
        elif disagree:
            infer("u2net",125)
    if refinement=="off":
        a=base.copy()
    else:
        a=fuse_masks(masks,subject,support,mode)
    if semi:
        # Never resurrect transparent pixels or degrade existing cutouts.
        # Preserve the original matte if it already defines the subject.
        if agreement(prior,a)>.85:
            return prior,mode,"source-alpha"
        a=np.minimum(a,prior)
    cleanup="general" if names[0]==primary else "fallback"
    if not valid_mask(a,shape):
        a=np.minimum(base,prior) if semi else base
        cleanup="review"
    if quality(a)<.4 or disagree or len(masks)<2 and refinement=="fine":
        cleanup="review"
    print("Models:",",".join(names),"mode:",mode,"quality status:",cleanup,flush=True)
    return a,mode,cleanup

def make_output(image,original,model_name,refinement):
    from PIL import ImageChops
    prior=original.getchannel("A")
    with IsolatedModels(image) as models:
        alpha,mode,cleanup=extract(image,prior,model_name,refinement,models)
    mask=Image.fromarray(np.uint8(np.rint(np.clip(alpha,0,1)*255))).resize(original.size,Image.Resampling.BICUBIC)
    mask=prior.copy() if cleanup=="source-alpha" else ImageChops.darker(prior,mask)
    if not mask.getbbox():raise ValueError("No visible foreground found.")
    if refinement!="off" and cleanup!="source-alpha":
        try: original,mask=native_edges(original,mask,refinement)
        except Exception as exc:print("Edge refinement skipped:",type(exc).__name__,flush=True)
        mask=ImageChops.darker(mask,prior)
    original.putalpha(mask)
    original.paste((0,0,0,0),mask=mask.point(lambda a:255 if a==0 else 0))
    metadata=PngImagePlugin.PngInfo()
    tag=hashlib.sha256(os.environ.get("REQUEST_ID","unknown").strip().encode()).hexdigest()[:16]
    metadata.add_text("HORJE","|".join((ENGINE,tag,mode,cleanup,refinement)))
    original.save(OUT,format="PNG",compress_level=5,pnginfo=metadata)
    return mode

def self_test():
    shape=(160,200)
    def box(x,y,w,h):
        a=np.zeros(shape,bool);a[y:y+h,x:x+w]=1;return a
    def f(a):return a.astype(np.float32)
    image=Image.new("RGB",shape[::-1],"white");source=Image.new("L",shape[::-1],255)
    class Fake:
        def __init__(self,masks,items):self.masks=masks;self.items=items;self.calls=[]
        def run(self,kind,name,timeout):
            self.calls.append(name)
            return self.items if kind=="detect" else self.masks.get(name)
    def run(a,b,items,third=None,portrait=None):
        fake=Fake({"birefnet-general":f(a),"isnet-general-use":f(b),"u2net":None if third is None else f(third),"birefnet-portrait":None if portrait is None else f(portrait)},items)
        return extract(image,source,"birefnet-general","fine",fake)
    product=box(45,30,110,110);printed=box(70,70,24,38)
    for items in ([],[(0,.98,printed)],[(0,.98,printed),(39,.8,product)],[(56,.95,product)]):
        a,mode,_=run(product,product,items)
        assert mode!="people" and a[40,50]>.95 and a[135,140]>.95
    table=box(0,142,200,18)
    a,mode,_=run(product|table,product|table,[(39,.9,product),(60,.9,table)])
    assert mode=="objects" and a[60,60]>.95 and a[155,100]<.1
    group=[box(15,35,40,90),box(60,25,42,105),box(105,70,23,55),box(132,30,54,105)]
    fg=np.logical_or.reduce(group);head=box(70,14,20,12);speck=box(4,145,4,3)
    primary=(fg|speck); primary[50:60,70:78]=False
    truth=fg|head
    a,mode,_=run(primary,truth,[(0,.95,m) for m in group],portrait=truth)
    assert mode=="people" and a[53,75]>.9 and a[20,75]>.9 and a[148,5]<.2
    assert all((a[m]>.5).mean()>.98 for m in group)
    animal=box(40,35,110,90);fur=box(30,55,12,22)
    a,mode,_=run(animal,animal|fur,[(16,.98,animal)],third=animal|fur)
    assert mode=="animals" and a[65,31]>.9
    # Tiny but visually obvious false islands trigger a third opinion.
    fragment=box(8,140,6,4)
    a,_,_=run(product|fragment,product,[],third=product)
    assert a[142,10]<.2 and a[60,60]>.95
    # Detached pieces and thin packaging details with independent evidence.
    small=box(7,7,3,5);strap=box(156,80,18,2)
    a,_,_=run(product|small|strap,product|small|strap,[])
    assert a[8,8]>.9 and a[80,160]>.9
    a,_,_=extract(image,source,"birefnet-general","balanced",Fake({"isnet-general-use":f(product)},None))
    assert a[70,70]>.95
    try:extract(image,source,"birefnet-general","fine",Fake({},[]))
    except RuntimeError:pass
    else:raise AssertionError("Missing models must fail clearly")
    # Transparent source not altered if its mask already matches.
    old=Image.fromarray(np.uint8(product*255))
    a,_,status=extract(image,old,"birefnet-general","fine",Fake({"birefnet-general":f(product),"isnet-general-use":f(product)},[]))
    assert status=="source-alpha" and np.array_equal(a,f(product))
    # Native refinement must not change interior or exterior source alpha.
    matte=np.zeros(shape,np.uint8);matte[30:140,45:155]=255;matte[30:140,44]=125
    rgb=Image.new("RGBA",shape[::-1],(255,255,0,255))
    rgb.paste((5,10,15,255),(45,30,155,140))
    out,mask=native_edges(rgb,Image.fromarray(matte),"fine")
    assert mask.size==rgb.size and mask.getpixel((80,80))==255 and mask.getpixel((5,5))==0
    assert out.getpixel((80,80))==rgb.getpixel((80,80))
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

    print(f"HORJE-UNIVERSAL-2 subject extraction starting, commit={os.environ.get('GITHUB_SHA','local')[:12]}")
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
