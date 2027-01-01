import hashlib
import json
ENGINE = "HORJE-DIRECT-4"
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
SUBJECT_MODES = {"auto","people","product","animals","all"}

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
    started=time.monotonic()
    session = new_session(name, providers=["CPUExecutionProvider"])
    print(f"Timing {name} session: {time.monotonic()-started:.2f}s",flush=True)
    started=time.monotonic()
    mask = remove(image, session=session, only_mask=True, post_process_mask=False)
    print(f"Timing {name} inference: {time.monotonic()-started:.2f}s",flush=True)
    return np.asarray(mask.convert("L").resize(image.size), dtype=np.float32) / 255


def detect(image):
    from ultralytics import YOLO
    weights = Path.home() / ".cache" / "horje" / "models" / "yolov8s-seg.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    result = YOLO(str(weights)).predict(
        source=image, imgsz=1024, conf=.24, iou=.55, device="cpu",
        verbose=False, retina_masks=True, max_det=32)[0]
    if result.masks is None:
        return []
    return [(int(c), float(q), m.cpu().numpy() > .5)
            for c, q, m in zip(result.boxes.cls, result.boxes.conf, result.masks.data)]



def semantic_predict(image,mode):
    # Independent semantic (class-based) model: foreground furniture is
    # NOT a person, unlike a general saliency model. Optional CPU worker.
    import torch
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights
    torch.set_num_threads(1)
    weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    net=lraspp_mobilenet_v3_large(weights=weights).eval()
    classes=weights.meta["categories"]
    wanted={"person"} if mode=="people" else {"bird","cat","cow","dog","horse","sheep"}
    indices=[i for i,c in enumerate(classes) if c in wanted]
    with torch.inference_mode():
        logits=net(weights.transforms()(image).unsqueeze(0))["out"]
        probabilities=logits.softmax(dim=1)[:,indices].sum(dim=1)[0]
    return np.asarray(Image.fromarray(probabilities.cpu().numpy()).resize(image.size,Image.Resampling.BILINEAR),dtype=np.float32).clip(0,1)

def instance_union(items,shape,mode):
    return union([m for c,q,m in items if m.shape==shape and q>=.25 and m.sum()>=max(5,m.size*.00010)
                  and (c==0 if mode=="people" else 14<=c<=23)],shape)

def category_matte(general,instance,human=None,semantic=None,support=None,fine=True):
    """Class evidence gates saliency. A salient bench touching the person
    cannot become foreground merely because ALL general models agree."""
    shape=general.shape
    zero=np.zeros(shape,np.float32)
    human=human if human is not None else zero
    semantic=semantic if semantic is not None else zero
    support=np.zeros(shape,bool) if support is None else support
    has_i=instance.any()
    has_h=bool((human>.35).any())
    has_s=bool((semantic>.35).any())
    if not (has_i or has_h or has_s):
        raise RuntimeError("No target of the selected category could be verified.")
    radius=max(2,round(max(shape)/240))
    if has_i:
        dist=nd.distance_transform_edt(~instance)
        core=nd.binary_erosion(instance,iterations=max(1,radius//2),border_value=1)
        # Narrow soft boundary, using the strongest of the specialised
        # and general masks. The general model can never expand alone.
        near=dist<=radius*1.7
        soft=np.maximum.reduce([general,human,semantic])
        alpha=np.where(near,soft*np.clip(1-dist/(radius*2.0),0,1),0)
        if has_h or has_s:
            # General saliency must not paint the outside of a person's
            # silhouette when the specialised masks say it is background.
            category=np.maximum(human,semantic)
            outside=~instance
            alpha[outside]*=np.clip(category[outside]*3,0,1)
        alpha[instance]=np.maximum(alpha[instance],.78)
        alpha[core]=np.maximum(alpha[core],.98)
        # Recover head coverings, fingers, hair and missed people when
        # independently supported by the human and class-based networks.
        if has_h and has_s:
            independent=(human>.44)&(semantic>.26)
            alpha[independent]=np.maximum(alpha[independent],human[independent]*np.clip(semantic[independent]*2.5,0,1))
            confirmed=(human>.78)&(semantic>.57)
            alpha[confirmed]=np.maximum(alpha[confirmed],.96)
            # A broad, boundary-connected region contradicted by two
            # human-specific networks is unlikely to be clothing. Small
            # holes are preserved rather than cutting fabric or skin.
            conflict=instance&(human<.10)&(semantic<.10)
            labels,count=nd.label(conflict,np.ones((3,3)))
            if count:
                areas=np.bincount(labels.ravel());areas[0]=0
                boundary=instance&~nd.binary_erosion(instance,iterations=radius,border_value=1)
                contact=np.bincount(labels[boundary],minlength=count+1)
                bad=(areas>=max(25,int(instance.sum()*.005)))&(contact>0);bad[0]=False
                alpha[bad[labels]]=0
        elif has_h:
            # Human model alone can restore near-by missing fine details,
            # but must not reintroduce a wide bench between the people.
            extension=(dist<=radius*4)&(human>.65)&~support
            alpha[extension]=np.maximum(alpha[extension],human[extension]*np.clip(1-dist[extension]/(radius*5),.35,1))
        elif has_s:
            extension=(semantic>.62)&(general>.45)
            alpha[extension]=np.maximum(alpha[extension],semantic[extension]*general[extension])
    elif has_h:
        # A dedicated human mask is preferable to generic saliency when
        # the instance detector is unavailable.
        alpha=human.copy()
        if has_s:
            alpha*=np.clip(semantic*3+.12,0,1)
            alpha=np.maximum(alpha,np.minimum(semantic,general)*.9)
    else:
        # Semantic-only fallback: preserve category, even if edge precision
        # is worse. Never silently substitute every salient object.
        alpha=semantic.copy()
        alpha*=np.clip(general*1.5+.25,0,1)
    # Identified furniture is removed outside actual target masks, even if
    # it touches clothing. Only independent semantic/human evidence can
    # override a support detection.
    if support.any():
        trusted=instance | ((human>.66)&(semantic>.45))
        if not has_i and has_h and not has_s:trusted=human>.82
        reject=support&~nd.binary_dilation(trusted,iterations=1)
        alpha[reject]=0
    alpha=np.clip(alpha,0,1).astype(np.float32)
    alpha[alpha<.025]=0
    if not valid_mask(alpha,shape):raise RuntimeError("No usable target mask. Try Auto or All Subjects.")
    return alpha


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
    group_count=sum(1 for c,q,m in candidates if c==0 and q>=.35)
    human_scene=(ps>=.40 and (ps>=gs*.9 or ps>=.65)) or (group_count>=2 and ps>=.28 and ps>=gs*.75)
    if not printed and human_scene:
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
        image.save(self.src,compress_level=0)
    def __enter__(self): return self
    def __exit__(self,*args): self.temp.cleanup()
    def run(self,kind,name,timeout):
        remaining=self.deadline-time.monotonic()
        if remaining<20:
            print("Inference budget reached; keeping available masks",flush=True)
            return None
        timeout=min(timeout,remaining)
        dst=self.root/("mask.png" if kind in {"mask","semantic"} else "instances.npz")
        dst.unlink(missing_ok=True)
        print("Starting",kind,name,flush=True)
        try:
            python=os.environ.get("HORJE_DETECTOR_PYTHON",sys.executable) if kind in {"detect","semantic"} else sys.executable
            subprocess.run([python,str(Path(__file__).resolve()),
                            "--worker",kind,name,str(self.src),str(dst)],
                           timeout=timeout,check=True)
            if kind in {"mask","semantic"}:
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
    if kind in {"mask","semantic"}:
        a=predict(im,name) if kind=="mask" else semantic_predict(im,name)
        if not valid_mask(a,(im.height,im.width)):
            raise ValueError("Model produced no usable foreground")
        Image.fromarray(np.uint8(np.rint(a*255))).save(dest,compress_level=0)
    else:
        items=detect(im)
        if items:
            np.savez_compressed(dest,classes=[c for c,q,m in items],scores=[q for c,q,m in items],masks=[m for c,q,m in items])
        else:
            np.savez_compressed(dest,classes=[],scores=[],masks=[])



def select_people(items,base):
    """Identify distinct salient person instances; don't trust every detection."""
    candidates=[]
    for c,q,m in items:
        if c!=0 or q<.34 or m.shape!=base.shape or m.sum()<max(25,m.size*.0007):continue
        coverage=float((base[m]>.35).mean())
        if coverage<.15:continue
        candidates.append((float(q),m,coverage))
    candidates.sort(key=lambda v:v[0],reverse=True)
    unique=[]
    for q,m,coverage in candidates:
        if any((m&old).sum()/max(1,min(m.sum(),old.sum()))>.78 for _,old,_ in unique):continue
        unique.append((q,m,coverage))
    if not unique:return [],[]
    largest=max(m.sum() for _,m,_ in unique)
    # The main subjects are the substantial salient people, not all persons
    # the detector happens to see in the scene.
    anchors=[m for q,m,c in unique if m.sum()>=largest*.18 and c>=.30]
    if not anchors:anchors=[max(unique,key=lambda v:v[1].sum())[1]]
    united=union(anchors,base.shape)
    dist=nd.distance_transform_edt(~united)
    radius=max(6,round(max(base.shape)*.028))
    selected=[];bystanders=[]
    for q,m,coverage in unique:
        size=m.sum()/largest
        # Only reject distant, relatively small people; close smaller
        # children or overlapping people remain in the foreground group.
        near=float(dist[m].min())<=radius
        if size<.18 and not near and (coverage<.65 or size<.10):
            bystanders.append((q,m,coverage))
        else:selected.append((q,m,coverage))
    return selected,bystanders

def trim_bystanders(alpha,selected,bystanders,general):
    if not selected or not bystanders:return alpha
    strong=union([m for q,m,c in selected],alpha.shape)
    reach=max(2,round(max(alpha.shape)/180))
    safe=nd.binary_dilation(strong,iterations=reach*2)
    result=alpha.copy()
    for q,m,c in bystanders:
        # Remove only the small, spatially isolated detection. Give its
        # own halo a narrow margin while protecting every main person.
        reject=nd.binary_dilation(m,iterations=reach)&~safe
        if result[reject].sum()<result.sum()*.13:
            result[reject]=0
    return result

def mild_matte(alpha,refinement):
    """Preserve the actual model boundary; normalize near-opaque pixels only."""
    a=np.clip(alpha,0,1).astype(np.float32,copy=True)
    if refinement!="off":
        a[a<.012]=0
        a[a>.985]=1
    return a

def extract(image,source_alpha,model_name,refinement,models,reference=None,requested="auto"):
    shape=(image.height,image.width)
    if requested not in SUBJECT_MODES:raise ValueError("Invalid subject mode.")
    prior=np.asarray(source_alpha.resize(image.size,Image.Resampling.LANCZOS),dtype=np.float32)/255
    has_alpha=bool(prior.min()<.025 and (prior<.025).mean()>.025 and prior.max()>.25)
    primary="birefnet-general-lite" if model_name=="birefnet-general-lite" else "birefnet-general"
    used=[]
    def infer(name,timeout=185):
        a=models.run("mask",name,timeout)
        if valid_mask(a,shape):
            used.append(name)
            return a
        return None
    # General segmentation preserves accessories, animal fur and product
    # geometry. Other masks are alternatives, not votes that erase it.
    general=infer(primary)
    if general is None and primary=="birefnet-general-lite":
        print("Lite failed or produced an invalid mask; trying General.",flush=True)
        general=infer("birefnet-general")
    if general is None:general=infer("isnet-general-use",140)
    if general is None:general=infer("u2net",115)
    items=[] if requested in {"all","product"} else (models.run("detect","yolov8s-seg",110) or [])
    selected,bystanders=select_people(items,general if general is not None else np.ones(shape,np.float32))
    route="general";cleanup="direct"
    significant=[m for q,m,c in selected if q>=.42 and c>=.30]
    has_group=len(significant)>=2
    if general is not None and has_group:
        # A printed person inside a package must not cause a switch to a
        # people-only extraction. Require semantic route or multiple large
        # person instances covering a material part of the salient scene.
        semantic_mode,_,_=semantic_route(general,items)
        group_union=union(significant,shape)
        foreground=general>.45
        share=float((group_union&foreground).sum())/max(1,int(foreground.sum()))
        has_group=semantic_mode=="people" or share>=.52
    use_portrait=requested=="people" or (requested=="auto" and has_group)
    if use_portrait:
        portrait=infer("birefnet-portrait")
        if portrait is not None:
            a=portrait.copy();route="people";cleanup="portrait-direct"
            if general is not None:
                # Recover a truly missed substantial person only if the
                # general mask independently supports that same instance.
                # Do not union the whole general scene or force opacity.
                for q,m,c in selected:
                    if q<.55 or m.sum()<max(50,m.size*.002):continue
                    if (portrait[m]>.48).mean()<.30 and (general[m]>.70).mean()>.75:
                        core=nd.binary_erosion(m,iterations=max(1,round(max(shape)/500)),border_value=1)
                        a[core]=np.maximum(a[core],general[core])
                        cleanup="review"
            a=trim_bystanders(a,selected,bystanders,general)
        else:
            human=infer("u2net_human_seg",145)
            if human is not None:
                a=trim_bystanders(human,selected,bystanders,general)
                route="people";cleanup="review"
            elif general is not None and selected:
                # Fallback when specialised weights are unavailable:
                # restrict general saliency to main people, never redraw
                # solid shapes from a coarse detector.
                union_mask=union([m for q,m,c in selected],shape)
                band=nd.binary_dilation(union_mask,iterations=max(2,round(max(shape)/300)))
                a=general*band
                route="people";cleanup="review"
            elif requested=="people":
                raise RuntimeError("People-specific model unavailable and no people detected.")
            elif general is not None:
                a=general.copy();cleanup="review"
            else:
                raise RuntimeError("No usable foreground model.")
    elif general is None:
        if has_alpha and valid_mask(prior,shape):return prior,"general","source-alpha"
        raise RuntimeError("No usable foreground model.")
    else:
        a=general.copy()
        if requested=="animals":
            route="animals"
            animals=instance_union(items,shape,"animals")
            if not animals.any():
                # General mask may correctly preserve an unseen species;
                # state that category could not be verified, rather than
                # deleting unknown animals.
                cleanup="review"
            else:
                overlap=float((animals&(general>.45)).sum())/max(1,int((general>.45).sum()))
                # If animals dominate saliency, raw general gives better
                # fur/whiskers than the coarse category masks.
                if overlap<.55:
                    reach=max(3,round(max(shape)/95))
                    near=nd.binary_dilation(animals,iterations=reach)
                    a*=near
                    cleanup="review"
        elif requested=="product":route="objects"
        elif requested=="all":route="all"
        # In ordinary Auto (including a single person and accessories),
        # keep the general mask; don't replace it with a semantic stencil.
    a=mild_matte(a,refinement)
    a=np.minimum(a,prior)
    if has_alpha and requested in {"auto","all"} and agreement(prior,a)>.95:
        return prior,route,"source-alpha"
    if not valid_mask(a,shape):
        raise RuntimeError("No visible target after processing; try another subject mode.")
    print("Models:",",".join(used),"route:",route,"cleanup:",cleanup,flush=True)
    return a,route,cleanup

def make_output(image,original,model_name,refinement,requested="auto"):
    from PIL import ImageChops
    prior=original.getchannel("A")
    with IsolatedModels(image) as models:
        alpha,mode,cleanup=extract(image,prior,model_name,refinement,models,requested=requested)
    mask=Image.fromarray(np.uint8(np.rint(np.clip(alpha,0,1)*255))).resize(original.size,Image.Resampling.BICUBIC)
    mask=prior.copy() if cleanup=="source-alpha" else ImageChops.darker(prior,mask)
    if not mask.getbbox():raise ValueError("No visible foreground found.")
    original.putalpha(mask)
    original.paste((0,0,0,0),mask=mask.point(lambda a:255 if a==0 else 0))
    metadata=PngImagePlugin.PngInfo()
    tag=hashlib.sha256(os.environ.get("REQUEST_ID","unknown").strip().encode()).hexdigest()[:16]
    metadata.add_text("HORJE","|".join((ENGINE,tag,mode,cleanup,refinement)))
    started=time.monotonic()
    original.save(OUT,format="PNG",compress_level=1,pnginfo=metadata)
    print(f"Timing lossless PNG export: {time.monotonic()-started:.2f}s",flush=True)
    return mode

def self_test():
    shape=(160,200)
    def box(x,y,w,h):
        a=np.zeros(shape,bool);a[y:y+h,x:x+w]=1;return a
    def f(a):return a.astype(np.float32)
    image=Image.new("RGB",shape[::-1],"white")
    source=Image.new("L",shape[::-1],255)
    class Fake:
        def __init__(self,masks,items):self.masks=masks;self.items=items
        def run(self,kind,name,timeout):return self.items if kind=="detect" else self.masks.get(name)
    def run(base,portrait,items,mode="auto"):
        masks={"birefnet-general":f(base)}
        if portrait is not None:masks["birefnet-portrait"]=f(portrait)
        return extract(image,source,"birefnet-general","fine",Fake(masks,items),requested=mode)
    # Single portrait + held accessory: Auto retains both, People Only uses portrait.
    person=box(35,25,90,115);accessory=box(115,90,37,45)
    for mode,want in (("auto",True),("people",False)):
        a,_,_=run(person|accessory,person,[(0,.95,person)],mode)
        assert bool(a[100,140]>.5)==want and a[45,60]>.95
    # Multiple people and a touching bench. Portrait mask is the candidate,
    # not a generic mask multiplied by an unrelated semantic stencil.
    people=[box(30,30,48,115),box(85,28,50,117),box(140,40,42,105)]
    group=union(people,shape)
    bench=box(8,100,184,40)
    remote=box(95,1,10,9)
    base=group|bench|remote
    for mode in ("auto","people"):
        a,route,_=run(base,group|remote,[(0,.9,m) for m in people]+[(0,.8,remote)],mode)
        assert route=="people" and a[110,12]==0 and a[6,100]==0 and a[80,50]>.9
    # Product, animal and unknown foreground stay on the general path.
    product=box(50,30,95,100);fur=box(145,70,4,25)
    for mode in ("auto","all","product","animals"):
        a,_,_=run(product|fur,None,[(16,.95,product)],mode)
        assert a[80,146]>.95 and a[50,70]>.95
    a,_,_=extract(image,source,"birefnet-general","fine",Fake({"isnet-general-use":f(product)},[]))
    assert a[50,70]>.95
    try:extract(image,source,"birefnet-general","fine",Fake({},[]))
    except RuntimeError:pass
    else:raise AssertionError("Failed models must fail clearly")
    class Traced(Fake):
        def __init__(self,masks):
            super().__init__(masks,[])
            self.trace=[]
        def run(self,kind,name,timeout):
            self.trace.append(name)
            return super().run(kind,name,timeout)
    fast=Traced({"birefnet-general-lite":f(product),"birefnet-general":f(person)})
    a,_,_=extract(image,source,"birefnet-general-lite","fine",fast,requested="all")
    assert fast.trace==["birefnet-general-lite"] and a[50,70]>.95
    failed=Traced({"birefnet-general":f(product)})
    a,_,_=extract(image,source,"birefnet-general-lite","fine",failed,requested="all")
    assert failed.trace==["birefnet-general-lite","birefnet-general"] and a[50,70]>.95
    print(ENGINE,"self-test passed",flush=True)

def main():
    url = os.environ.get("INPUT_IMAGE_URL", "").strip()
    if not url and os.environ.get("GITHUB_EVENT_PATH"):
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        url = event["inputs"]["image_url"].strip()
    request_id = os.environ.get("REQUEST_ID", "unknown").strip()
    model = os.environ.get("MODEL_NAME", "birefnet-general").strip()
    refinement = os.environ.get("REFINEMENT", "fine").strip().lower()
    requested = os.environ.get("SUBJECT_MODE", "auto").strip().lower()
    if model not in MODEL_MAP:
        raise ValueError("Unsupported BiRefNet model.")
    if refinement not in REFINEMENTS:
        raise ValueError("Unsupported refinement value.")
    if not url:
        raise ValueError("INPUT_IMAGE_URL is missing.")

    print(f"HORJE-DIRECT-4 subject extraction starting, commit={os.environ.get('GITHUB_SHA','local')[:12]}")
    started=time.monotonic()
    data = download_input(url)
    image, original = prepare_image(data)
    print(f"Timing image download and decode: {time.monotonic()-started:.2f}s",flush=True)
    started=time.monotonic()
    mode = make_output(image, original, MODEL_MAP[model], refinement, requested)
    print(f"Timing extraction and export: {time.monotonic()-started:.2f}s",flush=True)
    print(f"Extraction mode: {mode}")
    print(f"Input dimensions: {original.width}x{original.height}")
    print(f"Output: {OUT} ({OUT.stat().st_size} bytes)")
    expected=ENGINE+"|"+hashlib.sha256(request_id.encode()).hexdigest()[:16]+"|"
    with Image.open(OUT) as check:
        if check.mode != "RGBA" or check.size != original.size or not check.info.get("HORJE","").startswith(expected):
            raise ValueError("Result verification failed.")
        stamp=check.info["HORJE"]
        check.verify()
    print("Verified HORJE-DIRECT-4", " / ".join(stamp.split("|")[2:]))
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
