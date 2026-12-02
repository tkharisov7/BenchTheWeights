"""Build sparse candidate repairs from the received weights and charged activation reads."""
from itertools import combinations
import re
import numpy as np
from scipy.optimize import linear_sum_assignment

from patches import Candidate, remap


def cycles(order, signs):
    seen = set()
    for i in range(len(order)):
        if i in seen:
            continue
        cycle, j = [], i
        while j not in seen:
            seen.add(j)
            cycle.append(j)
            j = int(order[j])
        if len(cycle) > 1 or signs[i] < 0:
            yield np.array(cycle, dtype=int)


def proposed(label, name, ids, perm, signs, quality, stable, bias=None):
    ops = tuple(part for key in (name, bias) if key
                for part in [remap(key, ids, perm, signs)] if part)
    return Candidate(label, ops, float(quality), bool(stable)) if ops else None


def signature(logits, labels, ids):
    z = np.asarray(logits[:, ids], dtype=float)
    z -= z.mean(axis=1, keepdims=True)
    row = np.zeros((len(ids), len(ids)))
    for j, label in enumerate(ids):
        m = labels == label
        if m.any() and (~m).any():
            row[j] = z[m].mean(axis=0) - z[~m].mean(axis=0)
        else:
            row[j, j] = 1e-6
    return row


def head_proposals(chunks, labels, name, bias, *, is_lm=False):
    result = []
    width = chunks[0].shape[-1]
    if width < 2:
        return result
    labs = np.concatenate(labels)
    # Large vocabulary assignments are limited to tokens observed in this trial.
    if width <= 120:
        ids = np.arange(width)
    else:
        support = np.bincount(labs, minlength=width)
        top = support.argsort(kind="stable")[-64:]
        predictions = np.concatenate([chunk.argmax(-1) for chunk in chunks])
        frequently_predicted = np.bincount(predictions, minlength=width).argsort(kind="stable")[-32:]
        ids = np.unique(np.r_[top[support[top] >= 2],
                              frequently_predicted[np.bincount(predictions, minlength=width)[frequently_predicted] >= 2]])
    if len(ids) < 2:
        return result
    mats = [signature(z, y, ids) for z, y in zip(chunks, labels)]
    pooled = (mats[0] + mats[1]) / 2
    separate = [linear_sum_assignment(m, maximize=True)[1] for m in mats]
    order = linear_sum_assignment(pooled, maximize=True)[1]
    sign = np.ones(len(ids), int)
    stable_parts = []
    label = "token rows" if is_lm else "class rows"
    for cyc in cycles(order, sign):
        agreement = all(np.array_equal(q[cyc], order[cyc]) for q in separate)
        advantage = float((pooled[cyc, order[cyc]] - pooled[cyc, cyc]).mean())
        if agreement and advantage > 1e-8:
            stable_parts.extend(cyc.tolist())
    def add(places, q, tag, priority, stable, include_bias=False):
        can = proposed(label + " " + tag, name, ids[places], ids[q[places]], sign[places],
                       priority, stable, bias if include_bias else None)
        if can:
            result.append(can)
    if stable_parts:
        pos = np.array(sorted(stable_parts))
        add(pos, order, "replicated assignment", 8.0, True)
        if bias:
            add(pos, order, "replicated including bias", 4.15, False, True)
    if np.any(order != np.arange(len(order))):
        add(np.arange(len(order)), order, "pooled assignment", 5.4, False)
        if bias:
            add(np.arange(len(order)), order, "pooled including bias", 4.1, False, True)
    # For small heads keep runner-up pairings available to the score-driven mode.
    if len(ids) <= 120:
        pairs = list(combinations(range(len(ids)), 2))
        def improvement(ij):
            i, j = ij
            return pooled[i,j] + pooled[j,i] - pooled[i,i] - pooled[j,j]
        for rank, pair in enumerate(sorted(pairs, key=improvement, reverse=True)[:6]):
            i, j = pair
            perm = np.arange(len(ids))
            perm[[i,j]] = [j,i]
            add(np.asarray([i,j]), perm, "alternative %d/%d" % (ids[i], ids[j]), 2.8-.08*rank, False)
    return result


def signed_assignment(m, sd, target_m, target_sd, ids, signed):
    den = np.maximum(target_sd[ids], 1e-4 * max(float(np.median(target_sd)), 1e-5)) + 1e-9
    actual = m[ids][None,:]
    means = target_m[ids][:,None]
    pos = ((actual-means)/den[:,None])**2
    neg = ((-actual-means)/den[:,None])**2
    sign = np.where(neg < pos, -1, 1) if signed else np.ones_like(pos, dtype=int)
    diff = np.log((sd[ids][None,:]+1e-9)/(den[:,None]+1e-9))
    cost = np.minimum(neg, pos) + 2*diff**2 if signed else pos + 2*diff**2
    order = linear_sum_assignment(cost)[1]
    return cost, order, sign[np.arange(len(ids)),order]


def norm_proposals(name, bias, snapshots, target_m, target_v):
    tm = np.asarray(target_m, dtype=float)
    ts = np.sqrt(np.maximum(np.asarray(target_v, dtype=float), 0))
    stats = [(np.asarray(m,dtype=float), np.sqrt(np.maximum(v,0))) for m,v in snapshots]
    if len(tm)<2 or any(m.shape!=tm.shape or not np.isfinite(m).all() or not np.isfinite(s).all() for m,s in stats):
        return []
    mean = (stats[0][0]+stats[1][0])/2
    sd = (stats[0][1]+stats[1][1])/2
    scale = np.maximum(ts, max(1e-7, 1e-4*float(np.median(ts))))
    bad = ((mean-tm)/scale)**2 + 2*np.log((sd+1e-9)/(scale+1e-9))**2
    ids = np.sort(np.argsort(bad,kind="stable")[-min(len(tm),256):])
    # Detect departures from this block's own distribution of healthy channels.
    med = np.median(bad)
    cutoff = max(0.025, med + 3*np.median(abs(bad-med)))
    result = []
    for signed in (True, False):
        before, order, flips = signed_assignment(mean, sd, tm, ts, ids, signed)
        replicates = [signed_assignment(m,s,tm,ts,ids,signed)[1:] for m,s in stats]
        accepted, exploratory, evidence = [], [], []
        for cyc in cycles(order, flips):
            raw = float(bad[ids[cyc]].mean())
            new = float(before[cyc,order[cyc]].mean())
            improvement = raw-new
            if raw <= cutoff or improvement < max(.01,.4*raw):
                continue
            exploratory.extend(cyc.tolist())
            if all(np.array_equal(q[cyc],order[cyc]) and np.array_equal(s[cyc],flips[cyc])
                   for q,s in replicates):
                accepted.extend(cyc.tolist())
                evidence.append(improvement)
        for locs, stable in ((accepted,True),(exploratory,False)):
            if not locs:
                continue
            k = np.array(sorted(locs))
            priority = (8.5 if stable else 4.5) + min(1.2,float(np.median(evidence or [0]))) + (.02 if signed else 0)
            can=proposed("BN input " + name + (" signed" if signed else " permutation"), name,
                         ids[k], ids[order[k]], flips[k],priority,stable,bias)
            if can:
                result.append(can)
    return result


def modules_and_pairs(info):
    mods = [(m["name"],m["type"]) for m in info["modules"]]
    shapes = {t["name"]:tuple(t["shape"]) for t in info["tensors"]}
    buffers = {b["name"] for b in info["buffers"]}
    affine = ("Linear","Conv1d","Conv2d","Conv3d")
    pairs = []
    for i,(name,typ) in enumerate(mods):
        if not typ.startswith("BatchNorm") or name+".running_mean" not in buffers or name+".running_var" not in buffers:
            continue
        prior = [g for g,t in mods[max(0,i-5):i] if t in affine and g+".weight" in shapes]
        if prior:
            pairs.append((prior[-1],name))
    if len(pairs)>72:
        pairs = [pairs[i] for i in np.linspace(0,len(pairs)-1,72,dtype=int)]
    return mods, shapes, pairs


def first_observations(info, read, snapshots, originals):
    mods, shapes, pairs = modules_and_pairs(info)
    # On architectures without normalization buffers, inspect representative internal producers.
    hidden = [n for n,t in mods if t in ("Linear","Conv2d") and n+".weight" in shapes][:-1]
    if len(hidden)>8:
        hidden=[hidden[i] for i in np.linspace(0,len(hidden)-1,8,dtype=int)]
    names = sorted({m for pair in pairs for m in pair} | set(hidden))
    if not names:
        return []
    data = [read(ids,names,True,True,False) for ids in snapshots]
    result = []
    for producer,norm in pairs:
        # Numeric agreement verifies the presumed graph edge on both batches.
        pre = norm+":in"
        out = producer+":out"
        if not all(pre+":mean" in d and out+":mean" in d and
                   d[pre+":mean"].shape == d[out+":mean"].shape and
                   all(np.allclose(d[pre+key],d[out+key],rtol=2e-4,atol=1e-6) for key in (":mean",":var"))
                   for d in data):
            continue
        n = producer+".weight"
        if shapes[n][0] != len(data[0][pre+":mean"]) or np.prod(shapes[n])>25_000_000:
            continue
        snapshots_bn = [(d[pre+":mean"],d[pre+":var"]) for d in data]
        bias = producer+".bias" if producer+".bias" in shapes else None
        result += norm_proposals(n,bias,snapshots_bn,originals(norm+".running_mean"),originals(norm+".running_var"))
    # A small signed-row hypothesis is exploratory. A silent unit is not by itself evidence of damage.
    for m in hidden:
        key=m+":out"
        if any(key+":mean" not in d for d in data):
            continue
        w=m+".weight"
        if shapes[w][0]!=len(data[0][key+":mean"]) or np.prod(shapes[w])>25_000_000:
            continue
        z=[-d[key+":mean"]/(np.sqrt(np.maximum(d[key+":var"],1e-12))+1e-6) for d in data]
        score=np.minimum(*z)
        limit=max(2.0,float(np.median(score)+3.5*np.median(abs(score-np.median(score)))))
        ids=np.argsort(-score)[:3]; ids=np.sort(ids[score[ids]>limit])
        if len(ids):
            item=proposed("inactive rows "+m,w,ids,ids,-np.ones(len(ids),int),2+min(.5,float(score[ids].mean())*.01),
                          False,m+".bias" if m+".bias" in shapes else None)
            if item: result.append(item)
    return result


def peer_norms(info, originals):
    """Only reuse a normalization-coordinate signature replicated by multiple peers."""
    mods, shapes, _ = modules_and_pairs(info)
    families = {}
    for n, typ in mods:
        w, b = n+".weight", n+".bias"
        if "Norm" not in typ or typ.startswith("BatchNorm") or w not in shapes or len(shapes[w])!=1:
            continue
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", n)
        families.setdefault((role,shapes[w]),[]).append(n)
    result=[]
    for (_,shape), names in families.items():
        if len(names)<4 or not 2<=shape[0]<=1024:
            continue
        names = names[:48]
        for n in names:
            other=[k for k in names if k!=n]
            keys=[".weight"]+([".bias"] if all(k+".bias" in shapes for k in names) else [])
            # Two independent groups of other blocks have to predict the same repair.
            vectors=lambda ns: np.column_stack([np.median([originals(k+t) for k in ns],axis=0) for t in keys])
            a, b, cur=vectors(other[::2]),vectors(other[1::2]),vectors([n])
            scale=np.sqrt(np.mean((a-a.mean(0))**2,axis=0))
            active=scale>1e-5
            if not active.any(): continue
            a,b,cur=[x[:,active]/scale[active] for x in (a,b,cur)]
            if np.mean((a-b)**2)>.05: continue
            residual=np.mean((cur-(a+b)/2)**2,axis=1)
            ids=np.sort(np.argsort(residual)[-min(len(cur),128):])
            maps=[]
            for anchor in (a,b):
                cost=np.mean((anchor[ids,None,:]-cur[None,ids,:])**2,axis=2)
                maps.append(linear_sum_assignment(cost)[1])
            order=maps[0]; use=[]
            for cyc in cycles(order,np.ones(len(order))):
                if not np.array_equal(order[cyc],maps[1][cyc]): continue
                raw=residual[ids[cyc]].mean()
                after=np.mean((cur[ids[order[cyc]]]-(a[ids[cyc]]+b[ids[cyc]])/2)**2)
                if raw>max(.3,12*np.median(residual)) and after<.08*raw: use.extend(cyc.tolist())
            if use:
                idx=np.array(sorted(use))
                can=proposed("replicated norm "+n,n+".weight",ids[idx],ids[order[idx]],np.ones(len(idx)),7.8,
                             True,n+".bias" if len(keys)==2 else None)
                if can: result.append(can)
    return result


def embedding_anchor(info, originals):
    mods, shapes, _=modules_and_pairs(info)
    out=[n+".weight" for n,t in mods if t=="Linear" and n.split(".")[-1] in ("lm_head","output_projection","embed_out")]
    embeds=[n+".weight" for n,t in mods if t=="Embedding"]
    result=[]
    for dst in out:
        for src in embeds:
            if dst not in shapes or src not in shapes or shapes[src]!=shapes[dst] or np.prod(shapes[dst])>25_000_000:
                continue
            left,right=originals(dst), originals(src)
            different=np.flatnonzero(np.any(left!=right,axis=1))
            if not 2<=len(different)<=min(384,max(2,len(left)//8)): continue
            # Majority bit identity is an internal anchor. Which side was damaged is ambiguous.
            def unique_map(a,b):
                keys={a[i].tobytes():i for i in different}
                if len(keys)!=len(different): return None
                match=[keys.get(b[i].tobytes()) for i in different]
                return None if any(k is None for k in match) or len(set(match))!=len(match) else match
            for n,a,b in ((dst,left,right),(src,right,left)):
                match=unique_map(a,b)
                if match is not None:
                    can=proposed("duplicated embedding correspondence "+n,n,different,match,np.ones(len(match)),6.5,False)
                    if can: result.append(can)
    return result


def color_targets(dev, objective, ids, shape):
    if objective=="denoising":
        return np.asarray(dev["eps"])[ids] if "eps" in dev else None
    if "images" not in dev: return None
    im=np.asarray(dev["images"])[ids]
    if im.ndim!=4: return None
    if im.shape[-1]==shape[1]: im=im.transpose(0,3,1,2)
    if im.shape[1]!=shape[1]: return None
    im=im.astype(float)/(255.0 if np.issubdtype(np.asarray(dev["images"]).dtype,np.integer) else 1.0)
    im=2.0*im-1.0  # Rhine scores reconstructions in [-1, 1].
    def interp(arr,n,axis):
        coords=np.clip((np.arange(n)+.5)*arr.shape[axis]/n-.5,0,arr.shape[axis]-1)
        low=coords.astype(int); high=np.minimum(low+1,arr.shape[axis]-1)
        weight=(coords-low).reshape([n if i==axis else 1 for i in range(arr.ndim)])
        return (1-weight)*np.take(arr,low,axis=axis)+weight*np.take(arr,high,axis=axis)
    return interp(interp(im,shape[2],2),shape[3],3)


def input_pairs(features, labels, name, weight):
    """Match class selectivity of measured input channels to class preference of readout columns.

    Compare two independent selectivity estimates. A high-consistency alternative still requires
    a charged paired evaluation as healthy readout columns can have similar class preferences.
    """
    classes,width=weight.shape
    if not 5<=classes<=128 or not 2<=width<=4096:
        return []
    observed=[np.bincount(y,minlength=classes) for y in labels]
    keep=np.flatnonzero(np.minimum(*observed)>=2)
    if len(keep)<5:
        return []
    def normalized(a):
        a=a-a.mean(axis=0,keepdims=True)
        return a/np.maximum(np.linalg.norm(a,axis=0,keepdims=True),1e-8)
    w=normalized(np.asarray(weight[keep],dtype=float))
    estimates=[normalized(np.stack([x[y==c].mean(axis=0) for c in keep])) for x,y in zip(features,labels)]
    similarity=np.minimum(*[(x*w).sum(0) for x in estimates])
    # Only suspicious columns enter the quadratic assignment check.
    idx=np.sort(np.argsort(similarity,kind="stable")[:min(160,width)])
    mats=[x[:,idx].T@w[:,idx] for x in estimates]
    improvements=[]
    for m in mats:
        diag=m.diagonal()
        improvements.append(m+m.T-diag[:,None]-diag[None,:])
    gain=np.minimum(*improvements)
    np.fill_diagonal(gain,-np.inf)
    choices=np.argsort(-gain,axis=1)[:,0]
    pairs=sorted(((float(gain[i,j]),i,int(j)) for i,j in enumerate(choices)
                  if j>i and choices[j]==i and gain[i,j]>.55
                  and min(min(m[i,j],m[j,i]) for m in mats)>.15),reverse=True)
    if not pairs:
        return []
    def proposal(subset,priority):
        ids=[int(idx[c]) for _,i,j in subset for c in (i,j)]
        mates=[a for j in range(0,len(ids),2) for a in (ids[j+1],ids[j])]
        patch=remap(name,ids,mates,np.ones(len(ids),int),axis=1)
        return Candidate("readout input-column correspondence "+str(len(subset)),(patch,),priority,False)
    out=[proposal([pair],4.65-.07*j) for j,pair in enumerate(pairs[:2])]
    if len(pairs)>1: out.insert(0,proposal(pairs[:3],4.8))
    return out


def terminal_proposals(info, dev, slices, read, originals, score_search=False):
    mods, shapes, _=modules_and_pairs(info)
    objective=info["objective"]
    nclass=info.get("num_classes") if objective=="classification" else info.get("vocab_size")
    if objective in ("classification","lm"):
        if not nclass: return []
        options=[n for n,t in mods if t=="Linear" and shapes.get(n+".weight",(0,))[0]==nclass]
        if not options: return []
        head=options[-1]; w=head+".weight"
        if np.prod(shapes[w])>25_000_000: return []
        b=head+".bias" if head+".bias" in shapes else None
        seq = int(dev["input_ids"].shape[1]) if objective=="lm" else 1
        max_rows=max(1,min(512, 12_000_000//max(1,seq*(int(nclass)+shapes[w][1]))))
        features,labels,head_inputs=[],[],[]
        for batch in slices:
            ids=batch[:max_rows]
            d=read(ids,[head],True,False,False)
            raw=d.get(head+":out"); x=d.get(head+":in")
            if raw is None or x is None: return []
            if objective=="lm":
                y=np.asarray(dev["input_ids"])[ids,1:]
                if x.ndim!=3 or x.shape[1]-1!=y.shape[1]: return []
                raw=raw[:,:-1]
                x=x[:,:-1]
            else:
                y=np.asarray(dev.get("labels",[]))[ids]
                if raw.ndim!=2 or y.ndim!=1: return []
            z=raw.reshape(-1,raw.shape[-1]); y=y.reshape(-1)
            if z.shape[0]!=len(y) or z.shape[1]!=nclass: return []
            features.append(z-(originals(b) if b else 0)); labels.append(y)
            if score_search and 5<=nclass<=128 and x.shape[-1]<=4096:
                head_inputs.append(x.reshape(-1,x.shape[-1]))
        out=head_proposals(features,labels,w,b,is_lm=objective=="lm")
        if len(head_inputs)==2:
            out+=input_pairs(head_inputs,labels,w,originals(w))
        return out
    if objective not in ("reconstruction","denoising"): return []
    heads=[n for n,t in mods if t=="Conv2d" and n+".weight" in shapes and shapes[n+".weight"][0] in (2,3,4,6,8)]
    if not heads: return []
    name=heads[-1]; w=name+".weight"; b=name+".bias" if name+".bias" in shapes else None
    matrices=[]
    for bucket in slices:
        ids=bucket[:min(16,len(bucket))]
        d=read(ids,[name],False,False,True); prediction=d.get("outputs"); layer=d.get(name+":out")
        if prediction is None or prediction.ndim!=4 or layer is None or layer.ndim!=4: return []
        width=prediction.shape[1]
        if layer.shape[1]<width or layer[:,:width].shape!=prediction.shape or not np.allclose(layer[:,:width],prediction,atol=1e-5,rtol=1e-4): return []
        y=color_targets(dev,objective,ids,prediction.shape)
        if y is None or y.shape!=prediction.shape: return []
        obs=prediction.transpose(1,0,2,3).reshape(width,-1).astype(float)
        target=y.transpose(1,0,2,3).reshape(width,-1).astype(float)
        diff = ((target[:,None,:]-obs[None,:,:])**2).mean(2)
        rev = ((target[:,None,:]+obs[None,:,:])**2).mean(2)
        matrices.append((diff,rev))
    maps=[]
    for cp,cm in matrices:
        costs=np.minimum(cp,cm); order=linear_sum_assignment(costs)[1]; ids=np.arange(len(order))
        signs=np.where(cm[ids,order]<cp[ids,order],-1,1)
        maps.append((order,signs))
    order,signs=maps[0]; good=[]
    for cyc in cycles(order,signs):
        if not all(np.array_equal(order[cyc],o[cyc]) and np.array_equal(signs[cyc],s[cyc]) for o,s in maps): continue
        if all(np.minimum(cp,cm)[cyc,order[cyc]].sum()<.8*cp[cyc,cyc].sum() for cp,cm in matrices):
            good.extend(cyc.tolist())
    if not good: return []
    ids=np.array(sorted(good))
    can=proposed("output image-channel assignment "+name,w,ids,order[ids],signs[ids],8.1,True,b)
    return [can] if can else []
