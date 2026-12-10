"""No-LLM direct diagnosis and explicitly score-driven experimental optimizer for Rhine v1."""
import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
import time

import numpy as np

from patches import Candidate, Patches, combine
from proposals import first_observations, terminal_proposals, peer_norms, embedding_anchor
from repair_search import search


class BudgetStop(Exception):
    pass


def spread(items,n):
    return items if len(items)<=n else items[np.linspace(0,len(items)-1,n,dtype=int)]


def paired_sign_pvalue(wins, losses):
    """One-sided exact sign test, conditional on the number of discordant pairs."""
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def run(api, mode="zo", seed=1, max_passes=50, log_file=None, confirmation_rule="two_se"):
    if mode not in ("direct","zo","fixed") or not 1<=max_passes<=50:
        raise ValueError("Mode or pass cap outside supported values")
    if confirmation_rule not in ("two_se", "exact"):
        raise ValueError("Unknown classification confirmation rule")
    info=api.info
    locked_classifier = mode == "zo" and info["objective"] == "classification"
    usage=api.usage()
    start=usage["forward_passes_used"]
    ceiling=min(usage["forward_passes_max"],max_passes)
    cap=min(int(usage["max_edit_params"]),int(.03*info["total_params"]))
    if usage["edited_params"]!=0 or start:
        raise ValueError("Start a fresh episode for each seed and method")
    store=Patches(api,cap)
    history=[]
    def record(event_name,**data):
        event=dict(event=event_name,**data)
        history.append(event)
        if log_file is not None:
            with Path(log_file).open("a") as f: f.write(json.dumps(event,allow_nan=False)+"\n")
    last=usage
    def remaining():
        return ceiling-int(last["forward_passes_used"])
    reserve_seconds=9.0
    def budget():
        nonlocal last
        last=api.usage()
        if remaining()<=0 or last.get("time_remaining_sec",float("inf"))<reserve_seconds:
            raise BudgetStop()
    def advance(request):
        nonlocal last
        budget()
        t0=time.monotonic()
        summary,arrays=api.forward(request)
        last=summary.get("usage") or api.usage()
        record("forward",number=last["forward_passes_used"],kind=request["type"],
               model=request["model"],examples=request["examples"],modules=request.get("modules",[]),
               paired=summary.get("paired"),elapsed=round(time.monotonic()-t0,4))
        return summary,arrays
    best=()
    picked=()
    reason="completed"
    def install(parts):
        nonlocal reserve_seconds
        t=time.monotonic()
        store.install(parts)
        reserve_seconds=max(reserve_seconds,3*(time.monotonic()-t)+3)
    def validated_install(parts):
        budget()
        install(parts)
    def read(ids,modules,inputs,reduce,outputs):
        request=dict(type="read",model="edited" if store.active else "original",
                     examples=list(map(int,ids)),modules=modules,module_inputs=inputs,outputs=outputs)
        if reduce: request["reduce"]="channel_stats"
        return advance(request)[1]
    def feasible_group(candidates):
        parts=combine(candidates)
        return parts if store.fits(parts) else None
    def strong(candidates):
        selected=[]; occupied=set()
        for cand in sorted(candidates,key=lambda c:-c.priority):
            keys={p.name for p in cand.parts}
            if cand.structural and not keys.intersection(occupied) and feasible_group(selected+[cand]) is not None:
                selected.append(cand); occupied.update(keys)
        return selected
    record("start",mode=mode,seed=seed,cap=ceiling,parameter_cap=cap,objective=info["objective"])
    try:
        dev=api.development()
        n=int(info["dev_examples"])
        if n<10 or remaining()<2:
            raise BudgetStop()
        split=np.random.default_rng(seed).permutation(n)
        diag,screen,early,confirm=np.split(split,[int(.4*n),int(.65*n),int(.825*n)])
        # Reserve a single holdout *before* generating or scoring any proposals.
        holdout = spread(split[int(.65*n):], 256) if locked_classifier else None
        d0,d1=np.array_split(spread(diag,min(384,len(diag))),2)
        screen,early,confirm=[spread(s,min(256,len(s))) for s in (screen,early,confirm)]
        static=peer_norms(info,store.original)
        if mode!="direct": static+=embedding_anchor(info,store.original)
        candidates=list(static)
        if remaining()>=4:
            candidates+=first_observations(info,read,[d0,d1],store.original)
        anchors=strong(candidates)
        provisional=combine(anchors)
        if provisional: validated_install(provisional)
        if remaining()>=3:
            candidates+=terminal_proposals(info,dev,[d0,d1],read,store.original,score_search=mode!="direct")
        install(())
        primaries=strong(candidates)
        direct=combine(primaries)
        options=[]
        if direct: options.append(Candidate("joint structural matches",direct,100,True))
        options.extend(sorted(candidates,key=lambda c:-c.priority))
        short=[]; seen=set()
        for c in options:
            parts=feasible_group([c])
            if not parts or parts in seen: continue
            seen.add(parts); short.append(c)
            if len(short)==8: break
        record("proposals",candidates=[dict(label=c.label,structural=c.structural,
                changes=[dict(tensor=o.name,to=list(o.dst),source=list(o.src),sign=list(o.signs),axis=o.axis) for o in c.parts])
                for c in short],direct=[c.label for c in primaries])
        gapinfo=info.get("reference_scores") or {}
        gap=abs(gapinfo.get("reference_network_test_score",1)-gapinfo.get("this_network_test_score",0))
        scale=gap if np.isfinite(gap) and gap>1e-6 else 1.
        def measure(parts,indices):
            validated_install(parts)
            s=advance(dict(type="evaluate",model="both",examples=list(map(int,indices))))[0]
            pair=s["paired"]; g=pair.get("difference_edited_minus_original"); e=pair.get("standard_error")
            if g is None or e is None or not np.isfinite([g,e]).all(): return 0.,0.,False,{}
            high=(info["objective"] in ("classification","denoising","reconstruction") and
                  s["edited"]["score"]>=1.-1e-8 and g>2*e)
            return float(g/scale),float(e/scale),bool(high),pair
        if mode=="direct":
            if direct:
                g,e,_,_=measure(direct,confirm)
                if g>2*e: best=direct
                record("direct_confirmation",gain=g,se=e,accepted=bool(best))
            else: reason="no replicated structural proposal"
        elif short and remaining()>=(2 if locked_classifier else 4):
            states={():()}; distinct={()}
            for size in (1,2,3):
                for subset in combinations(range(len(short)),size):
                    parts=feasible_group([short[i] for i in subset])
                    if parts is not None and parts not in distinct:
                        states[subset]=parts; distinct.add(parts)
            screen_ceiling={}
            def scored(subset):
                g,e,high,_=measure(states[subset],screen)
                screen_ceiling[subset]=high
                return g,e
            def check_early(subset,g,e):
                nonlocal best
                if not screen_ceiling.get(subset): return None
                g,e,good,_=measure(states[subset],early)
                if good: best=states[subset]
                record("early_confirmation",gain=g,se=e,accepted=good)
                return good
            best_lower=0.
            def confirmation(subset):
                nonlocal best,best_lower
                g,e,_,_=measure(states[subset],confirm)
                if g-2*e>best_lower:
                    best_lower=g-2*e; best=states[subset]
                return g,e
            available=remaining()
            if locked_classifier:
                run_search=search(len(short),states.__contains__,scored,None,seed=seed,
                                  nominate_first=screen_ceiling.__getitem__,max_dev_calls=min(40,available-1))
                finalist=run_search["selected"]
                if finalist:
                    stage="first_ceiling" if run_search["stopped_early"] else "best_screen"
                    # Record nomination before the holdout is consulted. A rejected
                    # nominee ends this episode with identity; no second look.
                    record("nomination",edits=finalist,stage=stage)
                    gain,se,_,pair=measure(states[finalist],holdout)
                    wins,losses=pair.get("wrong_to_right"),pair.get("right_to_wrong")
                    valid_counts=(isinstance(wins,int) and isinstance(losses,int) and
                                  min(wins,losses)>=0 and wins+losses<=len(holdout))
                    p=paired_sign_pvalue(wins,losses) if valid_counts else None
                    accepted=(gain>2*se if confirmation_rule=="two_se" else
                              gain>0 and p is not None and p<=.05)
                    result=dict(edits=finalist,stage=stage,examples=len(holdout),gain=gain,se=se,
                                wins=wins,losses=losses,p_exact=p,rule=confirmation_rule,accepted=accepted)
                    record("locked_confirmation",**result)
                    run_search.update(selected=finalist if accepted else (),confirm_calls=1,confirmation=[result])
            else:
                nconf=min(4, max(2,available//8))
                run_search=search(len(short),states.__contains__,scored,confirmation,seed=seed,adaptive=mode=="zo",
                           early_check=check_early,max_dev_calls=min(40,available-nconf-1),max_confirm_calls=nconf)
            best=states[tuple(run_search["selected"])]
            record("controller",**run_search)
        else: reason="no feasible edit or insufficient calls"
        picked=best
    except BudgetStop:
        reason="budget reserve"; picked=best
    finally:
        # Restore the best independently confirmed patch or identity after a failed probe or timeout.
        install(best)
    final=api.usage()
    outcome=dict(status=reason,forwards=final["forward_passes_used"],edited_params=final["edited_params"],
                 chosen=[x.name for x in picked],time_used_sec=final.get("time_used_sec"))
    record("finish",**outcome)
    return outcome,history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["direct","zo","fixed"],default="zo")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--max-passes",type=int,default=50)
    p.add_argument("--confirmation-rule",choices=["two_se","exact"],default="two_se",
                   help="One-finalist paired confirmation for classification in zo mode")
    args=p.parse_args()
    from public_api import Rhine
    api=Rhine()
    out,_=run(api,args.mode,args.seed,args.max_passes,api.trace_path(),args.confirmation_rule)
    print(json.dumps(out))

if __name__=="__main__":
    main()
