"""Score frozen Portuguese ASR predictions with a single private reference read."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from audio_release_preflight import pinned, rows, under
from score_whisper_asr import accumulate, by_id, edits, paired, rates, tokens


ARMS={"base","token-mean","utterance-mean"}
FAILURES={"failed","missing","cap","timeout","cancelled","rejected"}


def fixed_cohort(view_path, view_sha, reference_path, reference_sha, count, groups, reference_policy=None):
    view=by_id(rows(pinned(view_path,view_sha)))
    reference=by_id(rows(pinned(reference_path,reference_sha)))
    speakers={str(item["speaker"]) for item in reference.values()}
    if (len(view)!=count or view.keys()!=reference.keys() or len(speakers)!=groups
            or any("text" in row or "speaker" in row for row in view.values())):
        raise ValueError("Prediction inputs are not an exact waveform-only independent cohort")
    if reference_policy is not None:
        excluded={str(x) for row in reference_policy.values() for x in row}
        if speakers & excluded:
            raise ValueError("Official scoring speakers overlap train or development")
    frozen={}
    for ident,item in reference.items():
        audio=view[ident]
        words=tokens(item["text"])
        if not words or audio["pcm_md5"]!=item["pcm_md5"] or not 0<audio["frames"]<=480000:
            raise ValueError("Reference or original audio identity is invalid")
        frozen[ident]={"speaker":str(item["speaker"]),"words":words,"source":audio}
    return frozen


def summarize(groups):
    counts=sum(groups.values(),Counter())
    return {**dict(counts),**rates(counts),"utterances":counts["utterances"],"failures":counts["failures"]}


def by_arm(cohort, predictions, view_sha):
    if predictions.keys()-cohort.keys():
        raise ValueError("Predictions include a foreign utterance")
    buckets=defaultdict(lambda:defaultdict(Counter))
    dispositions=Counter()
    for ident,item in cohort.items():
        prediction=predictions.get(ident)
        target=item["words"]
        guess,status=[],"missing"
        if prediction is not None:
            status=prediction["status"]
            if (prediction["view_sha256"]!=view_sha or prediction["pcm_md5"]!=item["source"]["pcm_md5"]
                    or status not in FAILURES|{"ok"}):
                raise ValueError("Predicted waveform, scope or disposition differs")
            if status=="ok":
                guess=tokens(prediction["text"])
                if not guess:
                    status="empty"
        dispositions[status]+=1
        chars="".join(target)
        outcomes=[edits(target,guess),edits(chars,"".join(guess))]
        denom=(len(target),len(chars))
        length="short" if len(target)<=25 else "medium" if len(target)<=40 else "long"
        frames=item["source"]["frames"]
        duration="le12s" if frames<=192000 else "12to16s" if frames<=256000 else "gt16s"
        for key in ("overall",length,duration):
            group=buckets[key][item["speaker"]]
            group["utterances"]+=1
            group["failures"]+=status!="ok"
            accumulate(buckets[key],outcomes,denom,item["speaker"])
    reports={kind:summarize(group) for kind,group in buckets.items()}
    speaker_rates={speaker:{**dict(row),**rates(row)} for speaker,row in buckets["overall"].items()}
    return buckets,dict(buckets=reports,speaker_results=speaker_rates,dispositions=dict(dispositions),
                        macro_speaker_wer=sum(row["wer"] for row in speaker_rates.values())/len(speaker_rates))


def decision(report, cohorts, threshold):
    base=report["token-mean"]["buckets"]
    candidate=report["utterance-mean"]["buckets"]
    if cohorts["token-mean"]["short"].keys()!=cohorts["utterance-mean"]["short"].keys():
        raise ValueError("Both arms must use the same independent speakers within the short subset")
    short_ci=paired(cohorts["token-mean"]["short"],cohorts["utterance-mean"]["short"],10000)["wer"]
    short_relative=(base["short"]["wer"]-candidate["short"]["wer"])/base["short"]["wer"] if base["short"]["wer"] else None
    protections={key:candidate["overall"][key] <= (1+threshold)*base["overall"][key] for key in ("wer","cer")}
    protections["failure_increase_at_most_1_point"]=(candidate["overall"]["failures"]-base["overall"]["failures"])/base["overall"]["utterances"]<=.01
    return {"relative_short_wer_improvement":short_relative,"paired_short_candidate_minus_control":short_ci,
            "passes_overall_protections":protections,
            "pass":short_relative is not None and short_relative>=threshold
                and short_ci["bootstrap_ci95"][1]<0 and all(protections.values())}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("view",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--view-sha",required=True)
    p.add_argument("--reference-sha",required=True)
    p.add_argument("--cohort",choices=("public-development","official-test"),required=True)
    p.add_argument("--group-exclusions",type=Path)
    p.add_argument("--group-exclusions-sha")
    p.add_argument("--predictions",nargs=3,action="append",required=True,metavar=("ARM","FILE","SHA256"))
    args=p.parse_args()
    project=args.project.resolve(strict=True)
    groups=None
    if args.cohort=="official-test":
        if not args.group_exclusions or not args.group_exclusions_sha:
            p.error("Bind original train/dev speaker IDs to the official-only authority")
        groups=json.loads(pinned(under(project,args.group_exclusions),args.group_exclusions_sha).read_bytes())
        if set(groups)!={"train","dev"} or len(set(map(str,groups["train"])))!=42 or len(set(map(str,groups["dev"])))!=10:
            raise ValueError("The fixed train and development group receipt differs")
    count,group_count=(871,10) if groups else (826,10)
    frozen=fixed_cohort(under(project,args.view),args.view_sha,under(project,args.reference),
                        args.reference_sha,count,group_count,groups)
    grouped,report,pins={},{},{}
    for name,path,pin in args.predictions:
        if name not in ARMS or name in report:
            p.error("Supply each allowed arm once")
        grouped[name],report[name]=by_arm(frozen,by_id(rows(pinned(under(project,path),pin))),args.view_sha)
        pins[name]=pin
    if args.cohort=="official-test" and report.keys()!=ARMS:
        p.error("Evaluate all three distinct official arms together")
    result=dict(cohort=args.cohort,planned=count,speakers=group_count,view_sha256=args.view_sha,
                private_reference_sha256=args.reference_sha,predictions_sha256=pins,arms=report)
    if report.keys()==ARMS:
        result["paired_result"]=decision(report,grouped,.05)
        result["passes_official_scope_threshold"]=args.cohort=="official-test" and result["paired_result"]["pass"]
    target=under(project,args.output.parent)/args.output.name
    with target.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
