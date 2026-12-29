"""Reproduce the review-branch checks on a trusted OS_Inference development checkout.

Launches CPU fixtures and the evidence replay only. Never discovers or runs live studies.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT/"docs/prefill/project-cycle2"
DATA = DOCS/"catalog.json"
REPLAY = ROOT/"scripts/project/second_review.sh"
RUNS = re.compile(rb"^Ran (\d+) tests? in ",re.M)
OK = re.compile(rb"^OK(?: \(skipped=(\d+)\))?\s*$",re.M)
PIN = re.compile(r"[a-f0-9]{64}")

# Only checked, offline entry points. Do not glob test files. A study may expose
# both a device collector and an offline replay from the same directory.
TOKEN_TESTS = """
PairedPilot/test_study.py
ActivationCheck/test_study.py
BackgroundCheck/test_study.py
ClockBuild/test_catalog.py
CombinedStop/test_review.py
Control8K/test_study.py
CorrectLatency/test_latency.py
CrossHistory/test_study.py
DistinctChatCheck/test_chain.py
DistinctChatCheck/test_study.py
EarlyRetrievalCheck/test_study.py
ListOrder/test_study.py
RetainedCheck/test_study.py
SharedKeysCheck/test_link.py
SharedKeysCheck/test_study.py
SharedPackedCheck/test_study.py
SharedReceiverCheck/test_study.py
TransferCancelCheck/test_study.py
WidthInventory/test_study.py
""".split()

FIXTURES = """
ActivationCounts/test_counts.py
AdaptiveLaunch/test_launch.py
AdmissionMetrics/test_audit.py
AdmissionProbe/test_probe.py
AgentQuality/test_join.py
ArithmeticRates/test_rates.py
BackendClocks/test_wire.py
BackendObserver/test_observer.py
BackendQuality/test_review.py
BackgroundRelease/test_check.py
BoundedRoute/test_route.py
ChatHandoff/test_study.py
ChatPriority/test_stage.py
ChatPriority/test_study.py
ChoiceMargin/test_study.py
ChunkDrain/test_chunk.py
ClockAccuracy/test_score.py
ClockBuild/test_guard.py
ClockLimit/test_limit.py
ColdAdmission/test_review.py
CompatibleOrder/test_order.py
CorrectThroughput/test_review.py
CriticalPath/test_probe.py
DecodeYield/test_stage.py
DecodeYield/test_study.py
DictionaryAudit/test_audit.py
EarlyRetrieval/test_review.py
FFNSkip/test_proof.py
FastFailure/test_diagnose.py
FollowUpCompile/test_follow.py
FreshArchitecture/test_panels.py
FreshElision/test_elision.py
FreshStrategy/test_prefix.py
FreshWork/test_pv.py
GeneratedHistory/test_study.py
HalfExact/test_probe.py
HistoryFragments/test_fragments.py
InterruptionBudget/test.py
KeyRegions/test_regions.py
LateReceiver/test_study.py
LateWarm/test_study.py
LaunchFootprint/test_footprint.py
LayerHistory/test_study.py
OlderKeys/test_study.py
RecoveryCriteria/test_criteria.py
FieldStability/test_review.py
FitOperand/test_fit_operand.py
LayerTurnover/check.py
LossIsolation/test_review.py
MatrixContiguous/test_probe.py
MatrixNext/test_probe.py
Maxima/test_maxima.py
MemoryObservations/test_review.py
MixedIssue/test_probe.py
MixedOperands/test_probe.py
NaturalState/test_natural.py
NextProjection/test_proof.py
OrderAttribution/test_review.py
OrderGuard/test_guard.py
Outcomes/test_catalog.py
Outcomes/test_follow.py
Outcomes/test_occupancy.py
Outcomes/test_interrupted.py
Outcomes/test_report.py
PackedDecision/test_decision.py
PairedPanels/test_panels.py
StaggeredAttention/test_stagger.py
PanelLocality/test_probe.py
PrecisionCrossover/test_review.py
PrecisionDecision/test_review.py
PrecisionJoin/test_review.py
PrefixDevice/test_probe.py
PrefixJoint/test_joint.py
PrivateService/test.py
PromptOverlap/test_probe.py
PromptPolling/test_polling.py
QualitySplit/test_split.py
QuestionPrecision/test_study.py
ReleaseReview/test_review.py
ReopenCost/test_review.py
ReservationTransition/check.py
RestoreBudget/test_budget.py
RestoreFit/test_stage.py
RestoreFitCheck/test_study.py
RestoreService/test_service.py
RouteEvidence/test_generate.py
RouteBudget/test_budget.py
RouteBudget/test_host.py
SharedAnswers/test_review.py
SharedAttribution/test_review.py
SharedKeys/test_ledger.py
SharedKeys/test_stage.py
SharedPacked/test_stage.py
SharedReceiver/test_stage.py
ShortLogits/test_probe.py
ShuffleReview/test_review.py
ShuffleRun/test_probe.py
SpeedFrontier/test_frontier.py
GateWork/test_gate.py
WriterHandoff/test_handoff.py
WriterTrial/test_study.py
ReadyRoute/test_ready.py
FirstTurnReady/test_ready.py
FirstTurnTrial/test_trial.py
BulkCritical/test_bulk.py
FreshPipeline/test_pipeline.py
RequestSchedule/test_schedule.py
EarlierValue/test_study.py
EarlierPanel/test_panel.py
OperandAttribution/test_review.py
MissAttribution/test_review.py
MissTrial/test_study.py
PanelStop/test_review.py
PairedHost/test_host.py
PairedCustody/test_custody.py
PairedPilot/test_verify.py
PairedPilot/test_panel.py
OlderCheck/test_review.py
RecallRepair/test_repair.py
RecallTrial/test_study.py
RecallReadback/test_check.py
ColumnSplit/test_split.py
MatrixParity/test_trial.py
Heterogeneous/test_decision.py
K16Cases/test_cases.py
SMEParity/test_fixture.py
RequestPath/test_path.py
RestoreChatPitch/test_pitch.py
BatchAdmission/test_step.py
OlderValues/test_study.py
StrictAttribution/test_review.py
StrictAttribution/test_panel.py
RestoreKeys/test_stage.py
RestoreKeyQuality/test_quality.py
RestoreKeyCheck/test_study.py
PanelReader/test_refusal.py
FollowUpSubmission/test_bound.py
RestorePitch/test_pitch.py
RestoreChunkMarks/test_marks.py
RestoreTile/test_tile.py
RestoreWitness/test_witness.py
RestoreChunkProbe/test_study.py
ForegroundReserve/test_reserve.py
KeyCorrection/test_check.py
LaunchAccounting/test_account.py
ReceiverDrain/test_refusal.py
GenerationInterrupt/test_study.py
RestoreOverlap/test_overlap.py
HistorySplit/test_study.py
SplitPanel/test_check.py
K32Completion/test_study.py
K32Completion/test_view.py
Pointwise/test_probe.py
AttentionSchedule/test_schedule.py
DeviceDecision/test_decision.py
DeviceMatrixPlan/test_probe.py
DeviceMatrixPlan/test_view.py
CrossChunkFFN/test_adjacent.py
TurnCommit/test_window.py
TurnCommitTrial/test_trial.py
LongHandoff/test_study.py
SessionPanels/test_check.py
SustainedLong/test_study.py
LiveBudget/test_budget.py
OrderRobustness/test_study.py
OrderRobustness/test_check.py
DigitChoice/test_study.py
DigitChoice/test_catalog.py
DigitAudit/test_review.py
CurrentRow/test_study.py
FitRead/test_stage.py
FitTrial/test_study.py
RecoveryPanels/test_check.py
WarmContinuity/test_review.py
RestoreCap/test_stage.py
RestoreCapCheck/test_study.py
LoadBound/test_load.py
PrivateWitness/test_receipt.py
PrivateDrain/test_probe.py
ClockPreflight/test_init.py
OverlapCeiling/test_ceiling.py
PipelinePriming/test_gate.py
RouteRegret/test_regret.py
StableScreen/test_release.py
StableScreen/test_step.py
CombinedSafety/test_guard.py
UnrelatedRepeat/test_study.py
ReceiverDrain/test_drain.py
SustainedChat/test_study.py
TailValues/test_study.py
TightCache/test_tight.py
TimedState/test_state.py
TransferCancel/test_stage.py
VectorOrder/test_order.py
VisibleCallback/test_review.py
WarmAnswers/test_review.py
WarmCompletion/test_review.py
WarmKeys/test_study.py
WarmParity/test_review.py
WordDecode/test_probe.py
""".split()


def manifest(engine,tokenizer):
    """Return source, arguments, expected bytes file, tokenizer import, unit suite."""
    for name in TOKEN_TESTS:
        extra=(DOCS/"excluded/c-screen-8192-01",) if name=="CombinedStop/test_review.py" else ()
        yield name,(*extra,"--tokenizer",tokenizer),None,True,True
    yield "InboxRetirement/test_check.py",(engine,),None,False,True
    yield "PairedDecode/test_pair.py",("--root",ROOT),None,False,True
    yield "OverlapAdmission/test_overlap.py",("--root",ROOT),None,False,True
    tail=DOCS/"evidence/w-generation-32704-01/data"
    yield "WarmQueueAudit/test_audit.py",("--tail",tail),None,False,True
    yield "WarmQueueAudit/audit.py",(tail,),"report.json",False,False
    restored=DOCS/"evidence/rc-32704-01/data"
    yield "RestorePeak/test_check.py",(restored,),None,False,True
    yield "RestorePeak/check.py",(restored,),"report.json",False,False
    for name in ("test_retirement.py","check.py"):
        yield "RetiringHistories/"+name,("--engine",engine/"Sources/OscillaEngine"),None,False,name.startswith("test")
    yield "CompatibleOrder/test_verify.py",("--engine",engine),None,False,True
    for source,target in (
        ("AgentQuality/join.py","report.json"),
        ("VectorOrder/order.py","report.json"),
        ("ArithmeticRates/rates.py","report.json"),
        ("NextProjection/proof.py","report.json"),
        ("Maxima/maxima.py","report.json"),
        ("CompatibleOrder/order.py","order.json"),
        ("RestoreAdmission/check.py","results.json"),
        ("WidthAdmission/check.py","results.json"),
        ("AdaptiveLaunch/replay.py","results.json"),
        ("FreshStrategy/prefix.py","report.json"),
        ("SpeedFrontier/frontier.py","report.json"),
        ("RouteBudget/counterexample.py","result.json"),
        ("RecoveryCriteria/criteria.py","report.json"),
        ("FieldStability/review.py","report.json"),
        ("GateWork/gate.py","report.json"),
        ("ReadyRoute/review.py","report.json"),
        ("BulkCritical/bulk.py","report.json"),
        ("FreshPipeline/pipeline.py","report.json"),
        ("RequestSchedule/schedule.py","report.json"),
        ("ColumnSplit/fixture.py","fixture.json"),
        ("ColumnSplit/split.py","split.json"),
        ("Heterogeneous/decision.py","report.json"),
        ("K16Cases/cases.py","summary.json"),
        ("RequestPath/path.py","report.json"),
        ("RestoreChatPitch/ledger.py","report.json"),
        ("BatchAdmission/audit.py","report.json"),
        ("StrictAttribution/review.py","report.json"),
        ("FollowUpSubmission/bound.py","report.json"),
        ("RestorePitch/pitch.py","report.json"),
        ("ForegroundReserve/reserve.py","report.json"),
        ("KeyCorrection/check.py","report.json"),
        ("LaunchAccounting/account.py","report.json"),
        ("RestoreOverlap/review.py","report.json"),
        ("RetiringHistories/replay.py","report.json"),
        ("CrossChunkFFN/adjacent.py","report.json"),
        ("DeviceDecision/decision.py","report.json"),
        ("LoadBound/load.py","report.json"),
        ("OverlapCeiling/ceiling.py","report.json"),
        ("RouteRegret/regret.py","report.json"),
        ("BoundedRoute/route.py","report.json"),
    ):
        yield source,(),target,False,False
    yield "InboxRetirement/check.py",("--run",engine),"report.json",False,False
    yield "CompatibleOrder/verify.py",("--engine",engine),"verify.json",False,False
    yield "BackgroundRelease/check.py",("--verify",engine),None,False,False
    for name in ("ReopenCost/review.py","RouteEvidence/generate.py"):
        yield name,("--check",),None,False,False
    for source in ("MemoryEnvelope/check.py","AdmissionMetrics/check.py","AdaptiveDispatch/check.py",
                   "CreatorRollback/check.py",
                   "CreatorOwner/check.py","TensorCustody/check.py",
                   "RestoreBudget/budget.py","LiveAdmission/check.py","PrefixDrain/check.py",
                   "WidthInventory/check_native.py","PrefixRegistry/check.py","PrefixBridge/check.py"):
        yield source,(),None,False,False
    for name in FIXTURES:
        yield name,(),None,False,Path(name).name.startswith("test")


def path(name):
    if not re.fullmatch(r"[A-Za-z0-9]+/[a-z0-9_]+\.py",name):
        raise ValueError("unexpected offline test name")
    p=ROOT/"Research"/("Project"+name)
    if not p.is_file() or p.resolve()!=p:
        raise ValueError("missing or redirected check "+name)
    return p


def counts(result,required):
    matches=RUNS.findall(result)
    positive=OK.findall(result)
    if not matches and not required:
        return 0,0,0
    if len(matches)!=1 or len(positive)!=1:
        raise ValueError("expected one completed unittest suite")
    n,skipped=int(matches[0]),int(positive[0] or 0)
    if n<=0 or skipped>n:
        raise ValueError("invalid test totals")
    return 1,n,skipped


def run(args,env):
    p=subprocess.run(args,cwd=ROOT,capture_output=True,env=env,check=False,
                     stdin=subprocess.DEVNULL,timeout=360)
    if p.returncode:
        for data in (p.stdout,p.stderr):
            print(data[-1800:].decode(errors="replace"),file=sys.stderr)
        raise ValueError(f"offline command exited with {p.returncode}")
    return p.stdout,p.stderr


def verify(pin,engine,tokenizer):
    if not PIN.fullmatch(pin) or sha256(DATA.read_bytes()).hexdigest()!=pin:
        raise ValueError("expected the independently recorded review catalog digest")
    if not tokenizer.is_file() or not (engine/"Sources/OscillaEngine").is_dir():
        raise ValueError("supply the local tokenizer and matching native development source")
    jobs=list(manifest(engine,tokenizer))
    names=[path(j[0]) for j in jobs]
    if len(set(names))!=len(names):
        raise ValueError("duplicate offline check")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
             PYTHON=sys.executable,TOKENIZER=str(tokenizer),PYTHONDONTWRITEBYTECODE="1")
    out,_=run(["bash",REPLAY,pin],env)
    print(out.decode().rstrip().splitlines()[-1],flush=True)
    suites=ran=skips=0
    for script,job in zip(names,jobs,strict=True):
        name,options,target,imports,unit=job
        flags=() if imports else ("-S",)
        try:
            out,err=run([sys.executable,"-I","-B",*flags,script,*options],env)
            if target and (script.parent/target).read_bytes()!=out:
                raise ValueError("reference output changed")
            if name=="LiveAdmission/check.py" and b"passed 285 host boundary checks" not in out.splitlines():
                raise ValueError("live admission checks incomplete")
            if name=="RetiringHistories/check.py" and out.splitlines()!=[
                    b"passed 285 host boundary checks",b"596 retirement checks"]:
                raise ValueError("private history retirement checks incomplete")
            s,n,k=counts(err+b"\n"+out,unit)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            raise ValueError(name+" failed") from exc
        suites+=s
        ran+=n
        skips+=k
        if k:
            print(f"{name} skipped {k} of {n}",flush=True)
    if sha256(DATA.read_bytes()).hexdigest()!=pin:
        raise ValueError("catalog changed during review")
    print(f"{suites} suites, {ran} total, {ran-skips} passed, {skips} skipped")
    print(f"{len(jobs)-suites} additional checks passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin",help="SHA-256 from the matching Review/README.md")
    parser.add_argument("--tokenizer",type=Path,required=True,help="local tokenizer.json")
    parser.add_argument("--engine",type=Path,default=ROOT.parent,help="matching development checkout")
    args=parser.parse_args()
    os.umask(0o077)
    verify(args.pin,args.engine.resolve(strict=True),args.tokenizer.resolve(strict=True))


if __name__=="__main__":
    main()
