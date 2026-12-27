-------------------------- MODULE flow --------------------------
(* Short TLA+ sketch of the short video QA pipeline.

   Flow: render, then the QA gates (cinematic-clean quality gate, bleep check,
   nudity gate) and the caption guard, then either BLOCKED or
   READY_FOR_HUMAN_APPROVAL. A plan that passes still needs a signed human
   approval before a dry-run dispatch check. Nothing auto-posts: there is no
   publish, schedule or upload action in this module.

   Check with:  java -cp tla2tools.jar tlc2.TLC flow.tla  *)

EXTENDS Integers

VARIABLES stage, quality, bleep, nudity, caption, approved, posted

vars == <<stage, quality, bleep, nudity, caption, approved, posted>>

Stages == {"Source", "Rendered", "QualityGate", "BleepCheck", "NudityGate",
           "CaptionGuard", "BLOCKED", "READY_FOR_HUMAN_APPROVAL",
           "HumanApproved", "DryRunChecked"}

QualityResults == {"pending", "pass", "fail"}
(* "error" means the scan could not run (missing model, ffmpeg failure). *)
NudityResults  == {"pending", "PASS", "BLOCK", "REVIEW", "error"}
CaptionResults == {"pending", "pass", "violation"}

AllPassed == quality = "pass" /\ bleep = "pass" /\ nudity = "PASS" /\ caption = "pass"

TypeOK ==
  /\ stage \in Stages
  /\ quality \in QualityResults
  /\ bleep \in QualityResults
  /\ nudity \in NudityResults
  /\ caption \in CaptionResults
  /\ approved \in BOOLEAN
  /\ posted = 0

(* Safety: nothing is ever posted by the pipeline. *)
InvNothingPosted == posted = 0

(* Safety: a clip is ready for approval only if every gate passed. *)
InvReadyImpliesAllGatesPassed ==
  stage \in {"READY_FOR_HUMAN_APPROVAL", "HumanApproved", "DryRunChecked"} => AllPassed

(* Safety: any failed gate, and any nudity result other than PASS, blocks. *)
InvFailuresBlock ==
  (quality = "fail" \/ bleep = "fail" \/ caption = "violation"
     \/ nudity \in {"BLOCK", "REVIEW", "error"}) => stage = "BLOCKED"

(* Safety: approval and the dry-run check need a recorded human approval. *)
InvApprovalIsHuman == stage \in {"HumanApproved", "DryRunChecked"} => approved

Init ==
  /\ stage = "Source"
  /\ quality = "pending"
  /\ bleep = "pending"
  /\ nudity = "pending"
  /\ caption = "pending"
  /\ approved = FALSE
  /\ posted = 0

Render ==
  /\ stage = "Source"
  /\ stage' = "Rendered"
  /\ UNCHANGED <<quality, bleep, nudity, caption, approved, posted>>

StartQualityGate ==
  /\ stage = "Rendered"
  /\ stage' = "QualityGate"
  /\ UNCHANGED <<quality, bleep, nudity, caption, approved, posted>>

QualityResult ==
  /\ stage = "QualityGate"
  /\ \/ /\ quality' = "pass" /\ stage' = "BleepCheck"
     \/ /\ quality' = "fail" /\ stage' = "BLOCKED"
  /\ UNCHANGED <<bleep, nudity, caption, approved, posted>>

BleepResult ==
  /\ stage = "BleepCheck"
  /\ \/ /\ bleep' = "pass" /\ stage' = "NudityGate"
     \/ /\ bleep' = "fail" /\ stage' = "BLOCKED"
  /\ UNCHANGED <<quality, nudity, caption, approved, posted>>

NudityResult ==
  /\ stage = "NudityGate"
  /\ \/ /\ nudity' = "PASS" /\ stage' = "CaptionGuard"
     \/ /\ nudity' \in {"BLOCK", "REVIEW", "error"} /\ stage' = "BLOCKED"
  /\ UNCHANGED <<quality, bleep, caption, approved, posted>>

CaptionResult ==
  /\ stage = "CaptionGuard"
  /\ \/ /\ caption' = "pass" /\ stage' = "READY_FOR_HUMAN_APPROVAL"
     \/ /\ caption' = "violation" /\ stage' = "BLOCKED"
  /\ UNCHANGED <<quality, bleep, nudity, approved, posted>>

HumanApproves ==
  /\ stage = "READY_FOR_HUMAN_APPROVAL"
  /\ stage' = "HumanApproved"
  /\ approved' = TRUE
  /\ UNCHANGED <<quality, bleep, nudity, caption, posted>>

HumanRejects ==
  /\ stage = "READY_FOR_HUMAN_APPROVAL"
  /\ stage' = "BLOCKED"
  /\ UNCHANGED <<quality, bleep, nudity, caption, approved, posted>>

DryRunCheck ==
  /\ stage = "HumanApproved"
  /\ approved
  /\ stage' = "DryRunChecked"
  /\ UNCHANGED <<quality, bleep, nudity, caption, approved, posted>>

(* Terminal states stay put. *)
Stay ==
  /\ stage \in {"BLOCKED", "DryRunChecked"}
  /\ UNCHANGED vars

Next ==
  \/ Render \/ StartQualityGate \/ QualityResult \/ BleepResult
  \/ NudityResult \/ CaptionResult \/ HumanApproves \/ HumanRejects
  \/ DryRunCheck \/ Stay

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* Liveness: every clip ends BLOCKED or READY_FOR_HUMAN_APPROVAL (or later). *)
LiveReachesDecision ==
  <>(stage \in {"BLOCKED", "READY_FOR_HUMAN_APPROVAL", "HumanApproved", "DryRunChecked"})

THEOREM Safety ==
  Spec => [](TypeOK /\ InvNothingPosted /\ InvReadyImpliesAllGatesPassed
             /\ InvFailuresBlock /\ InvApprovalIsHuman)
=============================================================================
