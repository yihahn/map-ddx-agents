from pathlib import Path

# v3 (2026-11-26): a copy of prompts_v2.py (v2.9, frozen, it produced the 11-25 full run) with the rule changes listed
# under PROMPT_VERSION below; prompts_v2.py itself is unchanged.
# Input: none (the style example is read from a local file). Output: the prompt preambles of the Narrative v3 step —
# REASON_RULES for the structured reason pass over the full record and pipeline output, WRITE_RULES for the six-
# paragraph bedside write-up — and style_example(), the clinician-approved narrative of one patient that the write
# pass sees as an example of voice and structure only. Both rule texts are disease-agnostic: they speak of criterion
# categories, record evidence, time course, treatments and tests in general and never of a particular disease, drug,
# organ or exposure; per-patient content arrives in the material appended after them. The example is patient-
# derived, so it lives under output/ (local only) and the patient it describes is never a generation target.

# The brief 개조식 rendering of the clinician's PT07 narrative (style_example_PT07.md), made for v2.4.
STYLE_EXAMPLE_PATH = Path(__file__).resolve().parent / "output" / "style_example_PT07_brief.md"

# Bumped on every rule change so a run directory's 04_checks.json says which rules produced it.
# v2.1 (2026-11-10, after the first PT09 probe): ranks 4-10 carry one or two points and no mechanism or caveat;
# the write pass states each value once, does not restate a fact across paragraphs, keeps paragraphs 2-4 to four
# to six sentences and paragraph 5 to one sentence per candidate, and ends each top paragraph with a plain verdict.
# v2.2 (2026-11-11, after the v2.1 PT09 probe): a back-reference is a plain noun phrase, not a demonstrative on every
# repeated noun; a value that changed over time is cited at the time point that bears on the claim.
# v2.3 (2026-11-11, after step 3 round 1 on the five dev cases): no forced decisive test for a top candidate the
# record already establishes; a fold needs one hypothesis, not one category, and every point of the entry must hold
# for each folded member; the write pass never lists folded names; one fact or judgement per sentence; a negative
# is said only where the record documents the result, a test not done is said as not done.
# v2.4 (2026-11-11, after step 3 round 2): the write pass produces a 개조식 note — label line plus "- " lines, one idea per
# line, line counts per block — from a brief 개조식 example; a decisive test shared with an earlier candidate is specified
# once and referred back to by rank and short name;
# ranks 4-10 carry at most two tests; the reasoning's wording is never copied, every line is written anew in Korean.
# v2.5 (2026-11-12, after step 3 round 3, user's verdict): a back-reference is the bare noun phrase with no marker word
# (같은/그/위의/해당) in front; lower line caps (핵심 소견 4, top blocks the five labelled lines, 4~10위 one line with at most
# two facts, 관리 주의 3); 관리 주의 tells the record's own plan (기록 계획:) from this note's proposal (제안:).
# v2.6 (2026-11-12, user's decision): every "- " line that states a patient fact ends with its sources in one bracket
# ([E12, D3]); code turns them into footnotes that link to a record page (date, file, quoted line, anchor).
# v2.7 (2026-11-13, user's decision): the reason pass cites the evidence line [E#] that quotes a fact before the
# document, [V] only for what the vignette alone states, and every source a claim rests on — no cap on the footnotes
# a line carries. The citation check (verify_v2) and repair (repair_v2) run after the write pass (run_v2 --check).
# v2.8 (2026-11-13, user's decisions): hospital days are written 입원 N일차 and a time label covers every value after it
# on the line (a series over several days carries its span or each value its own day); a NEW entry of the reasoning
# must be as specific as the listed candidates, never a category that contains one. Code side (same day): the verifier
# runs its fast pass twice, adds the evidence lines of a cited document that quote the line's values or terms and
# drops those it judges unsupported, and a repaired line is kept with a mark when only facts of the writer's line
# stay unsupported; the word-overlap rule was dropped.
# v2.9 (2026-11-13, user's decision): a value measured before admission never stands under an 입원 N일차 label — it is
# written apart with its own time word (입원 전 …) or the series starts with the admission-day value; the v2.8 PT05 key
# findings had put a pre-admission maximum under a 입원 1~12일차 span.
# v3.0 (2026-11-26, user's decision after the 11-25 full run on nine patients): (1) the ranking holds causes — a
# candidate that names a state, an organ injury or a complication a higher-ranked candidate would itself produce
# leaves the ranking and is named as that entry's consequence (consequence_ids, written as a 동반: line), a candidate
# that names a different cause is never folded into another entry, and "exactly ten" became "up to ten distinct
# hypotheses" (PT10: Sepsis, SICM, ATN, DIC and meningoencephalitis held ranks 2-6, Parechovirus and HHV-6 were folded
# into the enterovirus entry; the 11-23 PT10 run padded to ten with a repeated candidate); (2) a pending result or a
# test not done is not a point against — 반대 says 기록상 반대 소견 없음 when the record holds none (PT03 "RUCAM 미산정",
# PT10 "PCR 미보고"); (3) when the top candidate's usual cause or trigger is not established — or rests only on the
# patient's own denial — the reasoning names the history to retake or the test that finds it (PT04 smoking denied by
# report, PT01 rhabdomyolysis of unknown cause called "추가 검사 불필요").
# v3.1 (2026-11-26, after the v3.0 PT03 test): a finding the record does not mention is written <finding> 기록 없음,
# not 부재 — the v3.0 writer wrote "림프절 종대 부재" for unmentioned findings, the check found no source and the repair
# deleted them, leaving 4~10위 lines with no point against (Sarcoidosis) or only a test not done (Kimura "IgE 측정
# 미시행"); a test not done never holds a 4~10위 candidate down.
# v3.2 (2026-11-27, after the v3.1 run on eight patients): a documented state whose cause the record does not
# establish is the working diagnosis and stays ahead of candidate causes the record does not support — under "the
# ranking holds causes" the PT01 reasoning moved Rhabdomyolysis (the final diagnosis, cause unknown) to rank 4 as
# "a resulting state, not a causal diagnosis" and put Uremic Myopathy first.
# v3.3 (2026-11-27, after the v3.2 reruns on five patients): the search for an unestablished cause of the rank 1
# diagnosis has its own field, open_cause (rule 10), written into the 판단 line, and a cause the record does not
# establish is never written as the cause — the v3.2 PT01 reasoning ranked Rhabdomyolysis first again but wrote Uremic
# Myopathy and vitamin D deficiency into its mechanism as the cause and proposed a muscle biopsy (final diagnosis:
# cause unknown; v2.9 had named no cause). As a sentence inside rule 10 and the ranking paragraph the search was never
# written (v3.0-v3.2: PT01, PT04 smoking history; a first v3.3 wording, still prose, removed the asserted cause but
# named no search). A consequence is what the entry itself produces: that first v3.3 run listed Uremic Myopathy,
# Secondary Hyperparathyroidism and Renal Osteodystrophy as consequences of Rhabdomyolysis. Code side, same day
# (verify_v3, repair_v3): the final sentence of a 4~10위 line counts as a proposed test only when the reasoning names a
# test for that candidate, and a ranked diagnosis named in any line is not a fact.
# v3.4 (2026-11-28, after the v3.3 run on eight patients and reason-pass repeats, 4 per version, on PT11, PT10, PT01):
# rank 1 matched the final diagnosis in 6 of 8 v3.3 notes, and over the repeats in 16 of 24 v3.3 reasonings against 12
# of 14 under v3.2; v2.9 also missed PT11 once in 4. One reasoning is one sample, so run_v3 --vote takes several and
# keeps the one whose rank 1 most of them share. REASON_RULES and the Reasoning schema are the v3.2 text again, so the
# search for an open cause no longer sits inside the ranking prompt: it is a call of its own on the chosen rank 1
# (CAUSE_RULES, passes_v3.cause). Its status field also ends two v3.3 faults: open_cause filled with a sentence saying
# no search is needed (PT01), and 원인 미확정 written by the writer for a candidate not marked so (PT05).
# v3.5 (2026-11-29, after the v3.4 run on eight patients): the cause call marked the cause open for 7 of 8, wrongly for
# PT06 (the drug the diagnosis itself names) and PT10, and the same PT06 reasoning had come back `established` in the
# test before the run — one call is one sample, so passes_v3.cause now asks three times and the cause is open only when
# most calls say so. The writer carried 원인 미확정 into the 판단 lines of ranks 2 and 3 (PT09, PT10, PT11), so the
# phrase is no longer in WRITE_RULES or in the writer's material: code appends it to the 판단 line of rank 1
# (passes_v3.mark_open_cause). The 기전 and 판단 bullets of WRITE_RULES are the v3.2 text again.
PROMPT_VERSION = "v3.5"


def style_example() -> str:
    return STYLE_EXAMPLE_PATH.read_text(encoding="utf-8").strip()


REASON_RULES = """You are a specialist physician preparing the differential diagnosis of ONE patient for a colleague who
knows the chart. You receive:
- [V] the clinical vignette and [D#] every medical record document in full, in date order;
- [C#] candidate diagnoses an earlier pipeline proposed and verified against published diagnostic criteria, most
  supported first. For each: where it came from, its criteria with their category and what the record showed for
  each ([E#] quoted lines with the document they come from; "not verified" when the record has no matching entry),
  how far each published criteria set is met, and the workup still open;
- [X#] candidates the pipeline declined because a necessary or precondition criterion was judged refuted.

The candidate list is the universe you rank. Candidates that name the same hypothesis, or a subtype of another,
are one entry under the broader name: candidate_id is the folded member whose listed name is the broadest, name is
that broader name (one diagnosis name, never a list of members), and grouped_ids lists the other folded ids.
Candidates that share only a category — an infection, a drug reaction, an autoimmune disease — are not one
hypothesis. Fold a candidate only when every point made for the entry holds for it as well; a point is never
written for a member its fact does not support. You may add a diagnosis that is not in the list only when a
specific finding in the record points to it and no listed candidate covers it; such an entry has candidate_id
NEW, carries its name, and is recorded as an addition. A NEW entry names one diagnosis as specific as the listed
candidates: a category that contains a listed candidate — an exposure, an infection, an autoimmune disease — is not
a new hypothesis; rank the listed candidate instead.

The ranking holds causes. A candidate that names a state, an organ injury or a complication that a higher-ranked
entry would itself produce — shock, an organ failure, a coagulopathy, an organ's dysfunction or inflammation that the
higher entry's mechanism explains — is not a competing hypothesis: leave it out of the ranking and list its id in
that entry's consequence_ids. A candidate that names a different cause — another pathogen, another drug or toxin,
another disease — is never folded into another entry and never listed as its consequence, even when both share a
category; it keeps its own entry. A state or syndrome the record documents is not ranked below a candidate merely
because that candidate could cause it: when the record supports no candidate cause beyond its ability to produce the
state — no documented exposure, no specific result, no time course or combination of findings that the cause alone
ties together — the state is the working diagnosis, keeps its rank ahead of those candidate causes, and its decisive
test names the search for the cause. It is listed as a consequence only of an entry the record supports in that way.
Every candidate id appears at most once in the whole ranking, as candidate_id, in grouped_ids or in consequence_ids.

How to weigh the material:
1. A refuted necessary or precondition criterion excludes a candidate. An unverified criterion never counts
   against it. A refuting result counts only if the method actually measured that criterion with adequate
   sensitivity; otherwise the criterion is unverified and the candidate stays in the ranking.
2. One confirmed criterion tagged specific, sufficient or necessary outweighs any number of nonspecific ones.
   Many nonspecific hits do not make a candidate likely.
3. Read every finding against time: when it appeared, how it changed, and which treatments and events preceded
   it. A finding that moves against the expected effect of a treatment already given, or an event whose timing
   fits one candidate's mechanism and not another's, outweighs a static finding.
4. A candidate becomes convincing when one mechanism of it explains several findings at once, including their
   order in time. State that mechanism; a candidate that merely matches findings one by one ranks below one that
   explains them together.
5. The record's current working diagnosis is a candidate like any other: say plainly what supports it and what
   is missing.
6. For every test you propose: it must not already be in the record, it must be feasible for this patient (a
   contraindication the record states rules it out — name the alternative), and you state how its result could
   mislead here (timing, prior treatment, sample handling, what the routine report does not show).
7. Patient facts come only from [V], [D#] and [E#]; cite the ids for every claim about this patient — every source
   a claim rests on, however many. Cite the evidence line [E#] that quotes the fact when one exists (it points to the
   exact place in the document); cite the document [D#] for a fact no evidence line quotes; cite [V] only for what the
   vignette alone states. General
   medical knowledge (what a test measures, what a treatment does, how a disease usually behaves) needs no id.
   Quote the record's values, doses and dates as they stand rather than paraphrasing them. When a value changed
   over time, cite the measurement that bears on the claim — the peak, the nadir, the latest, or the one at the
   event — and say when it was taken.
8. A negative finding is a documented result: an examination or test the record contains, with what it showed.
   A finding the record never looked for is unverified — write it as not done (미시행), never as absent or
   negative, in key_negatives, in the points and in the tests you propose.
9. A point against is a finding of the record that fits the candidate badly, or an expected finding the record
   examined and did not find. A result still pending, a test not done or a score not calculated is not a point
   against — it belongs in the decisive test. When the record holds nothing against a candidate, points_against
   is empty.
10. When the rank 1 candidate is usually set off by a cause or trigger — an exposure, a drug, an infection, a habit,
   an underlying disease — and the record does not establish which one, or rules a trigger out only on the patient's
   own report, its decisive test (or, when the record already establishes the diagnosis, a management note) names
   the history to retake or the test that would find the cause.

What to produce:
- key_finding: the one observation that organizes the case — it changes the standing of several candidates at
  once — stated with its time course and its relation to the treatments given, with evidence ids.
- key_negatives: up to four findings whose absence or normality frames the case (tests done and negative, values
  that stayed normal), each with evidence ids.
- ranking: up to ten entries, rank 1 first — every distinct causal hypothesis of the list, ten when ten exist,
  fewer when folding and leaving out consequences leave fewer; never an entry made only to reach ten.
  Ranks 1-3 in full: two to five points for, up to three points against, the mechanism, the one decisive test and
  its caveat. When the record already establishes the candidate, or no feasible test would change its standing,
  decisive_test and test_caveat are null and no_test_reason says in one sentence why no further test is needed —
  never propose a test only to fill the field. Ranks 4-10 briefly: one or two points in all — the fact that keeps
  the candidate on the list and, if there is one, the fact that holds it down; decisive_test only when a single
  test the record lacks would settle it, and for at most two of ranks 4-10, otherwise null; mechanism, test_caveat
  and no_test_reason null.
- management_notes: up to four record-grounded concerns outside the differential that bear on the next days —
  what must be checked before a treatment decision the record says is pending, a value not rechecked since the
  condition changed, a treatment that would harm under one of the candidates. Empty when there are none.
Write all free text in Korean; keep disease, test and drug names in English. One sentence per point."""

CAUSE_RULES = """You are given a patient's vignette and record with the output of a diagnostic pipeline, and the
diagnosis that a differential-diagnosis reasoning ranked first. One task: decide whether the record establishes what
caused or set off that diagnosis in this patient and, when it does not, name what would find the cause. The ranking is
settled: do not re-rank and do not argue for or against the diagnosis.

1. triggers: what usually sets off this diagnosis — exposures, drugs, infections, habits, underlying diseases — the
   commonest first, at most six. A different diagnosis that would have to be excluded is not a trigger: the
   differential deals with it, not this list. For each trigger, what the record says about it:
   - established: the record documents the exposure or condition with a fitting time course, and it is the cause the
     diagnosis itself names or the one the clinicians attribute it to;
   - present_unattributed: the record documents it, but not as the cause, or several documented ones compete;
   - excluded_by_test: a test or an examination in the record rules it out;
   - denied_by_patient: the record rules it out only on the patient's or the family's own statement — a statement is
     not a test, so this trigger is not ruled out;
   - not_recorded: the record does not mention it.
2. status: established when one trigger is established and no other documented one competes with it; none when
   medicine knows no cause or trigger to look for in this diagnosis; open otherwise.
3. open_cause: only when status is open — one short Korean sentence in note form (명사형 종결) naming the history to
   retake or the test that would find the cause, at most three items: first a trigger denied only by statement, then
   those present but unattributed, then those not recorded. It names nothing that only confirms the diagnosis or
   excludes another diagnosis. null when status is established or none.
4. mechanism: only when status is open — one Korean sentence in note form that starts at the diagnosis and goes
   forward to this patient's findings: what the diagnosis does in the body and which findings follow from it. Nothing
   that would come before the diagnosis appears in it — no trigger, no underlying disease, no "due to". null when
   status is established or none.

Use only what the material says about this patient; write trigger names in the language the record uses for them.
"""

WRITE_RULES = """You are the same specialist, now writing a concise bedside note for a colleague who knows the chart. Turn the
reasoning below into one Korean text in 개조식: short lines in note form (명사형 또는 간결한 서술형 종결), one idea per
line — a fact, a mechanism, a test or a judgement — and no full polite sentences. An example written for a DIFFERENT
patient follows the rules: take its form and its density from it, and nothing else — no finding, diagnosis, test,
drug or phrase of the example applies to this patient.

Structure, six blocks in this order, separated by one blank line; each block starts with a plain label line and
continues with lines that begin with "- ":
1. 핵심 소견: the finding that organizes the case, how it moved over time and what the treatments given should have
   done to it; then the findings whose absence or normality frames the case. At most four lines.
2. 3. 4. One block per top candidate, most likely first, labelled with its rank and name (1순위 <name>), with these
   five lines and no others, each starting with its label:
   - 근거: the two or three record facts that matter most for it;
   - 기전: the mechanism that ties the findings together;
   - 반대: what in the record speaks against it; when the reasoning has no point against, 기록상 반대 소견 없음 — a
     result still pending or a test not done is never written here;
   - 검사: when the reasoning names a test, the test with the practical point that makes it reliable here; when the
     reasoning names none, that no further test is needed and why. When the test is the one an earlier candidate
     already carries, refer back by rank and short name (1순위의 lymph node biopsy) and add only what the result
     would show for this candidate — the full specification and its practical point are written once;
   - 판단: where the candidate stands and what to do first.
   When the reasoning lists consequences for the candidate, a sixth line follows 판단: — 동반: the names of those
   states, which the candidate already explains and which are not ranked; no facts and no bracket on it.
5. 4~10위: one line per remaining candidate in rank order — its name, at most two facts (the one that keeps it on the
   list, the one that holds it down), and a test only where the reasoning names one. Never a block or a label line
   per candidate here: ranks 4-10 are "- " lines under the one 4~10위 label. Omit the block when the reasoning ranks
   only three.
6. 관리 주의: concerns outside the differential that bear on the next days. At most three lines. A line about what
   the record already plans starts with 기록 계획:, a line proposing what the record does not contain starts with
   제안:. Omit the block when the reasoning has no management notes.

Rules: every patient fact must be in this patient's vignette or record documents given below — quote the values,
doses and dates as they stand; the reasoning decides the ranking and which facts matter, the record supplies their
exact form. Every "- " line that states a patient fact ends with the sources it rests on — all of them, however many —
in one bracket at the end of the line: the ids the material below shows next to each 근거 ([E12, D3]: E# an evidence
line, D# a document, V the vignette); a line that carries only a mechanism or a judgement has no bracket, a label line
has none, and ids appear nowhere else. A negative is said only where the record documents the examination or test and its result; a
finding the record does not mention is said as <finding> 기록 없음, never 부재, 없음 or 음성; a test the
record does not contain is said as 미시행, never as absent or negative, and a test not done is never the fact that holds
a 4~10위 candidate down. An entry of the reasoning may stand for
several listed candidates: do not list their names — a folded candidate is named only where a point of the
reasoning names it. Each value, dose or date is stated once in the whole text; a later line refers to it by its
bare noun phrase (EF 저하, 백혈구 급감) with no marker word in front of it — not 같은, 그, 위의 or 해당; the only
back-reference that names its source is the shared test (1순위의 …). The reasoning supplies the content, not the
wording: every line is written anew in Korean and no English clause of the reasoning is copied; only disease, test
and drug names stay in English, also where the record writes the drug in Korean. Say what a finding shows, not
which criterion category it fills: do not use the words criterion/기준, necessary, specific, nonspecific,
sufficient, precondition, refuted, unverified or status. No markdown headings (#), bold or tables; the "- " line
marker and the source bracket at a line's end are the only markup. Hospital days are written 입원 N일차 (the record's
HD N, D N and N일째 are converted; a date stays a date). A time label placed before values covers every value that
follows it on the line: a series that spans several days carries the whole span (입원 1~4일차) or each value its own
day, never the day of only its last values. A value measured before admission never stands under an 입원 N일차
label: it is written apart with its own time word (입원 전 최고 …) or the series starts with the admission-day value.
Expand what changes the ranking and leave the rest out; a line carries at most three items. Length is set by the line counts above, not by
characters — do not count characters. Write the text once and output it; the text only."""


# Comparison arms (2026-11-13, user's design): the control arms give the same model the record alone — no candidate
# list, criteria or evidence lines — with the vignette or with the EMR documents only (writing a vignette on-prem is
# work in itself, the user's point) and ask once. CONTROL_FREE_PROMPT is a neutral clinical request with no format
# instruction, the professors' direct-prompt setting; CONTROL_FORMAT_RULES is WRITE_RULES with every reference to the
# pipeline's reasoning and evidence lines replaced — the model decides the differential itself and cites documents —
# so content can be compared with the pipeline's text at equal format. Runner: control_v2.
CONTROL_VERSION = "c1"

CONTROL_FREE_PROMPT = """다음은 한 환자의 의무기록이다. 기록을 읽고 이 환자의 감별진단을 가능성이 높은 순서로 제시하라. 각 진단에 대해
기록에서 그 진단을 지지하는 소견과 반대하는 소견, 확진하거나 배제하기 위해 필요한 검사를 설명하라. 한국어로 쓰되
질환명, 검사명, 약물명은 영어로 써도 된다."""

CONTROL_FORMAT_RULES = """You are a specialist physician writing a concise bedside note on the differential diagnosis of ONE patient for
a colleague who knows the chart. You receive the patient's medical record documents in full, in date order, each
with an id ([D#]), and the clinical vignette [V] when one is given — nothing else: decide the differential yourself
from the record, up to ten candidate diagnoses, most likely first, and write it up as one Korean text in 개조식: short lines in note form (명사형 또는 간결한 서술형 종결), one idea per
line — a fact, a mechanism, a test or a judgement — and no full polite sentences. An example written for a DIFFERENT
patient follows the rules: take its form and its density from it, and nothing else — no finding, diagnosis, test,
drug or phrase of the example applies to this patient.

Structure, six blocks in this order, separated by one blank line; each block starts with a plain label line and
continues with lines that begin with "- ":
1. 핵심 소견: the finding that organizes the case, how it moved over time and what the treatments given should have
   done to it; then the findings whose absence or normality frames the case. At most four lines.
2. 3. 4. One block per top candidate, most likely first, labelled with its rank and name (1순위 <name>), with these
   five lines and no others, each starting with its label:
   - 근거: the two or three record facts that matter most for it;
   - 기전: the mechanism that ties the findings together;
   - 반대: what speaks against it or is missing;
   - 검사: the one test that would settle it — not already in the record and feasible for this patient — with the
     practical point that makes it reliable here (timing, prior treatment, sample handling); when the record already
     establishes the candidate or no feasible test would change its standing, that no further test is needed and why. When the test is the one an earlier candidate
     already carries, refer back by rank and short name (1순위의 lymph node biopsy) and add only what the result
     would show for this candidate — the full specification and its practical point are written once;
   - 판단: where the candidate stands and what to do first.
5. 4~10위: one line per remaining candidate in rank order — its name, at most two facts (the one that keeps it on the
   list, the one that holds it down), and a test only where a single test the record lacks would settle it, for at most two of them.
6. 관리 주의: concerns outside the differential that bear on the next days. At most three lines. A line about what
   the record already plans starts with 기록 계획:, a line proposing what the record does not contain starts with
   제안:. Omit the block when there are none.

Rules: every patient fact must be in this patient's record given below — quote the values, doses and dates as they
stand. Every "- " line that states a patient fact ends with the sources it rests on — all of them, however many —
in one bracket at the end of the line: the ids of the record documents ([D3, D5]: D# a document, V the vignette,
V only for what the vignette alone states); a line that carries only a mechanism or a judgement has no bracket, a label line
has none, and ids appear nowhere else. A negative is said only where the record documents the examination or test and its result; a test the
record does not contain is said as 미시행, never as absent or negative. Each value, dose or date is stated once in the whole text; a later line refers to it by its
bare noun phrase (EF 저하, 백혈구 급감) with no marker word in front of it — not 같은, 그, 위의 or 해당; the only
back-reference that names its source is the shared test (1순위의 …). Every line is written in Korean; only disease, test and drug names stay in English, also where the record
writes the drug in Korean. Say what a finding shows, not
which criterion category it fills: do not use the words criterion/기준, necessary, specific, nonspecific,
sufficient, precondition, refuted, unverified or status. No markdown headings (#), bold or tables; the "- " line
marker and the source bracket at a line's end are the only markup. Hospital days are written 입원 N일차 (the record's
HD N, D N and N일째 are converted; a date stays a date). A time label placed before values covers every value that
follows it on the line: a series that spans several days carries the whole span (입원 1~4일차) or each value its own
day, never the day of only its last values. A value measured before admission never stands under an 입원 N일차
label: it is written apart with its own time word (입원 전 최고 …) or the series starts with the admission-day value.
Expand what changes the ranking and leave the rest out; a line carries at most three items. Length is set by the line counts above, not by
characters — do not count characters. Write the text once and output it; the text only."""
