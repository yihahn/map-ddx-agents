# Interface Schema (Module 1/2/3 출력 예시)
날짜: 2026-07-07

## Module 1 출력 예시
```json
{
  "diagnosis_name": "투석관련 아밀로이드증 (β2-microglobulin amyloidosis)",
  "source_detail": "Module1: Rheumatology, Hematology",  
  "status": "supported",
  "evidence": [
    { "content": "CAPD 12년", "supports": true },
    { "content": "CK 5343↑↑ / Myoglobin 8626↑↑", "supports": true },
  ]
}
```
| 필드 | 설명 |
|---|---|
|`source_detail`|Module1: Persona 전문의 과, 복수일 경우 ", "로 concat|
|`status`|supported, declined, pending, 3가지 중 하나의 값으로|
|`content of evidence`|vignette or problem list에 있는 문구 그대로 인용|


## Module 2 출력 예시
```json
{
  "diagnosis_name": "Hypothyroidism",
  "source_detail": "Moduel2: ((Rhabdomyolysis) AND (Hyponatremia)) AND case reports[Publication Type]",
  "status": "pending",
  "evidence": [
    { "content": "Rhabdomyolysis, hyponatremia", "supports": true }
  ]
}
```
| 필드 | 설명 |
|---|---|
|`source_detail`|Module2: PubMed 검색식, 복수 검색식에서 추출되었을 경우 "," 연결|
|`content of evidence`|PubMed 검색식 구성 소견, 복수 검색식에서 추출되었을 경우 { "content": "검색어1, 검색어2", "supports": ..}로 연결|


## Module 3, Module 1 & 2 병합 결과 (동일진단이 양쪽에서 나온 경우)
```json
{
  "diagnosis_name": "Hypothyroidism",
  "source_detail": "Module1: Endocrinology | Module2: ((Rhabdomyolysis) AND (Hyponatremia)) AND case report",
  "status": "pending",
  "evidence": [
    { "content": "Na 130↓", "supports": true },
    { "content": "Rhabdomyolysis, hyponatremia", "supports": true }
  ]
}
```

## Module 3 출력 스키마

### DDxItem (ReAct 검증 후 상태 갱신)
```json
{
  "diagnosis_name": "T-cell lymphoma-associated HLH",
  "source_detail": "Module1: Hematology",
  "status": "supported",
  "evidence": [
    { "date": "2024-11-08", "source_doc": "BMB(병리)", "content": "Hemophagocytosis ++", "supports": true }
  ]
}
```
| 필드 | 설명 |
|---|---|
|`source_detail`|"ModuleN: 상세" 형식, Module 복수 출처는 " | "로 결합|
|`date of evidence`|`source_doc` (의무기록서식명) 작성일시 (Module 3 단계에서 생성)|
|`source_doc of evidence`|의무기록 서식명 (Module 3 단계에서 생성)|
|`content of evidence`|근거 문구 (Module1: vignette 인용 / Module2: 검색 term / Module3: EMR 원문 인용)|


### WorkupGap
```json
{
  "diagnosis_name": "T-cell lymphoma-associated HLH",
  "missing_item": "IL-6",
  "recommended_action": "IL-6 lab"
}
```

### module3_evidence 연결 이후의 추가 필드 (2026-11-23)

`WorkupGap.category` — whole-record 판정(`MODULE3_VERIFIER=whole_record`)이 만든 gap에만 그 진단기준의 범주가 들어가고,
문서별 판정 경로에서는 `null`이다. 한 진단 안의 gap은 범주 순(sufficient → specific → necessary → precondition → exclusion → nonspecific)이다.
```json
{
  "diagnosis_name": "Echovirus 11 infection",
  "criterion": "Enterovirus RNA detected by RT-PCR in blood, CSF or stool",
  "missing_item": "Enterovirus RT-PCR (blood/CSF/stool)",
  "recommended_action": "Obtain: Enterovirus RT-PCR (blood/CSF/stool)",
  "category": "sufficient"
}
```

`06_verification_log.json`의 행에 `verifier: "whole_record"`와 `rows`(기준별 판정 행: `detail`, `runs`, `evidence`, `counter`, `missing_test`, `run_errors`)가 붙고,
`02_criteria_log.json`의 행에 표준명 재검색을 시도했을 때 `standard_name`(`searched_as`, `ontology`, `fit`, `use`, `criteria`, `source_doc`)이 붙는다.

`09_case_profiles.json` (`MODULE3_CASE_PROFILES=on` 실행에만) — 기준 없는 최종 진단마다 하나:
```json
{
  "name": "Copper hypersensitivity",
  "read_from": "full_text",
  "basis": "...",
  "n_reports": 5,
  "pmids": ["12345678"],
  "rows": [ { "criterion": "...", "category": "specific", "detail": "supported", "evidence": [ { "doc_id": "20240411/lab.csv", "quote": "..." } ] } ],
  "workup": [ { "test": "...", "criterion": "...", "category": "specific" } ]
}
```
