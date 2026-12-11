# 실환자 압축 에피소드에 MAP 파이프라인 돌리기 (Module 1 → narrative_link)

작성 2026-12-04. 이 폴더에는 코드만 있습니다. 환자 자료는 저장소에 들어오지 않고, 실행과 결과 열람은 데이터 접근 권한이 있는 사람만 합니다.

## 입력 두 가지

| 인자 | 내용 |
|---|---|
| `--patient-dir` | `map_code/build_episodes.py` 가 만든 압축 폴더. 환자 폴더(`E###_ADM_…`, `E###_OPD_…` 등이 든 폴더)나 에피소드 폴더 하나 |
| `--vignette` | 그 환자의 clinical vignette `.md` 경로 |

`--work` 는 작업 루트입니다. 스테이징한 기록, 모든 모듈 출력, 로그가 여기에만 쌓입니다. 저장소 밖이어야 하고, 환자 폴더 안이어도 안 됩니다.

## 실행

```bash
cd /workspace/jslim/map-ddx-agents
WORK=/workspace/jslim/map_ddx_real_out        # 예시. 원문이 들어가는 곳

# 1) 스테이징과 크기 점검만 (몇 초, LLM 요청 없음)
.venv/bin/python realdata/run_real_case.py --patient-dir <압축 폴더> --vignette <vignette.md> --work $WORK --stage-only

# 2) 전체 실행 (한 케이스에 몇 시간. 터미널을 닫아도 계속 돌도록)
setsid nohup .venv/bin/python realdata/run_real_case.py --patient-dir <압축 폴더> --vignette <vignette.md> --work $WORK \
  > $WORK/run_$(date +%m%d_%H%M).out 2>&1 < /dev/null &
tail -f $WORK/run_*.out
```

- 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고 이어서 합니다. 같은 입력(폴더 + vignette + `--episodes`)은 같은 케이스 ID 를 받습니다.
- 한 작업 루트에서는 한 번에 한 케이스만 돌리세요. Module 3 이 서버의 진행 중 요청 수를 보고 기다리기 때문에 두 개를 같이 돌리면 서로 막습니다.
- 케이스 ID 는 `RP001` 부터 자동으로 붙고, 원래 경로와의 대응은 `$WORK/cases.tsv` 에 있습니다.

### 자주 쓰는 옵션

| 옵션 | 뜻 |
|---|---|
| `--episodes all` (기본) | 환자 폴더의 에피소드 전부. `last`(마지막 하나), `last_adm`(마지막 입원), `last:3`(최근 3개), `E003,E005`(번호 지정) |
| `--exclude discharge_summary …` | 그 종류를 기록에서 뺌. 이름은 스테이징 화면의 종류 표에 나오는 그대로(예: `progressnote`, `nursing_assessment`, `outpatient_note`, `cxr_report`, 검사·투약 표는 `lab`, `medication`) |
| `--include-diagnoses` | `diagnoses.csv` 도 넣음. 기본은 제외(주진단·퇴원 진단이 들어 있음) |
| `--from m3` | 그 단계부터 다시 실행. 단계 이름: `m1 m2 m3 report narrative link` |
| `--concurrency 8` | LLM 서버에 동시에 보내는 요청 수 상한 |
| `--llm-url …` | 기본 `http://gpu201.mi2rl.co:8005/v1` (Qwen/Qwen3.8-27B) |
| `--chunked` | 긴 기록용. 기록 전체를 읽는 단계(Module 3 기준 판정, 서술, 연결)가 기록을 10만 자 단위로 나눠 읽음. 원래 v2.9 코드는 그대로 두고 `modules/longrecord` 가 덧씌움. 기록이 10만 자 이하면 원래 코드와 같게 동작 |
| `--chunk-chars 100000` | `--chunked` 에서 한 번에 읽는 글자 수 |
| `--force` | 기록이 한도를 넘어도 원래 코드로 진행 (권하지 않음) |
| `--refresh-code` | 작업 루트의 코드 사본을 저장소 최신 코드로 다시 복사 |

## 무엇을 하나

1. **스테이징.** 압축 폴더를 모듈이 읽는 `날짜 폴더/파일` 형태로 펼칩니다. 글은 바꾸지 않습니다.
   - 노트·판독 md 는 항목 제목(`## D2 2019-03-02 · …`) 단위로 잘라 그 항목의 첫 날짜 폴더에 `<종류>.txt` 로 둡니다. 제목 끝의 원본 경로(`→ …`)만 뗍니다.
   - 직전 기록과 달라진 줄만 남긴 종류(경과기록, 외래기록, 흉부 X-ray 등)는 두 번째 항목부터 첫 줄에 "※ 압축 표기: …" 한 줄을 붙입니다. 문서 하나만 따로 읽히는 단계가 있어서입니다.
   - `lab_timeline.csv` 는 날짜별 `lab.csv`, `medication_courses.csv` 는 코스 시작일의 `medication.csv` 가 됩니다.
   - `index.md`, `summary.md`, `diagnoses.csv` 는 넣지 않습니다. 주진단·퇴원 진단이 들어 있습니다. **퇴원요약(`discharge_summary`)은 폴더에 있으면 그대로 들어갑니다.** 진단 보류 시점으로 돌리려면 기준일(`--cutoff`)로 압축한 폴더를 쓰거나 `--exclude discharge_summary er_discharge_summary` 를 붙이세요.
2. **크기 점검.** 기준 판정과 서술 단계는 기록 전체를 한 번에 읽습니다. 스테이징한 기록이 145,000자를 넘으면 LLM 요청을 보내기 전에 멈춥니다. 화면에는 표 두 개가 나옵니다. 에피소드 표의 `last:N` 열은 그 에피소드부터 끝까지의 글자 수라서 `--episodes last:N` 으로 얼마가 되는지 바로 보이고, 종류 표는 기록 종류별 글자 수(큰 것부터)라서 `--exclude` 로 무엇을 빼면 되는지 보입니다. 에피소드나 제외 종류를 바꿔 다시 실행하면 새 케이스 ID 가 붙습니다. 기록을 줄이지 않으려면 `--chunked` 를 붙입니다(같은 케이스 ID 로 이어짐). 방식과 한계는 `modules/longrecord/README.md` 에 있습니다.
3. **실행.** Module 1 → Module 2 → Module 3 → 파이프라인 리포트 → DDx Narrative v2.9 → narrative_link 순서입니다. 설정은 11-25 가상 환자 전체 실행과 같습니다(Module 3 기록 전체 판정, 표준 이름 켬, 증례 프로필 끔, 서술의 다시쓰기 기준 끔). 연결 단계는 두 번 돌려 실패한 답만 다시 묻습니다.

## 결과 위치 (`$WORK` 아래)

| 경로 | 내용 | 공유 |
|---|---|---|
| `pipeline/modules/narrative_link/output/final/<ID>/note.html` | 최종 노트 (기록 문장·기준 연결) | 금지 |
| `pipeline/modules/narrative_link/output/final/<ID>/record.html` | 각주가 가리키는 기록 | 금지 |
| `pipeline/reports/<ID>_pipeline_report_real.html` | Module 1~3 파이프라인 리포트 | 금지 |
| `pipeline/modules/*/output/<ID>_*/` | 모듈별 중간 출력 | 금지 |
| `pipeline/pending_diag/` | 스테이징한 기록과 vignette 사본 | 금지 |
| `logs/<ID>/*.log` | 단계별 로그 (모듈 출력 전문) | 금지 |
| `cases.tsv` | 케이스 ID ↔ 입력 경로 | 금지 |
| 실행 화면 출력(`run_*.out`), `logs/<ID>/stage_counts.txt` | 개수·단계 상태·소요 시간·오류 종류 이름만 | 가능 |

실패하면 화면에 단계 이름과 로그의 오류 종류 이름(예: `RecordTooLong×3`)만 나옵니다. 오류 문구는 기록을 인용할 수 있어 찍지 않습니다.

## 알아 둘 점

- **왜 코드 사본을 쓰나.** 모듈들은 기록·출력·캐시 경로를 자기 파일 위치에서 정합니다. 저장소에서 바로 돌리면 환자 기록, 모듈 출력, 기록 번역 캐시(`embeddings/emr_normalized`)가 저장소에 남습니다. 그래서 `$WORK/pipeline/` 에 코드를 복사해 거기서 돌립니다. 코드는 바꾸지 않습니다.
- **저장소와 함께 쓰는 것.** `data_prep/`(Mondo, StatPearls)과 `embeddings/` 안의 진단 기준 캐시(`ddxcriteria`, `literature_criteria`, `web_criteria`, Merck·Mondo 벡터)는 링크로 함께 씁니다. 이 캐시에는 진단명과 공개 문헌만 들어가고 환자 기록은 들어가지 않습니다. 기록 번역 캐시만 사본 안에 따로 둡니다.
- **밖으로 나가는 요청.** LLM 은 원내 서버만 씁니다. 그 밖에 아래 요청이 인터넷으로 나갑니다. 환자 식별 정보나 기록 원문은 나가지 않지만, 검색어는 환자 소견에서 나옵니다.
  - Module 2: vignette 에서 뽑은 임상 용어(증상·소견 이름)를 조합한 PubMed 검색식.
  - Module 3: 후보 진단명으로 진단 기준 문헌 검색(PubMed/PMC, Europe PMC, Merck Manual, DuckDuckGo, Unpaywall).
  - Langfuse 추적은 이 스크립트가 끕니다.
- **기록 번역.** Module 3 의 문서 단위 검색은 한국어 기록을 원내 LLM 으로 영어로 옮겨 임베딩합니다. 번역문은 `$WORK/pipeline/embeddings/emr_normalized/` 에 남습니다.
- **`.env`.** 사본에서는 저장소의 `.env` 를 읽지 않습니다. `NCBI_API_KEY` 를 쓰려면 실행하는 셸에 export 해 두세요(없어도 돌고, NCBI 요청만 느려집니다).
- **검증 범위.** 가상 환자 PT03 을 `build_episodes.py` 로 압축한 합성 케이스(외래 에피소드 1개, 기록 8,475자)로 2026-12-04 에 전체 단계를 끝까지 돌렸습니다(gpu201:8005, 동시 요청 상한 8). 연결 단계 결과는 사실 소견 44개 모두에 기록 문장이 붙고 모델 오류 0 이었으며, 저장소에는 이 케이스의 기록·출력이 남지 않았습니다. 확인하지 못한 것은 입원 에피소드나 에피소드 여러 개를 가진 큰 기록의 전체 실행(스테이징만 확인)과 실제 환자 폴더입니다. 실제 폴더는 열어 보지 않았으므로, 실데이터에서만 나오는 형식 차이는 `--stage-only` 의 개수 출력으로 먼저 확인하는 것을 권합니다.
- **소요 시간(위 합성 케이스).** Module 1 10분(첫 실행의 패키지 로딩·모델 다운로드 포함, 이후 2분 안팎), Module 2 5분, Module 3 84분, 서술 42분, 연결 17분. 합쳐 2시간 40분 정도이고, 기록이 길면 Module 3 과 서술이 더 걸립니다.

## 점검만 하기 (`--check`)

같은 명령에 `--check` 를 붙이면 단계를 돌리지 않고 개수만 출력합니다: LLM 서버 응답 여부, 조각별 토큰 수와 한도 여유, Module 3 과 줄 선별에서 요청 오류가 난 개수와 종류. 단계가 실패했거나 서버가 중간에 내려갔을 때 먼저 돌려 보세요. 단계 실행 전에는 러너가 서버 응답을 먼저 확인하고, 응답이 없으면 시작하지 않습니다.

## 다른 LLM 서버로 돌리기 (예: DeepSeek, 2026-12-07)

```bash
.venv/bin/python realdata/probe_llm.py --env-file <키가 든 .env> --url <주소/v1> --model <모델>   # 먼저 서버 점검
... run_real_case.py ... --work <새 작업 루트> --llm-env <키가 든 .env> --llm-url <주소/v1> --llm-model <모델> \
    --thinking-kwarg thinking --min-interval <점검이 권하는 간격>
```

- `--llm-env` 파일에서 `<prefix>_API_KEY`(기본 `DeepSeek_API_KEY`, 다르면 `--llm-key-var`)를 읽어 단계들에 환경변수로만 넘깁니다. 키는 명령줄·화면·로그에 남지 않습니다. 주소·모델은 명령줄이 없으면 같은 파일의 `<prefix>_API_BASE`, `<prefix>_MODEL`.
- 입력 한도는 서버 `/models` 의 `max_model_len` 을 자동으로 씁니다 (`--context` 로 덮어쓰기). 단계들에는 `QWEN38_GPU200_CONTEXT` 로 갑니다.
- `--thinking-kwarg thinking`: 파이프라인은 thinking 을 Qwen 식 `chat_template_kwargs.enable_thinking` 으로 켜고 끕니다. DeepSeek 템플릿은 `thinking` 을 읽으므로, 모든 요청이 지나는 `modules/throttle.py` 의 클라이언트가 같은 값을 그 이름으로도 붙입니다 (`LLM_THINKING_KWARG`, 없으면 그대로).
- 서버에 `/tokenize` 가 없으면(nginx 뒤 DeepSeek) 서술 단계는 원래 코드의 2자/토큰 추정을 쓰고, `--check` 는 1토큰 답의 `usage.prompt_tokens` 로 셉니다.
- **작업 루트를 새로** 주세요. 같은 루트에 같은 환자·vignette 를 주면 Qwen 런의 RP001 을 이어 받아 끝난 단계를 건너뜁니다.
- 요청 속도 한도(nginx 429)가 있는 서버는 `--min-interval` 초 간격으로 보냅니다 (`QWEN38_GPU200_MIN_INTERVAL` → `modules/throttle.py` 의 기존 간격 장치, infer:11239 와 같은 방식). `probe_llm.py` 가 먼저 연타 허용 개수와 거절 없는 간격을 재서 값을 권합니다. 엔진이 500 을 내도 nginx 통과로 세므로 한도는 잴 수 있습니다.
- (12-07 실측) DeepSeek 서버는 temperature 0 이 아니면 500(오류 문구는 엉뚱하게 `TF_TP_WORLD`), JSON 형식 지정(`response_format`)은 400. 그래서 `--force-temperature 0 --json-in-prompt` 가 필요합니다. 둘 다 `modules/throttle.py` 전송 단계에서 처리(모듈 코드 무변경): temperature 를 0 으로 바꾸고, 같은 요청이 다시 가면 `(attempt n)` 을 붙여 재시도가 같은 답을 내지 않게 하고, 스키마를 프롬프트 끝에 넣은 뒤 답에서 JSON 만 꺼냅니다(코드블록·설명문 제거). `probe_llm.py --params` 는 항목별 시험, `--pipeline` 은 실제 호출 코드로 합성 질문 4개 시험.

- `--thinking-all` (12-07): 모든 호출 thinking 켬. `LLM_THINKING=on`(Module 1~3·서술 기본값 켬, 빈 답 폴백 활성) + `LLM_FORCE_THINKING=1`(modules/throttle.py 가 나가는 요청마다 enable_thinking 을 켜고, 출력 한도가 `LLM_THINKING_MIN_TOKENS`(기본 32768) 미만이면 올림 — 근거 1차 확인 2048, 연결 16384 등). effort 는 원래 보내던 값, 없으면 서버 기본값.
- `--medium-then-off` (12-07): 모든 호출 thinking 켬·reasoning_effort medium(`LLM_FORCE_EFFORT`), 답이 비거나 `finish_reason=length` 면 throttle 이 같은 요청을 thinking 끔으로 1회 다시 보냄(`LLM_THINKING_FALLBACK_OFF`, 로그에 "[llm] thinking 답이 … → thinking 끔으로 1회 재요청"). ThinkingFallback 의 thinking 켬 재요청은 끔(`LLM_FALLBACK_EFFORT=`). 끄고 부르던 호출의 출력 한도는 32768 로 올리고, 그 때문에 400(문맥 초과)이 나면 원래 한도로 한 번 더 보냄.

- 12-08 `--m3-thinking-off`: M3 단계만 thinking 변수(LLM_THINKING·FORCE_*·FALLBACK_*·MIN_TOKENS)를 빼고 돌린다 = 원래 Qwen 런의 M3 설정. `--off-on-length`: `--thinking-all` 에서 비거나 잘린 답만 thinking 끔으로 1회. `--thinking-all` 출력 하한은 65536.

- 12-11 `bundle_results.py`: 여러 모델의 work 폴더를 `<out>/<model>/<AF|HA>/{note,record,vignette}.html` 로 묶는다. AF/HA 는 cases.tsv 의 vignette 경로로 정함(RP 번호는 안 믿음). note 는 각주의 서식명 링크 제거, record 는 날짜→문서 접기 + 제목 아래 검색(대소문자·공백·쉼표 무시, Enter 다음/Shift+Enter 이전, 각주 링크로 들어오면 접힘 자동 열림), vignette 는 md→html (conda python3 의 markdown). 합성 데이터 + jsdom 으로 15개 항목 확인. vignette 근거 인용 표의 문장 → record 줄 링크(날짜·파일명 우선, 없으면 전체; 정규화 일치, 없으면 앞 60자), 본문 [N] → 표 행 링크.
