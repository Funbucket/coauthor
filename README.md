# CoAuthor Study 1 · AI 토큰 맥싱과 글쓰기 시간

CoAuthor의 영문 창작·논증 1,445세션을 재생해 AI 요청, 후보 표시, 직접 작성 복귀, 최종 원고와 사후 수정의 관계를 분석했다. 논증의 높은 디코딩 설정에서는 AI 단어가 더 많이 남았으나 세션 전체 순 WPM의 차이는 불확실했다. 이 연구의 디코딩 비교는 관찰 대비다.

## 읽기

- [실행 결과가 포함된 설명형 노트북](experiment_6/study1_narrative.ipynb)은 실제 Tab 요청 한 건에서 시작해 시간 회계, 네 요인 분해, Study 2 표본 크기 계산으로 이어진다.
- [공유용 HTML](experiment_6/study1_narrative.html)은 내려받아 브라우저에서 열 수 있다. 그래프는 파일 안에 들어 있다.
- [지연 IV 검토](experiment_6/latency_identification_analysis.md), [토큰 맥싱 시간 회계](experiment_6/token_maxxing_analysis.md), [확장 수정 분석과 Study 2 설계](experiment_6/token_maxxing_followup_analysis.md)에 상세한 정의와 추정치가 있다.

## 재현

Python 3.10 환경에서 재현했다. [CoAuthor 공식 사이트](https://coauthor.stanford.edu/)에서 Writing Sessions와 메타데이터·설문 워크북을 내려받아 저장소 루트에 아래 이름으로 배치한다.

```text
coauthor/
├── coauthor-v1.0/                        # 원시 JSONL 세션
├── CoAuthor - Metadata & Survey.xlsx     # 메타데이터와 설문
└── experiment_6/                        # 노트북, 분석 코드와 집계 결과
```

Jupyter에서 노트북을 열어 **Restart & Run All**을 실행하거나, 저장소 루트에서 다음 명령으로 실행 결과를 재생할 수 있다. 노트북은 기존 집계 JSON의 핵심 수치 18개를 원시 로그에서 재계산해 검증한다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiment_6/requirements-study1.txt
OPENBLAS_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=900 experiment_6/study1_narrative.ipynb
```

저장된 출력으로 공유용 HTML을 다시 만들려면 다음 명령을 실행한다.

```bash
jupyter nbconvert --to html --no-input --template lab \
  --template-file=experiment_6/study1_export.html.j2 \
  --HTMLExporter.language_code=ko experiment_6/study1_narrative.ipynb
```

원시 로그와 설문 워크북은 공식 배포 경로에서 별도로 받는다. 저장소에는 분석 스크립트와 집계값, 실행된 노트북, 정적 HTML을 담았다.
