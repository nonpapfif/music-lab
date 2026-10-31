# 개발 환경과 평가 도구

Python 3.12.15와 독립 `.venv`를 사용해.
`requirements.in`은 직접 의존성이고 `requirements.lock`은 전체 버전 고정 목록이야.
MusicCopyLab의 환경과 실행 자료는 수정하지 않아.

## 환경 재현

프로젝트 루트에서 실행해.

```bash
uv venv --python 3.12.15 .venv
uv pip sync --python .venv/bin/python requirements.lock
uv pip check --python .venv/bin/python
.venv/bin/python scripts/check_environment.py --output runs/environment.json
```

환경 검사는 NumPy·SciPy의 기본 계산과 Apple MPS의 convolution·역전파를 확인해.
이 검사는 모델 학습 완료나 채보 정확도를 뜻하지 않아.
FFmpeg와 FFprobe는 시스템 설치본을 사용해.

## 공개 자료의 작은 부분집합

```bash
.venv/bin/python scripts/fetch_public_samples.py --output data/public/pilot
```

Guitar-TECHS의 P1 단음, Set1 minor 코드 DI·앰프 녹음과 MIDI를 받아.
EGFxSet에서는 Bridge 픽업의 여섯 개방현에 해당하는 clean·RAT·digital delay를 받아.
원본 ZIP 전체를 저장하지 않고 필요한 멤버만 HTTP Range로 읽어.
선택 파일의 ZIP CRC와 SHA-256을 기록해.
전체 ZIP의 배포 MD5를 검증한 것으로 표시하지 않아.

출처 메타데이터와 CC-BY-4.0 사용 조건을 함께 저장해.
자료와 자동 MIDI 라벨은 동작 확인용이야. 최종 벤치마크로 지정하지 않아.
Guitar-TECHS의 Zenodo 설명은 신호 간 최대 100ms의 어긋남을 명시해.
[배포본의 정렬 안내](https://zenodo.org/records/14963133)

## DI와 wet 점검

```bash
.venv/bin/python scripts/check_pair.py \
  --dry data/user/inbox/take01_single/dry.wav \
  --wet data/user/inbox/take01_single/wet.wav \
  --output runs/take01-pair.json
```

샘플레이트, 채널, 길이, peak, 파일 해시와 시간대별 에너지 정렬 후보를 기록해.
양수 `wet_lag_ms`는 wet이 더 늦게 도착한다는 뜻이야.
좌우 역상 때문에 신호가 사라지지 않도록 채널 에너지를 사용해.
음원을 이동하거나 원본 파일을 바꾸지 않아.
이펙트도 에너지 피크를 바꾸므로 이 추정만으로 장비 지연을 확정하지 않아.
검색 범위 끝에서만 피크가 잡힌 경우는 미확정으로 남겨.

## 노트 평가 형식

CSV의 필수 열은 다음과 같아.

```csv
start_seconds,end_seconds,midi_pitch,kind
0.2,0.8,64,performed
```

위 행은 형식 예시야.
`kind`는 `performed`, `effect_pitch`, `effect_repeat` 중 하나야.
초 단위 시각과 MIDI 피치를 쓰고 세 종류를 각각 평가해.
필요한 추가 라벨 열은 보존할 수 있지만 현재 평가기가 자동 해석하지는 않아.

```bash
.venv/bin/python scripts/midi_to_notes.py --input labels.mid --output runs/labels.csv
.venv/bin/python scripts/evaluate_notes.py \
  --reference runs/labels.csv --estimate runs/estimate.csv --output runs/metrics.json
```

MIDI 변환기는 템포 변화를 적용하고 현별 원본 트랙 정보를 유지해.
가져온 음표는 `performed`로 분류해.
이 분류가 맞는 소스 MIDI에만 사용해.
피치 벤드가 있으면 연속 피치로 처리할 때까지 변환을 중단해.
자동 MIDI를 읽었다는 이유로 정답 검수가 완료되는 것은 아니야.

평가는 시작 허용 오차 10ms·25ms·50ms에서 노트 precision·recall·F1을 계산해.
음정 허용 오차는 50 cents야.
끝까지 비교할 때는 50ms와 정답 음표 길이의 20% 중 큰 값을 허용해.
둘 다 음표가 없는 분류의 점수는 1점으로 만들지 않고 `null`로 남겨.
[mir_eval 공식 평가 조건](https://mir-eval.readthedocs.io/latest/api/transcription.html)

현재 도구는 연속 피치 곡선, 스트로크 묶음과 실제 음원에서의 자동 채보를 구현하지 않아.
다음 단계는 검토한 자료에 배음 기반 단음 분석기를 적용하는 거야.

## 코드 검사

```bash
.venv/bin/pytest -q
.venv/bin/ruff check scripts tests
.venv/bin/ruff format --check scripts tests
.venv/bin/mypy scripts tests
```

개인 입력은 [녹음 안내](user-input.md)를 따라 준비해.

## 현재 세팅 검증

2026년 10월 31일에 환경 계산·MPS 역전파·CQT 실행을 확인했어.
공개 오디오 22개와 MIDI 2개를 확보했고 선택 파일의 해시와 오디오 디코딩을 확인했어.
단음 MIDI 142개 이벤트와 코드 MIDI 135개 이벤트를 변환했어.
이는 배포본 이벤트 수이며 검수한 정답 노트 수는 아니야.
회귀 테스트 11개, Ruff와 mypy 검사를 통과했어.
라벨 자기 비교는 평가기 입출력 확인이며 모델 정확도 측정이 아니야.
세부 기록은 `runs/setup-2026-10-31/`에 보관해.
