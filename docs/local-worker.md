# 로컬 연속 학습 실행

사용자가 2026년 10월 31일에 로컬에서 계속 실행하는 방식을 요청했어.
실험은 Python과 PyTorch가 수행해. LLM이나 외부 AI API는 호출하지 않아.
대화에서 설정하거나 사용자가 진행도를 물을 때만 Codex가 도구로 상태를 확인해.

## 현재 반복하는 실험

현재는 무음·잡음 학습과 음량 정보의 네 조건을 비교해.
같은 시드의 네 모델은 같은 초기 가중치와 같은 기타 예제로 학습해.
기타 예제 8개는 유지하고 배경 예제 2개의 loss만 켜고 꺼.
입력의 음량 채널도 같은 크기의 모델에서 켜고 꺼.
단음·스트로크와 clean, drive, delay, octave, drive+delay를 모두 유지해.

한 모델은 2,000단계를 학습해. 공통 시드 3개로 첫 12회를 비교해.
이후 새 공통 시드 묶음으로 같은 네 조건을 계속 재현해.
모델 구조와 학습률을 자동 탐색하지 않아.
설정은 `config/factorial-research.json`에서 관리해.
[실험 설계와 평가 조건](noise-level-experiment.md)을 참고해.

이 실행기가 새로운 코드나 모델 구조를 스스로 개발하지는 않아.
코러스·리버브와 연속 벤딩·슬라이드 복원은 아직 구현하지 않았어.
출력과 점수는 연구 후보이며 완성 악보나 검수한 원곡 정확도로 표시하지 않아.

## 자료와 검증 분리

- Guitar-TECHS P1 단음 샘플 138개는 학습에 사용해.
- P2 단음 샘플 137개로 고정한 합성 검증 자료를 만들어. MIDI 대응이 없는 한 샘플은 제외했어.
- P3 01의 DI·앰프 전체 약 72.5초는 실험 종료 시 외부 개발 점검에 사용해.
- P3 02는 예약 자료로 남겨두고 이 루프의 모델 선택에 사용하지 않아.

P1/P2의 동일 DI에서 만든 다른 이펙트 버전을 학습과 검증에 나누지 않아.
고정한 기타 예제는 음량별 100개이며 무음·잡음은 32개야.
잡음의 가짜 음 수, 작은 기타음의 누락과 실제 연주 점수를 따로 기록해.
단음·스트로크와 세 종류의 음표를 분리해 평가해.
네 조건이 모두 끝난 시드끼리 비교하고 평균·표준편차를 남겨.
합성 점수만으로 모델을 자동 선택하지 않아.
원본 MIDI 라벨과 추출한 샘플은 직접 청취 검수 전 상태야.

기존 실험과 NNLS 결과는 `runs/archive/continuous-v1-20261031-184218/`에 보관했어.

## 준비와 시작

프로젝트 루트에서 한 번 준비해.

```bash
.venv/bin/python -m scripts.prepare_research_data
.venv/bin/python -m scripts.research_service start
```

준비 작업은 공개 자료의 필요한 DI·앰프·MIDI만 내려받고 출처와 해시를 남겨.
학습 루프는 준비한 로컬 파일만 읽어. 반복 다운로드나 API 요청을 하지 않아.

사용자 LaunchAgent는 다음 위치에 설치돼.

```text
~/Library/LaunchAgents/com.elsholtzia.guitar-transcription.research.plist
```

Codex 앱과 터미널을 닫아도 launchd가 실행을 관리해.
로그인 시 기동하고 비정상 종료 시 체크포인트에서 재개해.
재시작은 최소 60초 간격으로 제한해. 오류가 반복되면 상태와 로그를 확인해야 해.
맥 전원이 꺼지거나 로그아웃하면 계산하지 못해. 다음 로그인 때 재개해.
`caffeinate -i`는 작업 중 자동 유휴 잠자기를 방지해. 화면 잠자기는 유지해.
기존의 전역 잠자기 설정과 다른 LaunchAgent는 바꾸지 않아.

## 진행 확인과 중지

```bash
.venv/bin/python -m scripts.research_service status
.venv/bin/python -m scripts.research_service stop
.venv/bin/python -m scripts.research_service start
```

`status`는 실험 번호, 단계, 손실, 검증 결과와 마지막 기록 시각을 읽어.
작업을 다시 실행하거나 LLM에 요청하지 않아.
`stop`은 중지 표식을 남기고 해당 LaunchAgent만 내리며 체크포인트 저장을 요청해.
정상 저장을 위해 최대 15초 기다린 뒤 서비스를 내려.
중지 표식은 다음 `start`에서 해제해.

주요 파일은 아래와 같아.

| 위치 | 내용 |
| --- | --- |
| `runs/continuous/status.json` | 약 5초 간격과 검증 시점에 갱신하는 현재 상태 |
| `runs/continuous/progress.json` | 완료한 실험과 다음 실험 번호 |
| `runs/continuous/comparison.json` | 같은 시드의 네 조건이 완료된 비교 통계 |
| `runs/continuous/manifest.json` | 고정 평가·분할·시각 정렬 후보와 설정 |
| `runs/continuous/worker.log` | 실행·검증·오류 기록 |
| `runs/continuous/trials/` | 완료한 실험별 결과 |
| `models/continuous/latest.pt` | 약 60초 간격과 중지·실험 종료 시 저장하는 재개 상태 |
| `models/continuous/primary-*.pt` | 첫 12개 모델과 각 평가 결과 |
| `models/continuous/latest-*.pt` | 조건별 최근 완료 모델 |

강제 종료되면 마지막 체크포인트 이후의 계산은 다시 할 수 있어.
보통 마지막 약 60초 분량이며 한 단계나 검증이 길어지면 더 길 수 있어.
중지 요청을 처리할 수 있으면 현재 단계도 저장해.
비트 단위로 같은 GPU 결과를 재현한다고 보장하지 않아.

로그는 회전 저장하고 첫 12개 모델과 조건별 최근 모델을 보관해.
합성 음원을 계속 파일로 쌓지는 않아.
CPU 계산 스레드는 4개로 제한하고 남은 디스크가 5GiB 미만이면 오류로 남겨.
GPU 사용량은 작업과 macOS에 따라 달라져.

데이터·설정이 기존 체크포인트와 다르면 조용히 섞지 않고 오류로 남겨.
변경할 때는 먼저 중지하고 기존 결과를 보관한 뒤 새 실행 상태로 시작해.
모델·오디오·실행 결과는 Git에서 제외돼.

## 별도 자동 시뮬레이션

완료한 모델은 별도의 로컬 시뮬레이션 서비스에서도 검사해.
학습 서비스와 실행·중지 명령을 분리했어.
`.venv/bin/python -m scripts.simulation_service status`로 진행을 확인해.
674개 조건의 범위와 알려진 실패는 [검증 기록](pre-review-simulation.md)에 있어.
