# TabCNN GuitarProFX 실험

기타 전용 TabCNN GuitarProFX의 로컬 실행기를 추가했다.
완성 악보를 만드는 기능은 아니다. 기존 카피 작업 흐름에 자동으로 연결하지 않았다.

## 환경

기존 `environments/muscriptor`에 아래 패키지만 추가했다.
기존 75개 패키지의 버전과 기본 `.venv`는 바뀌지 않았다.

- `onnxruntime==1.31.1`
- `flatbuffers==25.12.19`
- `protobuf==7.36.2`

가상환경 디스크 사용량은 약 77.2MiB 늘었다.
모델 파일은 별도로 3,339,568바이트다. 실험 자료와 개발 도구 캐시는 별도다.
패키지 추가 전후 목록과 기존 결과물의 해시 검사는
`runs/kick-back-tabcnn-test-2026-10-30/`에 보관했다.

같은 환경을 갱신할 때는 기존 버전을 제약으로 보존한다.

```bash
mkdir -p runs/tabcnn-setup
uv pip freeze --python environments/muscriptor/bin/python \
  > runs/tabcnn-setup/before.txt
uv pip install --python environments/muscriptor/bin/python \
  --only-binary=:all: --constraints runs/tabcnn-setup/before.txt \
  --requirements config/transcription-tabcnn.txt
uv pip check --python environments/muscriptor/bin/python
```

## 모델과 실행

원본 연구는 [Pedroza 외, DAFx 2024](https://robust-guitar-tabs.github.io/)다.
공식 가중치는 [Zenodo](https://zenodo.org/records/11406378)에 공개되어 있다.
실행에는 [cstr의 ONNX 변환본](https://huggingface.co/cstr/tabcnn-onnx)을 사용했다.
가중치의 출처와 라이선스 표시는 모델 폴더의 제공자 README에 보관했다.

- 저장 위치: `models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx`
- 제공자 리비전: `886ead7d8b67db58503bd79f80781724dd33dd60`
- SHA-256: `8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7`
- 실행 장치: ONNX Runtime CPU
- 모델 입력: 22,050Hz, 192개 CQT 주파수 빈, 9프레임 문맥
- 모델 출력: 6개 현의 프렛 상태. 무음과 개방현을 구분한다.
- 지원 범위: 표준 튜닝의 0–19프렛

```bash
environments/muscriptor/bin/python scripts/transcribe_tabcnn.py \
  --input /absolute/path/to/guitar.flac \
  --model models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx \
  --output runs/tabcnn-example \
  --start 32 --duration 10
```

출력은 `notes.json`, `frame-estimates.npz`, `candidates.mid`다.
JSON은 원곡의 절대 시각과 클립 내 시각을 함께 기록한다.
MIDI는 클립 시작을 0초로 기록하고 현별 트랙을 사용한다.
이미 결과가 있는 출력 폴더는 덮어쓰지 않는다.

현별 Viterbi 전이 비용 1.5로 순간적인 상태 변화를 줄였다.
같은 프렛을 다시 치는 시각은 별도의 스펙트럼 어택 검출로 추정한다.
이 값들은 실험용 선택이다. 원시 모델 출력도 NPZ에 보존한다.
뮤트와 슬라이드·벤딩·트릴을 완성된 연주 기호로 변환하지 않는다.

## 실험 결과

KICK BACK의 코드 8–18초, 리드 32–42초, 빠른 프레이즈 140–150초를 시험했다.
기타 전체와 기존 리드·리듬 역할 스템을 조합한 7개 조건이다.
7개 조건의 원시 결과와 Viterbi 결과를 각각 보관했다.

| 대표 입력 | 원시 후보 | Viterbi 이후 후보 | 1프레임 후보 변화 |
|---|---:|---:|---:|
| 코드 구간의 리듬 스템 | 261 | 92 | 137 → 4 |
| 리드 구간의 리드 스템 | 222 | 87 | 96 → 0 |
| 빠른 구간의 기타 전체 스템 | 188 | 42 | 96 → 0 |

후보 수 감소는 음정 정확도 개선을 뜻하지 않는다.
약 23ms인 한 프레임의 상태 변화를 정리한 결과다.
운지 간격이 2프렛을 넘는 후보 프레임도 남아 있다.
이 모델은 기타 1·2를 분리하지 않고 20–21프렛도 지원하지 않는다.

정답이 있는 EGSet12의 01번 음원에서는 프레임 단위 현·프렛 F1을 측정했다.
원시 출력은 0.594이고 Viterbi 출력은 0.596이었다.
단일 평가곡 결과다. KICK BACK의 정확도나 전체 벤치마크 점수가 아니다.

비교 MP3는 두 모델에 같은 10초 입력 세 개를 사용했다.
기존 MuScriptor도 같은 입력으로 새로 실행했다.
두 파일은 왼쪽 입력 스템과 오른쪽 합성음의 음색·음량 조건이 같다.
0–10초는 코드, 11–21초는 리드, 22–32초는 빠른 구간이다.
구간마다 1초 쉼이 있어 파일 길이는 33초다.

직접 청취 검수와 KICK BACK의 정답 채보 검수는 완료되지 않았다.
AironA·Yoppi 커버 TAB는 참고 자료이며 원곡의 정답으로 간주하지 않는다.
AironA 설명에서 표준 튜닝을 확인했다.

## 검증

- 문맥 프레임·현 순서·개방현·19프렛·재어택·상태 변화 테스트 4개 통과
- Ruff와 mypy 검사 통과
- 패키지 호환성 검사와 기존 PyTorch MPS 동작 검사 통과
- 같은 환경에서 MuScriptor 실제 음원 재실행 통과
- 후보 MIDI 재읽기: 음정·현 일치, 최대 시각 오차 0.25ms 이내
- 비교 MP3 두 파일: 33초 스테레오, 디코딩 검사 통과
- 기존 가상환경 버전과 이전 MIDI·MP3·PDF 해시 보존 확인

기술 검사 통과는 청취 품질 확인과 구분한다.
