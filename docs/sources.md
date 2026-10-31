# 이펙트 기타 채보 연구 출처

2026년 10월 31일에 확인한 원 연구와 공식 문서야.
Guitar-TECHS와 EGFxSet의 일부를 확보했어.
초기 연속 실험은 Guitar-TECHS의 DI 단음 샘플을 사용해. SynthTab은 검토 후보야.

## 데이터 후보

| 자료 | 확인한 내용 | 이 프로젝트에서 확인할 점 |
| --- | --- | --- |
| [Guitar-TECHS 논문](https://arxiv.org/html/2501.03720v1) · [공식 사이트](https://guitar-techs.github.io/) | 단음·코드·주법·연주를 포함해. DI·앰프 마이크·다른 관점의 녹음과 동기화한 MIDI를 제공해. | 라벨 오류와 시각 편차를 점검해. 모든 필요한 이펙트 조합의 정답 자료가 있다고 가정하지 않아. |
| [EGFxSet](https://egfxset.github.io/) | 실제 하드웨어 이펙트와 현·프렛·픽업·이펙트 설정을 기록한 단음 자료야. | 기타와 연주자 다양성이 제한돼. 개별 왜곡 단음의 합은 실제 왜곡 스트로크의 대체물이 아니야. |
| [SynthTab](https://synthtab.dev/) · [논문](https://arxiv.org/abs/2309.09085) | TAB에서 현 정보를 따라 다양한 기타 음색의 합성 음원을 생성해. | 합성과 실제 녹음의 차이를 평가해. 배포 파일의 사용 조건과 라벨 형식을 먼저 확인해. |

논문의 라이선스와 데이터·코드·샘플의 사용 조건은 별개로 기록해.
다운로드할 버전과 파일의 실제 사용 조건을 확인한 뒤 학습·배포 용도를 정해.

## 신호 모델

- [DDSP 논문](https://arxiv.org/abs/2001.04643)은 신호처리 요소를 미분 가능한 모델에 넣는 접근을 설명해.
  완성된 이펙트 기타 채보의 정확도를 보장하는 자료는 아니야.
- [기타 DDSP 합성 연구](https://archives.ismir.net/ismir2022/latebreaking/000046.pdf)는 현별 조건에서
  기타 소리를 합성하는 접근을 제시해. 어쿠스틱 기타 합성 연구의 범위를 유지해.
- [디스토션의 배음과 상호변조 연구](https://aes.org/publications/elibrary/elibrary-page/?id=19500)는
  기타 이펙트의 비선형 특성과 상호변조 스펙트럼을 다뤄.
  이 프로젝트의 단음 합산과 코드 왜곡 구분은 이 비선형 특성을 반영한 설계야.

## 평가 도구

[mir_eval 공식 문서](https://mir-eval.readthedocs.io/latest/api/transcription.html)는
노트 음정·시작·끝을 함께 비교하는 평가 방식을 제공해.
기본 허용 오차는 음정 50 cents, 시작 50ms,
끝은 50ms와 정답 길이의 20% 중 큰 값이야.
연속 피치와 연주음/발생음의 구분은 별도 평가가 필요해.

## 실제 장비 데이터

[Neural DSP 공식 녹음 안내](https://neuraldsp.com/getting-started/using-quad-cortex-as-an-audio-interface)는
Quad Cortex의 DI/wet 동시 녹음과 DI 리앰핑을 설명해.
장비에서 dry/wet 채널 배치를 바꿀 수 있으므로 실제 라우팅을 확인해야 해.
이 기능은 사용자의 Telecaster와 Quad Cortex로 정렬된 실제 데이터 쌍을 수집할 후보야.
