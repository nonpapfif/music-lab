# Music Copy Lab

곡 분석과 필요한 파트의 음원 분리를 진행해. 악보·이펙트는 따로 요청할 때만 이어가.

- 곡별 악기 지도에서 존재가 확인된 파트만 선택해. 드럼은 한 파트야.
- 기존 완료본 확인 → 로컬 분리 → 부족한 대상만 MVSep API 순서로 처리해.
- 로컬 모델은 SW·공개 viperx 보컬·Mega 53이야. `environments/msst` 하나를 공유해.
- 오케스트레이션과 API 배치는 `.venv`에서 실행해.
- 선택한 FLAC·MP3만 유지해. WAV는 FLAC 검증 후 삭제하고 ZIP은 MP3만 넣어.
- 기술 검사와 청취 검수는 구분해. 미청취 결과는 `not_reviewed`야.

채팅에서 `$music-copy-orchestrator` 또는 `$music-stem-extraction`과 곡을 지정해.
스킬 정본은 iCloud에 있고 프로젝트 `.agents/skills`가 연결돼 있어.
원음·모델·결과는 이 프로젝트에 보관해. API 키는 `~/.config/secrets`에서 공용으로 관리해.

Finder에서는 `run_mvsep.command`로 현재 계획을 실행할 수 있어.
현재 계획은 Universe·KICK BACK용이며 기존 결과 12개를 재사용해.
다른 곡은 원음과 악기 지도를 먼저 확인하고 새 계획·작업 폴더를 만들어.

[로컬 실행 계약](docs/mvsep-local-first.md) · [API 배치 계약](docs/mvsep-workflow.md)
· [악기 지도](docs/instrument-map.md) · [상태와 재개](docs/workflow-contract.md)
