# Army TIGER+ 전술 RAN 슬라이싱 시뮬레이션

논문 「Army TIGER+형 AIoT 전술환경을 위한 RAN 슬라이싱 자원배분 정책 비교분석」의 실험 코드 저장소예요.

## 처음이라면

1. [`docs/01_설치가이드.md`](docs/01_설치가이드.md) 순서대로 설치
2. [`docs/02_시뮬레이션_설계.md`](docs/02_시뮬레이션_설계.md)에서 실험 구성과 이유 확인
3. [`docs/03_팀_작업방식.md`](docs/03_팀_작업방식.md)에서 역할과 Git 사용법 확인
4. [`docs/04_PC_실행가이드.md`](docs/04_PC_실행가이드.md)로 채널 생성·실험을 PC에서 실행
5. [`docs/05_추가_고려사항.md`](docs/05_추가_고려사항.md): 검토할 항목 (부하 증가 유형 A/B, 국내 5G 환경과의 차이)
6. 재생 뷰어(`viewer/`): 정책별 결과를 지도 위에서 재생. 만드는 법은 docs/04 8절

## 빠른 실행 (설치를 마친 뒤)

```bash
source .venv/bin/activate
python stage1_montecarlo/mc_preliminary.py --out results/stage1   # 1단계: 논문 4.2절 재현
bash stage2_ran/setup_nahum.sh                                     # 원저자 시뮬레이터 받기 (처음 한 번)
python stage2_ran/smoke_test.py                                    # 2단계: 시뮬레이터 동작 확인
```

## 폴더 구조

```
docs/                 설치·설계·협업 문서
stage1_montecarlo/    몬테카를로 예비실험 (논문 4.2절)
stage2_ran/           정밀 RAN 시뮬레이션 (논문 4.1절)
  setup_nahum.sh        원저자 코드 설치 (버전 고정)
  requirements-lock.txt 원저자와 같은 패키지 버전
  smoke_test.py         설치 확인용 짧은 실행
  channel/              Octave용 채널 생성 패치, 형식 변환
  tactical/             전술 시나리오·채널·정책·지표 (3단계)
  external/             원저자 코드가 설치되는 곳 (저장소에는 안 올라감)
results/              실험 결과 요약 (csv, json, png)
```

## 진행 상황

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 몬테카를로 예비실험 재현 | 완료 — 논문 수치 재현 확인, 정적 E 추가 |
| 2 | 원저자 시뮬레이터 설치·스모크 테스트, Octave 채널 생성 | 코드 완료, 팀원별 설치 확인 필요 |
| 3 | 전술 시나리오 이식 | 진행 중 — 상향링크·반경 250 m 확정, 채널 생성 가능 |
| 4 | 비교 정책 구현 | 예정 |
| 5 | 학습·시험 실행 | 예정 |
| 6 | 분석·발표 자료 | 예정 |

## 참고

- 원저자 코드: [lasseufpa/intent_radio_sched_multi_slice](https://github.com/lasseufpa/intent_radio_sched_multi_slice) (MIT License), 커밋 `1db86f3` 고정
- C. V. Nahum et al., "Intent-Based Radio Scheduler for RAN Slicing: Learning to Deal With Different Network Scenarios," IEEE Transactions on Mobile Computing, 2026.
