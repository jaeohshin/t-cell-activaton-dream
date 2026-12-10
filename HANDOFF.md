# 핸드오프 — 창을 닫아도 계속 돌아갑니다

작성 2026-12-10 00:08.

## 지금 돌아가는 것

두 프로세스 모두 Claude 세션에서 **분리**되어 있습니다 (`PPID 1`, 자체 세션).
창을 닫아도, 로그아웃해도 죽지 않습니다. 재부팅하면 죽습니다.

| 프로세스 | PID | 상태 |
|---|---|---|
| Boltz-2, TCRαβ-pMHC 복합체 741개 접힘 | 407459 | 81/741, 남은 시간 약 3시간 50분 |
| `runs/finish_all.sh` — 남은 파이프라인 전체 | 436557 | Boltz 종료 대기 중 |

## 확인 방법

```bash
cat  /data/work/dream/runs/finish_all.state      # 단계별 한 줄 요약 (가장 유용)
tail -f /data/work/dream/runs/finish_all.log     # 전체 출력
tail -c 300 /data/work/dream/runs/boltz_cplx.log | tr '\r' '\n' | tail -1   # Boltz 진행률
pgrep -af finish_all.sh                          # 아직 사는지
```

## `finish_all.sh`가 순서대로 하는 일

1. Boltz-2 종료 대기 (최대 6시간, 그 후엔 포기하고 진행)
2. `m13b_enfoldx_features.py` — enFoldX의 106개 피처를 Boltz-2 출력에서 재현
3. `m13c_enfoldx_model.py` — M13a/b/c (ridge, 앙상블) + 모든 기존 모델을 동일 316행에서 재채점
4. `m15_tcren_official.py` — 공식 TCRen 포텐셜 (5 Å heavy-atom)
5. `m16_ergo2.py` — ERGO-II: 저자 배포 체크포인트 2개 + 우리 split 재학습
6. `aggregate.py` → `results/SUMMARY.csv`, `make_report.py` → `results/REPORT.md`

성질:
- **멱등적** — 각 단계는 산출물이 있으면 건너뜁니다. 죽은 뒤 그냥 다시 실행하면 됩니다.
- **단일 실행** — `flock`으로 잠그므로 두 번 실행해도 둘째는 즉시 빠집니다.
- **한 단계가 실패해도 멈추지 않습니다** — 실패를 state에 적고 다음으로 갑니다.

다시 띄우려면:

```bash
setsid nohup /data/work/dream/runs/finish_all.sh \
  > /data/work/dream/runs/finish_all.log 2>&1 < /dev/null &
```

## 완료 알림

`runs/notify_done.sh` (PID 439370, 분리됨)가 `finish_all.sh` 종료를 감시하다가
`runs/DONE_SUMMARY.md`에 단계별 결과 + 최종 SUMMARY 표를 쓰고 데스크톱 알림을 띄웁니다.

## 보고서·덱 상태

- `results/REPORT.md` — **새 7.5장 "공개 모델을 직접 학습·실행한 결과"**를 추가했습니다
  (`src/report_sota_section.py`). 이 절은 `results/*.json`을 읽어 쓰므로 M13·M15·M16이
  끝나면 **다음 `make_report.py` 실행에서 자동으로 채워집니다** — 체인 마지막 단계가 그것입니다.
  결과 파일이 없을 때도 안전하게 렌더링되는지 양쪽으로 테스트했습니다.
- **발행된 20장 덱은 지금 갱신했습니다** — NetTCR 공식 코드 결과와 편집거리 감사를 반영.
  버전 `1796829435-402a`. https://claude.ai/artifact/FjAH8S4zxcBt6Y7TDvaXK4
  (slug `7742e5bb-a574-46e1-9902-550dfb2273c7`)

## 이 스크립트가 **하지 못하는** 일

M13·M15·M16 최종 수치를 **덱에** 반영하는 것. 아티팩트 발행은 VS Code의 Claude
세션에서만 가능합니다(헤드리스 `claude -p`에는 아티팩트 MCP 서버가 없는 것을 확인했습니다).
REPORT.md는 자동으로 채워지니, 덱이 필요하면 VS Code를 다시 열고 **"덱 갱신해줘"**
한 마디면 됩니다. 덱 소스는 `/data/work/dream/deck`에 보존해 두었습니다.

## 공유 환경을 제가 건드렸습니다 — 알고 계셔야 합니다

`/data/work/chemeleon-admet/env`는 이 프로젝트 전용이 아닌데, NetTCR-2.2를
돌리려다 제가 두 번 바꿨습니다.

1. **TensorFlow** — `tensorflow-cpu==2.16.2`를 깔았는데 이미 `tensorflow 2.22.0`이
   있어서 충돌했고(`libtfkernel_sobol_op.so: undefined symbol`), 되돌리는 과정에서
   `import tensorflow`가 아예 깨졌습니다. `pip install --force-reinstall --no-deps
   "tensorflow==2.22.0"`으로 **복구 완료**, 2.22.0 정상 동작 확인했습니다.
2. **NumPy** — 그 과정에서 1.x → **2.4.6으로 올라갔습니다. 복구하지 않았습니다.**
   torch 2.15.0+cu132, lightgbm 4.7.0, sklearn 1.9.1, pandas 2.3.3, scipy 1.17.1,
   tensorflow 2.22.0 모두 정상 임포트되고 CUDA도 보입니다. 되돌리면 2.x에 맞춰
   재설치된 패키지들이 깨질 위험이 더 커서 그대로 두었습니다.

   이것이 조용한 버그를 하나 만들었습니다: NumPy 2.0에서 `np.trapz`가 제거되어
   `common.auc01()`이 예외를 삼키고 **nan을 반환**하고 있었습니다. AUC0.1은
   IMMREP/이 대회의 주 지표입니다. `np.trapezoid` 폴백으로 고쳤고
   (`src/common.py`), 영향받은 모델(M14)은 재채점했습니다. **23:42 이전에 계산된
   결과는 구 NumPy로 돌았으므로 유효합니다.**

이 환경을 다른 작업에서도 쓰신다면 NumPy 2.4.6으로 올라간 것을 염두에 두십시오.
