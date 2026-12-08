---
layout: single
title: "Ticket Guard: 티켓 예매 이상행위 탐지를 위한 데이터 파이프라인"
date: 2026-12-08 22:00:00 +0900
permalink: /projects/ticket-guard/
categories:
  - "SK Encore DE 2기"
subcategory: "프로젝트"
author_profile: false
toc: true
toc_sticky: true
---

[프로젝트 저장소](https://github.com/seoloo/Ticket_Guard) · [README](https://github.com/seoloo/Ticket_Guard/blob/main/README.md)

**Ticket Guard**는 공연 예매 과정에서 일어나는 행동을 기록하고, 매크로가 의심되는 행동을 운영자가 근거와 함께 살펴볼 수 있게 만든 **모의 예매 서비스**다. 2026년 11월 한 달 동안 3인 팀으로 진행했고, 나는 **DB · 데이터 파이프라인 · 이상탐지**를 맡았다.

> TODO: 프로젝트를 한 문단으로 소개하는 도입부 (왜 이 주제를 골랐는지, 무엇이 가장 어려웠는지)

## 1. 프로젝트 개요

### 1.1 무엇을 만들었나

공연 예매는 오픈 직후 짧은 시간에 요청이 몰리고, 한정된 좌석을 여러 사람이 동시에 고른다. 매크로의 빠른 진입과 반복 요청은 일반 관람객의 기회를 빼앗는다. 팀은 예매 순서, 요청 간격, 대기열 재진입, 보안문자 시도, 좌석 선택, 실제 구매 결과를 **하나의 예매 시도로 연결해 의심 신호와 판단 근거를 남기는 것**을 목표로 잡았다.

| 항목 | 내용 |
| --- | --- |
| 기간 | 2026년 11월 (11/3 ~ 11/30) |
| 형태 | 3인 팀 프로젝트 |
| 주요 기술 | Django, Kafka, Spark Structured Streaming, MongoDB, FastAPI, Docker Compose, AWS EC2 |
| 내 역할 | **DB · 데이터 파이프라인 · 이상탐지** |

### 1.2 팀 구성

| 팀원 | 담당 |
| --- | --- |
| 류지예 (팀장) | Frontend · UI · 문서화 (예매·관리자 화면, 공통 테마, README·발표자료) |
| 설호현 | QA · 매크로 봇 · 배포 (QA 대시보드, 자동화 시험, AWS 실행 환경) |
| **홍석환 (나)** | **DB · 데이터 파이프라인 · 이상탐지** (MongoDB·Kafka·Spark 연결과 적재, 이상탐지 로직, 관리자 지표) |

예매 웹, 데이터 파이프라인, QA를 모두 직접 만든 이유는 **정상 사용자와 봇의 정답을 알고 있는 데이터**가 필요했기 때문이다. QA가 정답표(Ground Truth)를 따로 보관하고, 시스템이 만든 판정을 나중에 대조하는 구조다.

> TODO: 내가 이 역할을 맡게 된 배경, 팀 내 협업 방식(브랜치·PR 흐름 등)

## 2. 전체 아키텍처

예매 기록 한 건이 관리자 화면에 도착하기까지의 흐름은 다음과 같다.

```text
예매 웹(브라우저·서버 이벤트)
   └─▶ Kafka (ticketguard.events.v1)
         ├─▶ Raw Consumer ─▶ MongoDB 원본 보관 (ticketguard_raw)
         └─▶ Spark
               ├─ ingest  : 정제·격리·이상 관측
               ├─ flow    : 사용자 흐름·사전 모니터링
               └─ network : 서버 요청 상태 집계
                     └─▶ MongoDB 결과(버전·공개 포인터) ─▶ 관리자 대시보드
```

> TODO: 아키텍처 다이어그램 이미지 추가 (`/images/ticket-guard/architecture.png`)

핵심 설계는 **업무 처리, 원본 보관, 분석, 결과 조회, QA 채점을 역할별로 나누고, 같은 이벤트 식별자로 다시 연결하는 것**이다. 원본 보관(Raw Consumer)과 분석(Spark)은 같은 Kafka 토픽을 서로 독립된 소비자로 읽는다. 분석이 실패해도 원본은 남고, 원본이 늦게 적재돼도 분석은 원본과 대조하며 기다린다.

| 구성요소 | 역할 |
| --- | --- |
| 예매 웹 | 업무 처리, 서버 정책 적용, 브라우저·서버 이벤트 생성 |
| Kafka | 공통 이벤트 전달과 소비 경로 분리 |
| Raw Consumer | 원문·전송 위치 보관, 종류별 컬렉션 라우팅 |
| Spark ingest / flow / network | 정제·격리·집계, 사용자 흐름, 네트워크 지표 |
| 관리자 대시보드 | 공개된 지표와 탐지·조치 근거 조회 |

## 3. 내 담당 부분

이 프로젝트에서 내가 맡은 일은 **이벤트가 발생한 순간부터 관리자 화면에 지표로 보일 때까지의 데이터 경로 전체**다. 항목마다 무엇을 만들었는지와 왜 그렇게 설계했는지를 코드 기준으로 정리한다.

### 3.1 MongoDB 구성: 저장소를 하나로 통일

**무엇을 했나**

- 초기에는 웹 업무 상태를 SQLite 파일(`web.sqlite3`)에, 로그인 세션을 서명 쿠키에 두고 있었다. 이를 **MongoDB 하나로 통일**했다 ([`f620474`](https://github.com/seoloo/Ticket_Guard/commit/f620474)). 세션은 `web.mongo_sessions`, 업무 상태는 `ticketguard_web_state` DB로 옮겼다.
- 용도별 논리 DB를 나눴다: 웹 업무 상태, 파이프라인 처리 상태, 원본(`ticketguard_raw`), 정제·이상 관측(`ticketguard`), 사용자 흐름(`ticketguard_flow`), QA.
- 최초 구동 시 DB마다 전용 계정과 `readWrite` 권한을 만드는 부트스트랩 스크립트([`mongo/init.js`](https://github.com/seoloo/Ticket_Guard/blob/main/mongo/init.js), `state-init.js`)를 작성하고 테스트로 검증했다.
- 원본 이벤트를 종류별 컬렉션에 적재하는 규칙을 만들었다 (3.3 참고).

**왜 이렇게 설계했나**

- 예매 확정과 "확정 이벤트를 보내야 한다"는 기록이 **한 트랜잭션 안에서** 함께 저장돼야 했다. 업무 상태와 Outbox가 같은 MongoDB에 있어야 트랜잭션 하나로 묶을 수 있다.
- 웹 서버가 여러 대로 늘어나면 파일 DB와 쿠키 세션으로는 상태를 공유할 수 없다.
- DB와 계정을 용도별로 나눠, QA는 시스템 결과를 **읽기만** 하고 관리자 화면은 공개된 결과만 보게 권한을 분리했다.

> TODO: 통일 전후로 겪은 문제, 컬렉션 관계도 이미지

### 3.2 이벤트 수집과 Kafka 전달

**무엇을 했나**

- 서버 이벤트: 로그인·예매 업무 결과와 HTTP 요청 관측을 기록하는 [`web/events.py`](https://github.com/seoloo/Ticket_Guard/blob/main/web/events.py), 이벤트 스키마(`web/event_schema.py`), 요청 관측 미들웨어(`web/middleware.py`).
- 브라우저 텔레메트리: 화면 진입·이탈, 검색, 좌석 선택, 요청·응답·성능·오류를 수집하는 [`static/telemetry.js`](https://github.com/seoloo/Ticket_Guard/blob/main/static/telemetry.js). 네트워크에서 발생하는 데이터 전체를 받도록 입력 구성을 바꿨다.
- 모든 이벤트에 `eventId`, `bookingAttemptId`, `pageInstanceId`, `observationRequestId`와 `occurredAt`·`receivedAt`·`normalizedAt`을 붙였다.
- Kafka 장애 대비 **Outbox 재전송** ([`web/outbox.py`](https://github.com/seoloo/Ticket_Guard/blob/main/web/outbox.py)).

**왜 이렇게 설계했나**

- 화면 클릭, 서버 응답, 예매 결과는 각각 따로 기록된다. 식별자를 공통으로 붙여야 **"같은 예매 시도"로 다시 묶고 구간별 지연을 계산**할 수 있다.
- 업무 처리 직후 Kafka로 바로 보내면, Kafka가 죽었을 때 예매는 됐는데 기록은 사라진다. 그래서 이벤트를 먼저 Outbox에 저장하고 별도 워커가 보낸다. 워커는 MongoDB 리스(lease)로 **한 번에 하나만 활성화**되어 생성 순서를 지키고, 나머지는 대기한다 (at-least-once, 순서 보장).
- 중복 전달은 `eventId`로 걸러내므로, 유실보다 중복을 택하는 쪽이 안전했다.

> TODO: 텔레메트리 수집 범위를 정하면서 고민한 점 (민감값 정제, 큰 이벤트 청크 분할 등)

### 3.3 Raw Consumer: 원문 보관과 저장 확인 후 커밋

**무엇을 했나**

- Kafka 메시지의 원문 바이트와 전송 위치(토픽·파티션·오프셋)를 그대로 보관한다.
- 이벤트 종류에 따라 `behavior_events`, `booking_events`, `auth_events`, `http_events`, `raw_chunks` 등으로 분류하고, 모르는 종류는 `unclassified_events`에 사유와 함께 남긴다 ([`raw_consumer/router.py`](https://github.com/seoloo/Ticket_Guard/blob/main/raw_consumer/router.py)).
- 자동 커밋을 끄고(`enable.auto.commit: False`), **MongoDB 저장 성공을 확인한 뒤에만 오프셋을 동기 커밋**한다 ([`raw_consumer/main.py`](https://github.com/seoloo/Ticket_Guard/blob/main/raw_consumer/main.py)).

**왜 이렇게 설계했나**

- 원본은 나중에 "실제로 무슨 일이 있었는지" 확인하는 최종 근거다. 분석 로직이 바뀌어도 다시 계산할 수 있어야 하므로 **페이로드를 해석하거나 고치지 않고** 라우팅 필드만 본다.
- 자동 커밋을 쓰면 저장 전에 오프셋이 넘어가 유실될 수 있다. 저장 후 커밋하고, 재수신한 메시지는 같은 전송 위치를 키로 **멱등 저장**해 중복도 막았다.
- 파티션 할당이 회수되면 그 배치는 커밋하지 않고 마지막 커밋 위치부터 다시 읽는다.
- 라우팅 규칙에 버전(`raw-routing-v1`)과 지문을 두어, 실행 중인 소비자 그룹의 규칙이 몰래 바뀌지 않게 했다.

> TODO: 장애 주입 시험(`outage_test.py`, `VALIDATION.md`) 결과 요약

### 3.4 Spark 파이프라인

**무엇을 했나**

| 작업 | 처리 내용 | 결과 |
| --- | --- | --- |
| `ingest` | 이벤트 해석·정규화, 정상·격리 분리, 이상 관측 | `clean_events`, `quarantine_events`, `anomaly_*` |
| `user_flow` | 원본 대조, 청크 재조립, 단계별 전환·체류·예매 결과 | `flow_versions`, `flow_series`, `flow_public` |
| `network_metrics` | 원본 대조, 요청 ID별 중복 제거, 서버 요청 상태 | `network_versions`, `network_series`, `network_public` |
| `early_monitor` | 단계별 탐지·서버 조치 집계, 사전 관찰 신호 | `early_*` |

- 결과는 **버전·공개 포인터 방식**으로 게시한다 ([`pipeline/publication.py`](https://github.com/seoloo/Ticket_Guard/blob/main/pipeline/publication.py)). 내용 해시로 버전을 만들고 불변 문서로 저장한 뒤, 저장이 끝나면 공개 포인터만 새 버전으로 옮긴다.
- AWS 환경에 맞춰 설정값을 튜닝했다. ingest 처리 주기를 5초에서 1초로 줄이고, 배치당 Kafka 입력량(`SPARK_MAX_OFFSETS_PER_TRIGGER`)은 2,000까지 늘려 본 뒤 1,000으로 되돌렸다. MongoDB 쓰기는 200건씩 묶었다.

**왜 이렇게 설계했나**

- **형식 검증과 행동 분석을 분리**했다. 형식이 깨진 자료는 격리하고, 정제된 이벤트에서만 이상 신호를 찾는다. 그래야 "데이터가 이상한 것"과 "사용자가 이상한 것"이 섞이지 않는다.
- Raw Consumer와 Spark가 병렬로 소비하므로 Spark가 원본보다 먼저 도착할 수 있다. 그래서 flow·network는 원본을 **최대 10초 동안 0.25초 간격으로 재확인**하며 대조한다.
- 집계 도중 실패하면 반쯤 쓴 결과가 화면에 보일 수 있다. 버전을 먼저 다 쓰고 포인터를 옮기면 **조회 측은 항상 완성된 버전만** 본다. 문서 크기(8MB 상한)를 넘으면 게시를 보류한다.
- 처리 주기와 입력량은 지연과 부하 사이의 절충이다. 관리자 화면이 "지금" 상태를 보여줘야 해서 주기를 줄였고, 입력량은 EC2 자원에 맞췄다.

> TODO: 튜닝 전후 지연 수치 비교, 체크포인트 복구 시험

### 3.5 이상탐지와 서버 정책

**무엇을 했나**

웹 서버가 요청을 처리하는 시점에 즉시 판단하는 정책을 [`web/prevention.py`](https://github.com/seoloo/Ticket_Guard/blob/main/web/prevention.py)에 구현했다.

| 정책 | 기준 | 적용 단위 |
| --- | --- | --- |
| 반복 로그인 실패 | 누적 5회, 성공 시 초기화 | 계정 |
| 오픈 전 반복 요청 | 직전 2초 내 `NOT_OPEN` 10회 | 계정·공연·회차 |
| 반복 재입장 | 직전 2초 내 새 예매 시도 10개 | 계정·공연·회차 |
| 반복된 잘못된 선택 | 직전 5초 내 지정 오류 10회 | 예매 시도 |
| 구매 한도 | 유효 구매량 + 요청량이 4매 초과 | 계정·공연·회차 |

위반하면 300초 동안 제한하고, 적용한 정책과 버전을 이벤트에 함께 남긴다. Spark `early_monitor`는 단계별(로그인, 대기열, 좌석 선택, 확정) 탐지와 서버의 실제 조치를 따로 집계한다.

**왜 이렇게 설계했나**

- **즉시 막아야 하는 것과 관찰할 것을 나눴다.** 웹 서버는 Spark 결과를 기다리지 않고 정책을 적용하고, Spark는 사후에 관찰 신호를 게시한다. 스트리밍 지연이 예매 차단에 영향을 주지 않게 하기 위해서다.
- **좌석 경쟁은 위반으로 세지 않는다.** 이미 팔린 좌석(`SEAT_SOLD`) 때문에 다시 누른 확정 요청은 정상 재시도로 제외했다. 실제 실험에서도 확정 실패 37건이 모두 좌석 경쟁이었고 위반으로 오탐하지 않았다.
- 판정마다 규칙·버전·기준값·관측값·관련 이벤트를 남겨, QA 정답표와 대조하고 운영자가 이유를 확인할 수 있게 했다.

> TODO: 임계값을 정한 근거, 오탐 사례

### 3.6 관리자 대시보드 지표

**무엇을 했나**

- 사용자 흐름, 네트워크 상태, 이상탐지(사전탐지·사후처리) 지표를 MongoDB에 연결해 관리자 화면에 게시했다.
- 실시간 갱신을 넣었다. 처음에는 30초 주기였고, 이후 **1초마다 재조회하고 최근 10초 시계열만** 보여주도록 바꿨다. 긴 이상탐지 추이는 30초마다 갱신한다.

> TODO: 대시보드 캡처 (`/images/ticket-guard/admin-flow.png`, `admin-network.png`, `admin-anomaly.png`)

**왜 이렇게 설계했나**

- 대시보드는 **공개 포인터가 가리키는 결과만** 읽는다. 집계 중인 미완성 데이터가 보이지 않는다.
- DB 조회 실패, 미공개, 오래된 자료를 **0건이나 샘플 값으로 대체하지 않고** `미관측` 상태로 표시한다. "요청이 없다"와 "모른다"를 구분해야 운영자가 잘못 판단하지 않는다.
- 재조회가 실패하면 이전 화면과 실패 상태를 유지하고 다음 주기에 다시 시도한다.

## 4. 트러블슈팅

> TODO: 트러블슈팅 사례 정리
>
> - 문제 상황
> - 원인
> - 해결 방법
> - 결과

## 5. 결과와 배운 점

> TODO: 실험 결과 요약 (README 2.13: 44계정·56시도·443 HTTP 요청, 재시도 후 회복률 93.1% 등)

> TODO: 배운 점
