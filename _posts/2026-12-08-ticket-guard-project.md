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

### 2.1 시스템 구성: 업무 처리와 분석을 분리하다

![Django 예매 웹이 Kafka 공통 토픽으로 이벤트를 발행하고, Raw Consumer와 Spark ingest·flow·network가 병렬로 소비해 MongoDB의 각 DB에 저장하는 전체 시스템 구조](/images/ticket-guard/system-architecture.png)

시스템은 네 구간으로 나뉜다.

| 구간 | 구성요소 | 하는 일 |
| --- | --- | --- |
| 01 웹 입력·상태 | Django 예매 웹, `ticketguard_web_state` | 로그인·대기열·보안문자·좌석 선택·예매 확정을 처리하고 업무 상태(계정, 예매, 재고, 세션, 정책, Outbox)를 저장한다. 브라우저·서버 이벤트를 만든다. |
| 02 이벤트 전달 | Kafka `ticketguard.events.v1` | 모든 이벤트를 **하나의 공통 토픽**에 발행한다. |
| 03 병렬 소비·처리 | Raw Consumer, Spark ingest·flow·network | 같은 토픽을 **서로 독립된 네 소비자**가 각자 읽는다. |
| 04 결과 저장·조회 | `ticketguard_raw`, `ticketguard`, `ticketguard_flow`, 관리자 대시보드 | 원본, 정제·이상 관측, 사용자 흐름·네트워크 결과를 용도별 DB에 저장하고, 대시보드는 공개된 결과만 읽는다. |

이 구조의 핵심은 **예매 업무와 분석을 Kafka로 끊어 낸 것**이다. 예매 웹은 이벤트를 발행하는 데서 책임이 끝나고, Spark가 늦거나 실패해도 예매는 계속된다. 반대로 분석 쪽은 원본과 결과를 따로 저장하기 때문에, 분석 로직을 바꿔도 원본으로 다시 계산할 수 있다.

공통 토픽 하나를 여러 소비자가 나눠 읽게 한 이유도 같다. 원본 보관, 정제, 사용자 흐름, 네트워크 집계는 처리 속도와 실패 양상이 다르다. 소비자 그룹을 나누면 한 경로가 밀리거나 재시작해도 다른 경로의 오프셋에는 영향이 없다.

### 2.2 데이터 수집: 예매 7단계에서 무엇을 기록하나

![로그인부터 예매 확정까지 7단계별 수집 데이터와 예외 처리, 공통 관측 식별자, Kafka 이후의 원본 적재·정제 분석 흐름을 정리한 그림](/images/ticket-guard/booking-event-flow.png)

예매 흐름은 **로그인 → 공연 탐색 → 공연·회차 선택 → 대기열 → 보안문자 → 좌석·수량 선택 → 예매 확정**의 7단계다. 단계마다 정상 진행 이벤트(`queue_enter`, `captcha_wrong`, `seat_select`, `booking_confirm_success` 등)와 예외 사유(`NOT_OPEN`, `CAPTCHA_LIMIT`, `SEAT_SOLD`, `INSUFFICIENT_STOCK` 등)를 함께 남긴다.

모든 단계에는 공통 관측 정보가 붙는다.

| 공통 관측 | 필드 | 쓰임 |
| --- | --- | --- |
| 연결 식별자 | `eventId`, `userId`, `bookingAttemptId`, `pageInstanceId`, `showId`, `scheduleId` | 흩어진 기록을 같은 사용자·같은 예매 시도로 다시 묶는다. |
| 시각·출처·결과 | `occurredAt`, `receivedAt`, 브라우저/서버 출처, 성공·실패·오류 코드 | 구간별 지연을 계산하고, 실패를 원인별로 구분한다. |
| 기술 관측 | HTTP 요청·응답·상태 코드, 성능, 브라우저 오류 | 서버 오류와 업무상 거절(좌석 경쟁 등)을 구분한다. |

**수집 단계에서 정답과 운영 데이터를 섞지 않았다.** QA의 정답표·봇 설정·실험 결과는 QA 전용 DB에만 두고, 운영 이벤트와 업무 DB에는 정답 라벨을 넣지 않는다. 시스템이 정답을 보고 판정하는 일을 구조적으로 막기 위해서다.

> TODO: 수집 데이터 세부 명세 요약 (이벤트 종류 수, v1/v2 스키마 차이)

### 2.3 Kafka–Spark 파이프라인: 병렬 소비와 공개 절차

![웹 입력·이벤트 발행·Kafka·병렬 소비(Raw Consumer, Spark ingest, flow, network)·MongoDB 저장 공개·대시보드 조회의 다섯 구간과 원본 대조, 공개 포인터 교체, 실패 시 공개 보류를 표시한 데이터 파이프라인 도식](/images/ticket-guard/kafka-spark-pipeline.png)

위 도식은 이벤트 한 건이 화면에 보이기까지 거치는 다섯 구간이다.

1. **데이터 입력**: 업무 요청(`/api/action/`), 브라우저 관측(`/api/capture/`), 서버 관측이 들어온다.
2. **이벤트 발행**: 발행기가 형식 검증과 민감값 정제를 하고, `eventId`로 중복·내용 충돌을 확인한다. 큰 이벤트는 청크로 나눠 비동기로 발행하고, 일부 서버 업무 이벤트는 Outbox를 거친다.
3. **병렬 소비·처리**: 같은 토픽을 네 경로가 각자 소비한다.
4. **MongoDB 저장·공개**: 경로마다 결과를 저장하고, 검증이 끝난 결과만 공개 상태로 바꾼다.
5. **대시보드 조회**: 관리자 화면은 버전·계약·관측 상태를 확인한 뒤 렌더링한다.

| 경로 | 입력 | 처리 | 저장 DB |
| --- | --- | --- | --- |
| A. Raw Consumer | Kafka | 종류별 분류, 원문·전송 위치 보존, 저장 확인 후 오프셋 커밋 | `ticketguard_raw` |
| B. Spark ingest | Kafka 직접 | 정규화, 격리, 이상 판정, 이벤트 집계 | `ticketguard` |
| C. Spark flow | Kafka + **원본 대조** | 사용자 흐름 재계산, 사전 모니터링 | `ticketguard_flow` |
| D. Spark network | Kafka + **원본 대조** | 서버 요청·오류·지연 집계 | `ticketguard` |

이 파이프라인에서 가장 신경 쓴 설계 원칙은 세 가지다.

**① "완료"를 단계별로 구분했다.** `Kafka 발행 확인 ≠ 원본 적재 완료 ≠ 처리 완료 ≠ 지표 공개 ≠ 화면 조회 완료`. 웹이 202를 돌려줬다고 DB에 저장된 것이 아니고, DB에 결과가 있다고 화면에 보여도 되는 것도 아니다. 각 단계의 성공을 따로 기록해야 이벤트가 어디서 멈췄는지 추적할 수 있다.

**② flow·network는 원본과 대조한다.** Kafka에서 읽은 메시지를 `source·topic·partition·offset`으로 원본 DB에서 다시 찾아 내용이 같은지 확인한다. 원본 적재가 Spark보다 늦을 수 있어서 기본 최대 10초까지 기다리고, 일치하지 않거나 청크가 덜 모이면 새 결과를 공개하지 않는다. ingest는 정제가 목적이라 원본 대조 없이 Kafka를 직접 읽는다.

**③ 저장과 공개를 분리했다.** flow·network는 버전별 요약과 시계열을 다 쓴 뒤 **공개 포인터만 교체**한다. 사전 모니터링은 범위별 검증 결과를 하나의 버전으로 공개하고, 이상 관측은 범위별 집계를 갱신한 뒤 health를 확인한다. 실패하거나 관측되지 않은 값은 0으로 채우지 않는다.

종단 간 exactly-once를 주장하지는 않는다. 대신 실패 구간마다 다른 장치를 뒀다. 발행은 `eventId` 중복 확인, 원본은 전송 위치 기준 멱등 저장, Spark는 체크포인트와 복구 상태 DB, 공개는 버전·포인터가 맡는다.

> 도식은 2026-11-24 `db` 브랜치 기준이다. 이후 AWS 환경 튜닝에서 ingest·network 처리 주기를 1초로 줄였다 (3.4 참고).

### 2.4 데이터 저장 구조: 7개 논리 DB

![ticketguard_web_state, ticketguard, ticketguard_flow, ticketguard_pipeline_state, ticketguard_raw, ticketguard_qa, ticketguard_qa_archive 7개 논리 DB와 64개 컬렉션·뷰, 32개 컬렉션 관계를 표시한 컬렉션 관계도](/images/ticket-guard/mongodb-collections.png)

MongoDB 하나 안에 **7개 논리 DB, 64개 컬렉션·뷰**를 용도별로 나눴다.

| 논리 DB | 역할 | 대표 컬렉션 |
| --- | --- | --- |
| `ticketguard_web_state` | 예매 업무와 서버 정책 상태 | `booking_attempts`, `bookings`, `purchases`, `booking_inventory`, `outbox`, `web_sessions` |
| `ticketguard_raw` | 원본 보관 | `behavior_events`, `booking_events`, `auth_events`, `http_events`, `raw_chunks`, `unclassified_events` |
| `ticketguard` | 정제·격리·이상 관측·네트워크 결과 | `clean_events`, `quarantine_events`, `anomaly_*`, `network_versions`, `network_public` |
| `ticketguard_flow` | 사용자 흐름·사전 모니터링 | `flow_versions`, `flow_series`, `flow_public`, `early_*` |
| `ticketguard_pipeline_state` | 분석 작업의 처리·복구 상태 | `chunks`, `assembled`, `batches`, `guards`, `meta` |
| `ticketguard_qa` | QA 시험과 채점 | `runs`, `answer_keys`, `bot_versions` |
| `ticketguard_qa_archive` | (선택) 종료 시험 전달 | 승인된 시험 요약·판정 |

나누는 기준은 **누가 쓰고 누가 읽는가**였다. 업무 DB는 예매 웹만 쓰고, 원본 DB는 Raw Consumer만 쓴다. 분석 결과 DB는 Spark가 쓰고 관리자 화면과 QA는 읽기 전용 계정으로만 읽는다. DB마다 계정과 권한을 따로 만들어 한 구성요소의 실수가 다른 데이터를 망가뜨리지 않게 했다.

공개용 조회는 `flow_read_current`, `network_read_series` 같은 **뷰(VIEW)**로 만들었다. 대시보드는 공개 포인터를 직접 따라가지 않고, 공개된 버전과 조인된 뷰만 읽는다.

### 2.5 실행 환경

| 구분 | 구성 |
| --- | --- |
| 서버 | AWS EC2 `t3.medium` 한 대(서울 리전), Docker Compose로 전체 컨테이너 실행 |
| 외부 공개 | Nginx 게이트웨이만 공개, 관리자·QA 화면은 관리자 인증 후 연결 |
| DB 접근 | MongoDB 포트 비공개, SSM Session Manager 포트 포워딩으로만 접속 |
| 인프라 코드 | 콘솔로 만든 리소스 32개를 Terraform으로 import (팀원 설호현 담당) |

> TODO: 컨테이너 구성(서비스 수, compose 파일 분리 기준)과 로컬·AWS 환경 차이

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

> TODO: 통일 전후로 겪은 문제 (컬렉션 관계도는 2.4 참고)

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
