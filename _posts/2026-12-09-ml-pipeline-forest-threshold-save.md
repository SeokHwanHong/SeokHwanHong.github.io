---
layout: single
title: "머신러닝 수업 정리 ②: 파이프라인·랜덤 포레스트·기준선과 모델 저장"
date: 2026-12-09 09:10:00 +0900
permalink: /sk-encore-de-2/ml/ml-pipeline-forest-threshold-save/
categories:
  - "SK Encore DE 2기"
subcategory: "수업 내용"
extra_categories:
  - "Machine Learning"
author_profile: true
toc: true
toc_sticky: true
---

## 첫 모델에서 서비스용 모델까지

[①편](/sk-encore-de-2/ml/ml-data-first-model-metrics/)에서 정확도 대신 재현율·정밀도·F1로 모델을 봐야 한다는 것을 확인했다. 이번 글은 STEP 06~10이다. 스케일과 파이프라인, 랜덤 포레스트, 확률 기준선, 실험 기록을 거쳐 최종 모델을 파일로 저장하고 파트 2로 넘길 준비를 한다.

모든 STEP은 ①편과 같은 나누기(`test_size=0.2`, `random_state=42`, `stratify=y`)를 쓴다. 시험용은 56,962건이고 그중 사기는 98건이다.

## 1. 칸마다 단위가 다르다: 스케일

학습용 데이터의 몇 칸만 평균과 표준편차를 보면 단위 차이가 크다.

| 칸 | 평균 | 표준편차 |
| --- | ---: | ---: |
| Time | 94,885.09 | 47,488.42 |
| V1 | 0.00 | 1.96 |
| V14 | -0.00 | 0.96 |
| Amount | 88.18 | 250.72 |

결정 나무는 "이 값이 기준보다 큰가?"만 물어서 단위에 영향을 거의 받지 않는다. 반면 로지스틱 회귀는 칸마다 가중치를 곱해 더하는 모델이라 단위 차이에 민감하다.

| 로지스틱 회귀 | 학습 시간 | 재현율 | 정밀도 | 비고 |
| --- | ---: | ---: | ---: | --- |
| 스케일 없음 | 11.1초 | 0.6735 | 0.7952 | ConvergenceWarning |
| StandardScaler 적용 | 0.3초 | 0.6327 | 0.8267 | 경고 없음 |

스케일 없이 학습하면 1,000번을 반복해도 답을 찾지 못하고 `ConvergenceWarning`을 낸다. 경고 문장 안에 "scale the data"라는 해결책이 적혀 있다. 이때 나온 점수는 학습이 덜 끝난 점수라 비교 기준으로 쓰지 않는다. 끝까지 학습한 로지스틱 회귀의 재현율 0.63은 결정 나무(0.78)보다 낮다. 문제마다 잘 맞는 모델이 다르다.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)                 # 학습용으로만 fit
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
```

스케일러는 반드시 학습용으로만 `fit`하고, 시험용에는 `transform`만 한다. 시험용의 평균까지 섞어 맞추면 미래 정보를 미리 보는 셈이 된다.

### 스케일러를 빠뜨리면 생기는 일

스케일한 데이터로 학습한 모델에 원래 `X_test`를 넣으면, 사기라고 답한 건수가 75건에서 20건으로 바뀐다. 오류는 나지 않고 칸 이름 경고 하나만 뜬다. 서비스에서 이런 실수를 하면 알아채기 어렵다.

### 파이프라인으로 묶기

```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)
pipe.predict(X_test)        # 재현율 0.6327, 정밀도 0.8267
```

파이프라인은 `fit`할 때 스케일러를 학습용으로만 맞추고, `predict`할 때 자동으로 `transform`한다. 결과는 따로 스케일했을 때와 같고, 스케일러를 빠뜨리는 실수가 구조적으로 막힌다. 파이프라인 안에는 학습용 `Amount` 평균(88.18) 같은 값이 저장되어 있어서, 모델 파일을 저장하면 이 숫자도 함께 저장된다.

## 2. 랜덤 포레스트: 나무 백 그루의 다수결

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
```

학습은 CPU 2개 환경에서 약 89초, 일반 노트북에서는 20초~1분 정도 걸린다. 같은 기준으로 비교하려고 점수표 함수를 만들어 세 모델을 나란히 놓았다.

```python
def score(name, pred):
    return {"모델": name,
            "재현율": round(recall_score(y_test, pred), 4),
            "정밀도": round(precision_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
            "놓친 사기": int(((y_test == 1) & (pred == 0)).sum())}
```

| 모델 | 재현율 | 정밀도 | F1 | 놓친 사기 |
| --- | ---: | ---: | ---: | ---: |
| 결정 나무 (깊이 5) | 0.7755 | 0.8941 | 0.8306 | 22 |
| 로지스틱 회귀 (파이프라인) | 0.6327 | 0.8267 | 0.7168 | 36 |
| 랜덤 포레스트 (100그루) | 0.8163 | 0.9412 | 0.8743 | 18 |

랜덤 포레스트는 놓친 사기와 괜히 막은 정상 거래가 함께 줄었다(혼동 행렬 `[[56859, 5], [18, 80]]`). 이후로는 랜덤 포레스트를 쓴다.

깊이 제한이 없어서 나무마다 깊이가 20~25단계까지 내려가고, 그루마다 데이터를 다르게 뽑아서 깊이도 제각각이다. `feature_importances_`로 많이 참고한 칸을 보면 V17(0.17), V14(0.14), V12(0.13), V10(0.07) 순이다. 중요도를 모두 더하면 1이다.

나무를 10그루로 줄이면 학습은 8.7초로 열 배 가까이 빨라지고 F1은 0.8619로 조금만 떨어진다. 점수와 속도 중 무엇을 택할지는 서비스 조건에 달려 있으니, 실험할 때 둘 다 기록한다.

## 3. 확률과 기준선: 몇 %부터 사기라고 할까

`predict_proba`는 줄마다 [정상일 확률, 사기일 확률]을 돌려준다. 랜덤 포레스트에서 확률 0.01은 백 그루 중 한 그루가 사기라고 답했다는 뜻이다.

```python
proba = rf.predict_proba(X_test)[:, 1]
pred_05 = (proba >= 0.5).astype(int)
(pred_05 == rf.predict(X_test)).all()   # True
```

`predict`는 확률 0.5 이상을 1로 바꾼 결과와 같다. 이 0.5를 직접 정할 수 있다는 것이 핵심이다. 모델을 다시 학습하지 않고 숫자 하나만 바꿔도 결과가 달라진다.

| 기준선 | 잡음 | 괜히 막음 | 놓침 | 재현율 | 정밀도 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 87 | 34 | 11 | 0.888 | 0.719 |
| 0.2 | 86 | 22 | 12 | 0.878 | 0.796 |
| 0.3 | 86 | 14 | 12 | 0.878 | 0.860 |
| 0.4 | 84 | 6 | 14 | 0.857 | 0.933 |
| 0.5 | 80 | 5 | 18 | 0.816 | 0.941 |
| 0.6 | 76 | 2 | 22 | 0.776 | 0.974 |
| 0.7 | 71 | 2 | 27 | 0.724 | 0.973 |
| 0.8 | 61 | 2 | 37 | 0.622 | 0.968 |
| 0.9 | 50 | 1 | 48 | 0.510 | 0.980 |

기준선을 내리면 놓침이 줄고 괜히 막음이 늘어난다. 실무에서는 이 표를 업무 담당자에게 보여 주고 "사기 한 건을 더 잡는 대신 정상 손님 몇 명을 불편하게 해도 되는가"를 함께 정한다. 수업에서는 0.5를 그대로 쓰고, 파트 2에서 이 값을 API 설정으로 꺼낸다.

표를 만들 때 `np.arange(0.1, 1.0, 0.1)`을 그대로 쓰면 0.30000000000000004 같은 값이 생겨, 확률이 정확히 0.3인 거래가 빠진다. 그래서 `np.round(..., 1)`로 감쌌다.

### 기준선과 상관없는 지표: 평균 정밀도

```python
from sklearn.metrics import average_precision_score
average_precision_score(y_test, proba)   # 0.8734
```

평균 정밀도(AP)는 사기를 확률 순위 위쪽에 얼마나 잘 모았는지를 잰다. 정밀도-재현율 곡선 아래 넓이이고, 기준선을 정하기 전에 모델끼리 비교할 때 쓴다. 확률 대신 0·1 답을 넣으면 오류 없이 더 낮은 값(0.7686)이 나온다. 이름에 proba나 score가 들어간 지표에는 확률을 넣어야 한다.

### class_weight="balanced"는 늘 좋을까

불균형 데이터에는 `class_weight="balanced"`를 쓰라는 글이 많다. 이 데이터에서는 오히려 재현율 0.7857, 정밀도 0.9059, AP 0.8629로 기본 설정보다 조금 낮았다. 남이 추천한 설정도 내 데이터로 직접 재 보고 골라야 한다.

## 4. 실험 노트

설정을 받아 점수를 돌려주는 함수를 만들고 여러 설정을 비교했다.

```python
def run(params):
    model = RandomForestClassifier(n_jobs=-1, random_state=42, **params)
    t0 = time.time()
    model.fit(X_train, y_train)
    sec = round(time.time() - t0, 1)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"params": str(params), "학습초": sec,
            "재현율": round(recall_score(y_test, pred), 4),
            "정밀도": round(precision_score(y_test, pred), 4),
            "F1": round(f1_score(y_test, pred), 4),
            "AP": round(average_precision_score(y_test, proba), 4)}
```

`**params`는 사전을 풀어서 `이름=값`으로 넣는다. `run({"n_estimators": 50})`은 `RandomForestClassifier(n_estimators=50, ...)`과 같다.

| 설정 | 학습 시간 | 재현율 | 정밀도 | F1 | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50그루, 깊이 12 | 31.5초 | 0.8265 | 0.9310 | 0.8757 | 0.8695 |
| 100그루 | 87.3초 | 0.8163 | 0.9412 | 0.8743 | 0.8734 |
| 100그루, 깊이 8 | 42.0초 | 0.7857 | 0.9506 | 0.8603 | 0.8586 |
| 100그루, 깊이 12, balanced | 30.9초 | 0.8265 | 0.7168 | 0.7678 | 0.8236 |

F1이 거의 같다면 빠르고 작은 모델을 고른다. 예측도 빠르고 파일도 작고 재학습 시간도 덜 든다. 최종 모델은 **50그루, 깊이 12**로 정했다. 깊이를 제한하면 학습용 데이터를 덜 외워서 처음 보는 거래를 더 잘 맞히기도 한다.

결과는 `logs/experiments.csv`에 실험 시각과 함께 덧붙여 저장했다. 엑셀에서 한글이 깨지지 않게 `encoding="utf-8-sig"`를 쓴다. 다만 셀을 다시 실행하면 같은 실험이 중복으로 쌓여도 막을 장치가 없다.

### 재현성

같은 설정으로 다시 실험하면 F1과 AP가 완전히 같다(0.8757, 0.8695). `random_state=42`로 무작위의 출발점을 고정했기 때문이다. `random_state`를 빼고 두 번 돌리면 0.8743과 0.8667처럼 조금씩 달라진다. 점수가 0.01 올랐을 때 설정 덕분인지 우연인지 구분하려면 무작위성을 고정해야 한다. 이것이 재현성이고, MLOps에서 가장 먼저 지켜야 할 조건이다.

### CSV 실험 노트에 빠진 것

수업 마지막 질문은 "F1이 가장 높았던 실험의 모델 파일은 어디 있나?"였다. 답은 "없다"이다. `run()` 안의 모델은 함수가 끝나면 사라진다. CSV에 빠진 것을 정리하면 다음과 같다.

1. 모델 파일 자체
2. 어떤 데이터로 학습했는지
3. 어떤 코드였는지
4. 누가, 어느 PC에서, 어떤 패키지 버전으로 돌렸는지

이것들을 자동으로 남겨 주는 도구가 파트 2에서 배울 MLflow다.

## 5. 모델을 파일로 저장하기

최종 설정으로 다시 학습하고 joblib으로 저장한다.

```python
import joblib

PARAMS = {"n_estimators": 50, "max_depth": 12}
THRESHOLD = 0.5
final = RandomForestClassifier(n_jobs=-1, random_state=42, **PARAMS).fit(X_train, y_train)
joblib.dump(final, "models/fraud_rf.joblib")      # 0.61 MB
```

깊이 제한 없는 100그루 모델을 저장하면 2.52MB로 네 배 넘게 커진다. 파트 4에서 이 파일을 Docker 이미지에 넣고 파트 5에서 여러 대에 띄우므로, 점수가 같다면 작은 모델이 유리하다.

### 송장 역할을 하는 meta.json

모델 파일만으로는 어떤 칸을 어떤 순서로 넣어야 하는지 알 수 없다. 그래서 메타 정보를 따로 저장한다.

| 키 | 내용 |
| --- | --- |
| `name` | `fraud_rf` |
| `params` | `{"n_estimators": 50, "max_depth": 12}` |
| `threshold` | 0.5 |
| `features` | 칸 이름 30개, 학습 때 순서 그대로 |
| `metrics` | recall 0.8265, precision 0.931, f1 0.8757, ap 0.8695 |
| `train_rows` | 227,845 |
| `trained_at`, `sklearn_version` | 만든 시각과 버전 |

파트 2의 API와 MLflow가 이 키 이름을 그대로 읽기 때문에 영어로 쓴다.

### 다시 불러서 확인하기

메모리의 모델을 지우고 파일에서 불러와 예측을 비교하면 0·1 답은 전부 같다. 확률은 최대 1.4e-17 정도 차이가 날 수 있다. `n_jobs=-1`로 여러 코어가 나무의 확률을 나눠 더하면서 더하는 순서가 조금씩 바뀌기 때문이다. 그래서 확률은 `==` 대신 차이가 충분히 작은지로 비교한다.

웹에서 들어오는 거래는 사전(JSON) 모양이다. `pd.DataFrame([tx])`처럼 대괄호로 감싸 1줄짜리 표로 만들어 넣는다. 파트 2의 API 안에도 이 코드가 그대로 들어간다.

```python
loaded = joblib.load("models/fraud_rf.joblib")
one = pd.DataFrame([tx])
p = loaded.predict_proba(one)[0, 1]
print("막는다" if p >= THRESHOLD else "통과")
```

### 일부러 틀려 본 두 가지

- **칸 순서를 뒤집어 넣기:** `Feature names must be in the same order as they were in fit` 오류가 난다. 칸 이름이 있으니 거절해 준 것이다. 숫자 배열로 넣었다면 오류 없이 엉뚱한 확률이 나왔을 것이다.
- **Amount 칸을 빼고 넣기:** 마찬가지로 오류가 난다. `reindex(columns=meta["features"])`로 순서는 맞출 수 있지만 빠진 칸은 NaN이 되어 여전히 예측할 수 없다. 그래서 파트 2의 API는 모델에 넣기 전에 입력을 검증한다.

마지막으로 파트 2에서 API를 시험할 거래 다섯 건(정상 3건, 사기 2건)을 `data/sample_tx.json`에 저장했다. 정답(`label`)과 거래(`tx`)를 나눠 담은 이유는, API에는 거래만 보내고 돌아온 답을 정답과 맞춰 보기 위해서다. 실제 서비스에서는 정답이 손님의 사기 신고 뒤에야 늦게 들어온다.

파트 1이 파트 2로 넘기는 파일은 세 개다.

| 파일 | 역할 |
| --- | --- |
| `models/fraud_rf.joblib` | 학습된 모델 |
| `models/fraud_rf_meta.json` | 설정·기준선·칸 순서·점수 |
| `data/sample_tx.json` | API 시험용 거래 5건 |

## 정리

- 단위가 다른 칸은 스케일하고, 스케일러와 모델은 파이프라인으로 묶어 실수를 막는다.
- 랜덤 포레스트가 세 모델 중 재현율·정밀도·F1이 모두 가장 좋았다.
- 기준선은 모델을 다시 학습하지 않고 바꿀 수 있는 업무 결정이다. 기준선과 무관한 비교에는 AP를 쓴다.
- 점수가 비슷하면 빠르고 작은 모델을 고르고, `random_state`로 재현성을 지킨다.
- 모델 파일과 함께 칸 순서가 담긴 메타 정보를 저장해야 서비스에서 안전하게 쓸 수 있다.

다음 글에서는 분류에서 회귀로 넘어가 Store Sales 매출을 예측한다.
