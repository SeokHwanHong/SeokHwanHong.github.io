---
layout: single
title: "머신러닝 수업 정리 ①: 카드 사기 데이터와 첫 모델, 정확도의 함정"
date: 2026-12-09 09:00:00 +0900
permalink: /sk-encore-de-2/ml/ml-data-first-model-metrics/
categories:
  - "SK Encore DE 2기"
subcategory: "수업 내용"
extra_categories:
  - "Machine Learning"
author_profile: true
toc: true
toc_sticky: true
---

## 데이터 엔지니어링 다음은 모델

Spark와 Kafka 수업이 데이터를 옮기고 정리하는 쪽이었다면, 이번 과정은 그 데이터로 모델을 만들고 서비스까지 올리는 MLOps 흐름을 다룬다. 전체 과정은 다섯 파트로 나뉘고, 이번에 진행한 파트 1은 scikit-learn으로 모델을 만들고 파일로 저장하는 데까지다.

파트 1은 세 편으로 나눠 정리한다.

1. **이번 글:** 실습 환경, 카드 거래 데이터 탐색, 첫 모델, 평가 지표 (STEP 02~05)
2. 스케일·파이프라인, 랜덤 포레스트, 기준선, 실험 기록, 모델 저장 (STEP 06~10)
3. Store Sales 매출 예측: 회귀 지표, lag 단서와 누수 (STEP 11~13, 마무리 문제)

모든 숫자는 실습 자료의 정답 파일에 기록된 실행 결과다. 학습 시간처럼 PC마다 달라지는 값은 참고만 한다.

## 1. 실습 환경

실습 폴더는 `C:\mlcamp`이고, VS Code에서 `# %%`로 나뉜 셀을 Shift+Enter로 하나씩 실행한다. `lab/` 폴더에 빈칸 문제가, `answer/` 폴더에 정답과 실행 결과가 들어 있다.

| 패키지 | 버전 |
| --- | --- |
| pandas | 3.0.5 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |

scikit-learn은 설치할 때 이름과 import할 때 이름(`sklearn`)이 다르다. 버전이 위와 다르게 찍히면 가상환경이 아닌 전역 파이썬을 고른 경우가 많다.

```python
import pandas, numpy, sklearn, matplotlib, joblib
for m in [pandas, numpy, sklearn, matplotlib, joblib]:
    print(m.__name__, m.__version__)
```

데이터는 두 가지다.

| 자료 | 내용 | 쓰는 곳 |
| --- | --- | --- |
| `data/creditcard.csv` | Kaggle 카드 거래 284,807건 (150,828,752바이트) | STEP 03~10 |
| `data/store-sales/` | Kaggle Store Sales, CSV 7개 | STEP 11~13 |

그래프 한글이 네모(□□□)로 깨지면 글꼴부터 확인한다. matplotlib 기본 글꼴인 DejaVu Sans에는 한글이 없어서 `Glyph ... missing` 경고가 함께 뜬다.

```python
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
```

## 2. 카드 거래 데이터 살펴보기

`creditcard.csv`는 284,807줄 × 31칸이다. 칸은 `Time`, `V1`~`V28`, `Amount`, `Class` 순서이고, 맨 뒤의 `Class`가 정답(0 정상, 1 사기)이다. `V1`~`V28`은 원래 정보를 알아볼 수 없게 변환한 값이다.

```python
df = pd.read_csv("data/creditcard.csv")
df["Class"].value_counts()                 # 0: 284,315 / 1: 492
df["Class"].value_counts(normalize=True)   # 0: 0.998273 / 1: 0.001727
```

사기는 492건, 비율로 0.17%다. 1,000건에 1.7건꼴이다. 0과 1로 된 칸은 평균이 곧 1의 비율이라서 `df["Class"].mean()`으로도 같은 값을 얻는다. 이 극단적인 불균형이 파트 1 전체를 관통하는 주제다.

| 확인한 것 | 결과 | 의미 |
| --- | --- | --- |
| `Amount` 평균 / 중앙값 | 88.35 / 22.00 | 큰 결제 몇 건이 평균을 끌어올림 |
| `Amount` 최댓값 | 25,691.16 | V 칸들과 단위가 전혀 다름 (STEP 06) |
| `Time` 범위 | 0 ~ 172,792초 | 약 48시간, 이틀치 거래 |
| 결측값 | 0개 | 실무 데이터에서는 드문 경우 |
| 완전히 같은 줄 | 1,081줄 | Kaggle 원본과 비교하려고 지우지 않음 |

중복 1,081줄은 같은 시각에 같은 금액으로 찍힌 결제다. 실무라면 실제 두 번 결제된 것인지, 기록만 두 번 남은 것인지 업무 담당자에게 확인하고 지울지 정한다.

정상과 사기의 금액을 나눠 보면 흥미로운 차이가 있다.

```python
df.groupby("Class")["Amount"].agg(["count", "mean", "median"])
```

| Class | 건수 | 평균 | 중앙값 |
| ---: | ---: | ---: | ---: |
| 0 (정상) | 284,315 | 88.29 | 22.00 |
| 1 (사기) | 492 | 122.21 | 9.25 |

사기는 평균이 더 크지만 중앙값은 더 작다. 작은 금액으로 카드가 쓰이는지 먼저 확인하고 큰 결제를 하는 패턴 때문이다. 금액 하나로는 사기를 가를 수 없으니 여러 칸을 함께 보는 모델이 필요하다.

`Time // 3600`으로 시간 칸을 만들어 그래프를 그리면, 정상 거래는 낮에 많고 밤에 줄어드는 물결이 두 번 나온다. 사기 거래는 밤에도 줄지 않고 11시간째, 26시간째 무렵에 몰린다. 리듬이 다르므로 `Time`도 단서가 될 수 있다.

pandas 칸 이름은 대소문자를 구분한다. `df["class"]`처럼 쓰면 `KeyError: 'class'`가 나고, 오류 맨 끝 따옴표 안이 없는 이름이다.

## 3. 머신러닝의 기본 순서: 나누기, 학습, 예측, 채점

정답 칸을 떼어 `X`(문제 30칸)와 `y`(정답 1칸)로 만들고, 학습용 80%와 시험용 20%로 나눈다.

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns="Class")
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```

`train_test_split`은 `X_train, X_test, y_train, y_test` 순서로 돌려준다. 순서를 바꿔 받아도 오류 없이 엉뚱한 값이 들어가므로 주의한다.

### stratify가 필요한 이유

`stratify` 없이 `random_state`만 0~4로 바꿔 나눠 보면 시험용에 들어가는 사기 건수가 매번 달라진다.

| random_state | stratify 없음 | stratify=y |
| ---: | ---: | ---: |
| 0 | 101건 | 98건 |
| 1 | 87건 | 98건 |
| 2 | 84건 | 98건 |
| 3 | 100건 | 98건 |
| 4 | 101건 | 98건 |

원래 비율대로라면 492 × 0.2 = 98.4건이어야 한다. 무작위로 나누면 드문 값이 한쪽으로 쏠리고, 그러면 시험 점수도 나눌 때마다 흔들린다. `stratify=y`는 양쪽의 정답 비율을 똑같이 맞춰 나누라는 뜻이고, 사기처럼 드문 값을 맞히는 문제에서는 늘 붙인다. 이후 모든 STEP은 이 나누기(학습용 사기 394건, 시험용 98건)를 그대로 쓴다.

### 첫 모델: 결정 나무

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(X_train, y_train)
pred = tree.predict(X_test)
accuracy_score(y_test, pred)   # 0.999456
```

정확도는 99.95%다. 숫자만 보면 훌륭한 모델처럼 보이는데, 이 모델을 써도 되는지는 다음 STEP에서 판단한다.

### 한 건만 예측할 때의 모양

모델은 늘 표를 받아 답 목록을 돌려준다. 한 건만 넣을 때도 이중 대괄호로 1줄짜리 표를 만든다.

```python
one = X_test.iloc[[0]]     # (1, 30) DataFrame
tree.predict(one)          # array([0])
```

대괄호를 하나만 쓴 `X_test.iloc[0]`은 Series라서 `ValueError: Expected a 2-dimensional container`가 난다. 오류 문장 뒤의 "Pass a DataFrame containing a single row"가 고치는 방법이다. 학습하지 않은 모델로 예측하면 `NotFittedError`가 나는데, 파트 2에서 저장된 모델 대신 빈 모델을 불러왔을 때 이 오류를 다시 만난다.

## 4. 정확도의 함정

무조건 가장 많은 답(정상)만 쓰는 `DummyClassifier(strategy="most_frequent")`와 비교해 보면 정확도의 한계가 드러난다.

| 모델 | 정확도 | 사기라고 답한 건수 |
| --- | ---: | ---: |
| 게으른 모델 (Dummy) | 99.83% | 0 |
| 결정 나무 | 99.95% | 85 |

두 모델의 정확도 차이는 0.12%p다. 하지만 게으른 모델은 사기 98건을 전부 통과시켰다. 사기가 0.17%뿐인 데이터에서는 아무것도 하지 않아도 정확도가 99.8%가 나온다.

### 혼동 행렬

`confusion_matrix(진짜, 예측)` 순서로 넣는다.

```python
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, pred)
tn, fp, fn, tp = cm.ravel()
```

| | 예측: 정상 | 예측: 사기 |
| --- | ---: | ---: |
| **진짜: 정상** | TN 56,855 (맞게 통과) | FP 9 (괜히 막음) |
| **진짜: 사기** | FN 22 (놓침) | TP 76 (잡음) |

게으른 모델의 혼동 행렬은 `[[56864, 0], [98, 0]]`이다. 오른쪽 열이 전부 0이고, 사기 98건이 모두 왼쪽 아래(놓침)에 있다. `ravel()`은 2×2 표를 왼쪽 위부터 한 줄로 펴서 늘 `tn, fp, fn, tp` 순서로 꺼낸다.

### 재현율, 정밀도, F1

| 지표 | 계산 | 결정 나무 | 게으른 모델 |
| --- | --- | ---: | ---: |
| 재현율 (recall) | TP ÷ (TP + FN) | 0.7755 | 0.0 |
| 정밀도 (precision) | TP ÷ (TP + FP) | 0.8941 | 0 ÷ 0 |
| F1 | 재현율과 정밀도의 조화평균 | 0.8306 | 0.0 |

- **재현율:** 진짜 사기 98건 중 76건을 잡았다. 열 건 중 두 건은 놓친다.
- **정밀도:** 사기라고 막은 85건 중 76건이 진짜 사기였다. 막은 거래 열 건 중 한 건은 정상 손님이다.

손으로 계산한 값과 `recall_score`, `precision_score`의 결과가 같다. 게으른 모델처럼 사기라고 답한 것이 0건이면 정밀도의 분모가 0이라 `UndefinedMetricWarning`이 뜬다. `zero_division=0`을 붙이면 경고 없이 0으로 처리한다. 경고는 실행을 멈추지 않으니 놓치지 않게 읽어야 한다.

`classification_report`로 한 번에 볼 수도 있다. 이 과목에서는 이제부터 맨 아래 accuracy 줄은 보지 않는다.

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, pred, target_names=["정상", "사기"], digits=4))
```

```text
              precision    recall  f1-score   support

          정상     0.9996    0.9998    0.9997     56864
          사기     0.8941    0.7755    0.8306        98

    accuracy                         0.9995     56962
```

### 지표를 금액으로 바꾸기

마지막으로 놓친 사기와 잡은 사기의 결제 금액을 더했다.

```python
amt = X_test["Amount"]
missed = amt[(y_test == 1) & (pred == 0)].sum()   # 2,453.60
caught = amt[(y_test == 1) & (pred == 1)].sum()   # 8,191.33
```

"재현율 0.78"보다 "놓친 22건이 얼마짜리였다"가 업무 담당자에게 훨씬 잘 전달된다. 파트 3의 모니터링 대시보드에도 이런 업무 숫자를 넣는다고 한다.

## 정리

- 정답이 극단적으로 드문 문제에서는 정확도가 거의 의미가 없다. 아무것도 안 하는 모델도 99.83%가 나온다.
- 드문 값을 맞히는 문제는 `stratify=y`로 나눠야 시험 결과가 흔들리지 않는다.
- 혼동 행렬의 네 칸을 놓침(FN)과 괜히 막음(FP)으로 읽고, 재현율·정밀도·F1로 모델을 비교한다.
- 모델 입력은 늘 2차원 표다. 한 건도 `iloc[[0]]`처럼 1줄짜리 표로 넣는다.

다음 글에서는 칸마다 단위가 다른 문제를 스케일과 파이프라인으로 해결하고, 랜덤 포레스트와 기준선 조정으로 성능을 끌어올린 뒤 모델을 파일로 저장한다.
