# VGC Battle Track Parameter Tuning Framework

유전 알고리즘(Genetic Algorithm)을 이용해 VGC 배틀 AI의 heuristic 파라미터를 자동 튜닝하기 위해 만든 실험용 코드입니다.

비록 승률을 크게 올리지는 못했지만 이 코드를 만들어나간 과정속에서 배운점들을 공유하고 싶어 깃허브에 올리게 되었습니다. 

- 짧은 평가에서 발생하는 운빨(noisy evaluation)
- 특정 약한 상대만 잡는 편향된 전략
- 선공/후공(side bias) 문제
- self-play 환경에서의 과적합
- 세대가 진행될수록 탐색보다 exploitation이 중요해지는 문제

전체 구조는 실제 VGC battle-track 환경에서 heuristic AI를 반복 평가하며, Elo 기반 fitness를 이용해 더 안정적인 파라미터를 찾는 방향으로 설계되었습니다.

---

# Core Architecture

## 1. Genetic Algorithm Runner

File:

- `ga_runner.py`

GA 전체 흐름을 담당합니다.

### 주요 기능

- population 생성
- tournament selection
- crossover / mutation
- adaptive mutation scaling
- elite preservation
- multiprocessing evaluation
- dynamic evaluation scheduling
- elite re-evaluation

### 특징

초반 세대에서는 빠른 탐색을 위해 적은 경기 수로 평가하고,

후반 세대에서는 더 많은 경기 수를 사용해 noise를 줄이는 방식으로 구현했습니다.

```text
Early Generation  -> 적은 match 수 -> 빠른 탐색
Late Generation   -> 많은 match 수 -> 안정적 평가
```

또한 상위 elite 개체는 추가 평가를 수행하여 lucky config가 살아남는 문제를 줄이려고 했습니다.

---

## 2. Battle Evaluator

File:

- `evaluator.py`

실제 battle-track 환경에서 heuristic config를 평가합니다.

### 평가 구조

평가는 다음 요소를 조합하여 진행됩니다.

- 고정 opponent pool
- self-play elite opponents
- side swap evaluation
- Elo update
- matchup stability analysis

### Fitness 구성 요소

최종 fitness는 단순 승률이 아니라 다음 요소들을 조합합니다.

- Elo component
- Strong opponent winrate
- Raw winrate
- Side balance
- Matchup stability

즉,
"약한 상대만 잘 잡는 AI"보다
"강한 상대에게 안정적으로 성능을 내는 AI"를 우선하도록 설계했습니다.

---

## 3. Opponent Pool System

File:

- `opponent_pool.py`

GA 평가에 사용되는 opponent들을 관리합니다.

### 특징

- competitor 동적 로딩
- 가중치 기반 opponent sampling
- 확장 가능한 구조

특히 강한 opponent(JJJ 등)에게 더 높은 weight를 부여해,
실전 환경에서 중요한 matchup을 더 자주 평가하도록 구성했습니다.

---

## 4. Elo Rating System

File:

- `elo_rating.py`

평가 과정에서 사용하는 Elo 계산 유틸리티입니다.

### 사용 이유

단순 winrate는 다음 문제가 있습니다.

- 약한 상대 farming 가능
- 상대 강도를 반영하지 못함
- noisy evaluation에 취약

따라서 상대 강도 기반의 Elo rating을 fitness 계산에 포함시켰습니다.

---

## 5. Visualization

File:

- `visualize_ga.py`

세대별 학습 결과를 시각화합니다.

### 출력 예시

- Best Fitness
- Average Fitness
- Elo Rating
- Mutation Sigma
- Self-play Winrate
- Fixed Pool Winrate

GA가 실제로 수렴하는지,
혹은 특정 시점부터 overfitting이 발생하는지 확인하기 위해 사용했습니다.

---

# Design Decisions

## 왜 Elo를 사용했는가?

초기에는 단순 승률 기반 fitness를 사용했습니다.

하지만 다음 문제가 발생했습니다.

- 특정 약한 AI 상대로만 높은 승률
- 평가 샘플 수가 적을 때 운빨 개체 등장
- 실제 강한 AI 상대로는 성능 저하

이를 개선하기 위해 상대 강도를 반영하는 Elo 기반 평가를 도입했습니다.

---

## 왜 Self-Play를 추가했는가?

고정 opponent pool만 사용하면,
해당 pool에 과적합되는 문제가 발생했습니다.

이를 줄이기 위해 이전 세대 elite를 opponent로 사용하는 self-play를 추가했습니다.

다만 self-play만 사용할 경우 meta collapse가 발생할 수 있어서,
고정 pool + self-play 혼합 구조로 구현했습니다.

---

## 왜 Dynamic Evaluation을 사용했는가?

GA에서 가장 큰 병목은 evaluation cost였습니다.

특히 VGC battle simulation은 매우 느렸기 때문에,
모든 세대를 동일한 match 수로 평가하면 탐색 속도가 크게 떨어졌습니다.

따라서:

- 초반 = 빠른 탐색
- 후반 = 안정적 평가

방식으로 평가 경기 수를 동적으로 조절했습니다.

---

# Limitations

현재 구현에는 아직 여러 한계가 있습니다.

- championship evaluation 미구현
- opponent Elo가 전체 run 동안 고정됨
- team builder policy 미사용
- evaluation cost가 매우 큼
- self-play meta collapse 가능성 존재
- mutation strategy가 heuristic 기반

또한 실제로는 유전 알고리즘이 dramatic한 성능 향상을 만들지는 못했습니다.

다만 그 과정에서:

- noisy evaluation 문제
- self-play 과적합
- 평가 비용 최적화
- fitness design 중요성

같은 실전적인 문제를 경험할 수 있었습니다.
