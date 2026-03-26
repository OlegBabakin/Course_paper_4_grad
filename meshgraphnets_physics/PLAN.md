# План выполнения курсовой работы

## Тема: «Разработка и исследование Physics-informed MeshGraphNets для моделирования динамики деформируемых твердых тел»

---

## 📅 Общий срок: 1.5 месяца (6 недель)

---

## Этап 1: Baseline MeshGraphNet (Недели 1-2)

### Задачи:
1. **Настройка окружения** ✅
   - Установка PyTorch, torch_geometric
   - Проверка работы GPU (Google Colab Pro / университетский кластер)

2. **Подготовка данных** ✅
   - Генератор синтетических данных (`SyntheticDeformingPlate`)
   - Заглушка для загрузки DeepMind датасетов
   - Формат данных: графы с признаками узлов (pos, velocity, stress)

3. **Реализация архитектуры MeshGraphNet** ✅
   - Encoder: MLP для кодирования физических признаков
   - Processor: 10 слоев EdgeBlock (Message Passing)
   - Decoder: MLP для предсказания ускорения
   - Residual connections для стабильности

4. **Пайплайн обучения** ✅
   - Trainer с поддержкой supervised loss
   - CosineAnnealingLR scheduler
   - Gradient clipping
   - Сохранение чекпоинтов

5. **Воспроизведение результатов статьи** (в процессе)
   - Обучение на DEFORMINGPLATE
   - Метрика: MSE predicted vs ground truth acceleration
   - Rollout тесты на долгосрочную устойчивость

### Ожидаемый результат Этапа 1:
- Работающая baseline модель
- Графики обучения (loss curves)
- Rollout анимации деформации пластины
- Сравнение с данными из статьи (если доступны)

---

## Этап 2: Physics-Informed Extension (Недели 3-4)

### Задачи:
1. **Реализация Physics-Informed Loss** ✅
   - PDE residual: ρ·a - div(P) - f_ext = 0
   - Модель материала: Neo-Hookean hyperelasticity
   - Boundary conditions: Dirichlet (закрепленные грани)

2. **Интеграция PI-loss в обучение** ✅
   - Взвешенная сумма: L = w_sup·L_sup + w_pde·L_pde + w_bc·L_bc
   - Подбор весов (hyperparameter tuning)

3. **Обучение гибридной модели**
   - Fine-tuning baseline модели с PI-loss
   - Или обучение с нуля с комбинированным loss

4. **Сравнительные эксперименты**
   - Baseline vs Physics-Informed
   - Метрики:
     - Точность краткосрочных предсказаний (MSE)
     - Устойчивость долгосрочных rollout
     - Физическая корректность (divergence, energy conservation)

### Ожидаемый результат Этапа 2:
- Working PI-MeshGraphNet implementation
- Таблицы сравнения метрик
- Визуализации различий в прогнозах

---

## Этап 3: Оформление и анализ (Неделя 5-6)

### Задачи:
1. **Сбор финальных экспериментов**
   - Обучить финальные версии моделей
   - Сгенерировать все графики и анимации

2. **Написание текста работы (LaTeX)**
   - Введение (актуальность, цель, задачи)
   - Глава 1: Теоретические основы
     - МКЭ и численное моделирование в механике
     - Graph Neural Networks и Message Passing
     - Physics-Informed Neural Networks
   - Глава 2: Архитектура MeshGraphNet
     - Описание Encode-Process-Decode
     - Детали реализации
   - Глава 3: Physics-Informed расширение
     - Вывод уравнений для Neo-Hookean материала
     - Дискретизация PDE residual на графе
   - Глава 4: Результаты экспериментов
     - Настройки экспериментов
     - Сравнение baseline и PI-версии
     - Анализ устойчивости rollout
   - Заключение
   - Список литературы

3. **Подготовка презентации**
   - 10-15 слайдов
   - Ключевые результаты и визуализации

4. **Подготовка кода к публикации**
   - README с инструкциями
   - Требования (requirements.txt)
   - Примеры запуска

### Ожидаемый результат Этапа 3:
- Готовая пояснительная записка (~40-60 страниц)
- Презентация для защиты
- Репозиторий с кодом на GitHub

---

## 📁 Структура репозитория

```
meshgraphnets_physics/
├── data/
│   ├── dataset.py           # Загрузка данных и синтетический генератор
│   └── __init__.py
├── models/
│   ├── meshgraphnet.py      # Архитектура модели
│   ├── physics_loss.py      # Physics-Informed Loss
│   └── __init__.py
├── utils/
│   ├── visualization.py     # Визуализация результатов
│   └── __init__.py
├── configs/
│   └── config.yaml          # Конфигурационные файлы
├── results/
│   ├── baseline/            # Результаты baseline модели
│   ├── physics_informed/    # Результаты PI модели
│   └── viz/                 # Графики и анимации
├── train.py                 # Пайплайн обучения
├── requirements.txt         # Зависимости
├── README.md                # Документация
└── thesis/                  # Текст курсовой (LaTeX)
    ├── main.tex
    ├── chapters/
    │   ├── introduction.tex
    │   ├── theory.tex
    │   ├── method.tex
    │   ├── experiments.tex
    │   └── conclusion.tex
    └── references.bib
```

---

## 🔧 Технические детали

### Модель упругости: Neo-Hookean
Обоснование выбора (из статьи Pfaff et al., 2021, Appendix A.1):
> *"Our structural mechanics experiments involve a **hyper-elastic plate**... simulated with COMSOL"*

Уравнения:
- Первый тензор Пиолы-Кирхгофа: `P = μ(F - F^{-T}) + λ·ln(J)·F^{-T}`
- Уравнение движения: `ρ·a = div(P) + f_ext`

### Аппроксимация PDE residual на графе
Дивергенция напряжений аппроксимируется через сумму по соседям:
```
div(P)_i ≈ (1/V_i) · Σ_{j∈neighbors} P_ij · n_ij · A_ij
```

### Hyperparameters (baseline)
- Latent dimension: 128
- Processor layers: 10
- Learning rate: 1e-4 (CosineAnnealing)
- Batch size: 1 (большие графы)

### Hyperparameters (PI-loss weights)
- Supervised: 1.0
- PDE residual: 0.1
- Boundary: 0.1

---

## 📊 Критерии успеха

1. **Baseline модель**:
   - MSE < порогового значения (как в статье)
   - Устойчивый rollout на 500+ шагов

2. **Physics-Informed модель**:
   - Улучшение устойчивости rollout по сравнению с baseline
   - Снижение PDE residual на валидации
   - Лучшая генерализация на новых геометриях/параметрах

3. **Текст работы**:
   - Соответствие требованиям кафедры
   - Математически строгое описание метода
   - Корректное оформление ссылок и литературы

---

## ⚠️ Риски и план Б

| Риск | Вероятность | Митигация |
|------|-------------|-----------|
| Нет доступа к оригинальным данным DeepMind | Средняя | Использовать синтетический генератор; данные из открытых солверов (FEniCS) |
| PI-loss не сходится | Средняя | Увеличить вес supervised loss; использовать curriculum learning |
| Недостаточно времени на эксперименты | Низкая | Сфокусироваться на одной задаче (DEFORMINGPLATE); упростить модель |
| Вычислительные ограничения | Низкая | Использовать Google Colab Pro; уменьшить размер сетки |

---

## 📝 Следующие шаги

1. **Запустить обучение baseline модели** на синтетических данных для отладки
2. **Настроить загрузку реальных данных** из DeepMind репозитория
3. **Провести первые эксперименты** и собрать baseline метрики
4. **Начать писать теоретическую главу** (МКЭ, GNN, PINNs)

---

*Документ обновлен: [дата]*
*Статус: Этап 1 завершен (код реализован), переходим к обучению и экспериментам*
