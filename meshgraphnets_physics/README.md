"""
Physics-Informed MeshGraphNets for Deformable Solid Mechanics
Coursework Project, MSU, Faculty of Mechanics and Mathematics

## Описание проекта

Данный репозиторий содержит реализацию **Physics-Informed MeshGraphNets** для моделирования 
динамики деформируемых твердых тел. Работа основана на архитектуре MeshGraphNets из статьи 
Pfaff et al. (2021) с расширением в виде Physics-Informed loss для улучшения физической 
корректности предсказаний.

## Структура проекта

```
meshgraphnets_physics/
├── data/
│   ├── dataset.py           # Загрузка данных и синтетический генератор
│   └── __init__.py
├── models/
│   ├── meshgraphnet.py      # Архитектура MeshGraphNet (Encode-Process-Decode)
│   ├── physics_loss.py      # Physics-Informed Loss (PDE residual + BC)
│   └── __init__.py
├── utils/
│   ├── visualization.py     # Визуализация результатов
│   └── __init__.py
├── configs/
│   └── config.yaml          # Конфигурационные файлы
├── train.py                 # Пайплайн обучения
├── requirements.txt         # Зависимости
├── PLAN.md                  # Детальный план работы
└── README.md                # Этот файл
```

## Установка

```bash
pip install -r requirements.txt
```

## Быстрый старт

### 1. Тестирование на синтетических данных

```bash
cd meshgraphnets_physics
python train.py
```

### 2. Обучение baseline модели

```python
from train import train_baseline

config = {
    'node_input_dim': 5,
    'node_output_dim': 2,
    'latent_dim': 128,
    'num_processor_layers': 10,
    'learning_rate': 1e-4,
    'num_epochs': 100,
    'device': 'cuda'
}

trainer = train_baseline(config, output_dir='results/baseline')
```

### 3. Обучение Physics-Informed модели

```python
from train import train_physics_informed

config = {
    'node_input_dim': 5,
    'node_output_dim': 2,
    'latent_dim': 128,
    'num_processor_layers': 10,
    'learning_rate': 1e-4,
    'num_epochs': 100,
    'physics_weights': {
        'supervised': 1.0,
        'pde_residual': 0.1,
        'boundary': 0.1
    },
    'material_params': {
        'E': 1e6,
        'nu': 0.35,
        'rho': 1000
    },
    'device': 'cuda'
}

trainer = train_physics_informed(
    config,
    pretrained_path='results/baseline/final_model.pt',
    output_dir='results/physics_informed'
)
```

## Компоненты

### MeshGraphNet Architecture

Архитектура Encode-Process-Decode:
- **Encoder**: MLP для кодирования физических признаков в латентное пространство
- **Processor**: 10 слоев EdgeBlock с message passing
- **Decoder**: MLP для предсказания ускорения

### Physics-Informed Loss

Функция потерь включает три компонента:
1. **Supervised Loss**: MSE между предсказанным и истинным ускорением
2. **PDE Residual Loss**: Невязка уравнений движения (ρ·a = div(P) + f_ext)
3. **Boundary Loss**: Нарушение граничных условий Дирихле

Модель материала: **Neo-Hookean hyperelasticity**

## Данные

Поддерживаются два источника данных:

1. **DeepMind Original Datasets** (требуется tensorflow для TFRecords):
   - DEFORMINGPLATE: гиперупругая пластина
   - FLAGDYNAMIC: динамическая ткань

2. **Synthetic Data Generator** (для отладки):
   - `SyntheticDeformingPlate`: генерация 2D сетки с деформацией

## Визуализация

```python
from utils.visualization import plot_mesh, plot_stress_field, create_rollout_animation

# Визуализация сетки
plot_mesh(positions, edge_index, values=stresses, save_path='mesh.png')

# Анимация rollout
create_rollout_animation(
    positions_history,
    edge_index,
    values_history=stresses_history,
    save_path='rollout.mp4'
)
```

## Требования

- Python >= 3.8
- PyTorch >= 2.0
- torch_geometric >= 2.3
- GPU рекомендуется для обучения

## План работы

См. [PLAN.md](PLAN.md) для детального плана на 6 недель.

## Авторы

Студент 4 курса, мехмат МГУ, кафедра вычислительной механики

## Лицензия

MIT License
"""

__version__ = "0.1.0"
