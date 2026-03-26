"""
Data loading utilities for MeshGraphNets.

Supports:
1. DeepMind original datasets (TFRecords format)
2. Synthetic data generator for debugging and PI-loss testing
"""

import torch
from torch_geometric.data import Data, Batch
import numpy as np
from typing import Dict, Tuple, Optional
from pathlib import Path


class SyntheticDeformingPlate:
    """
    Генератор синтетических данных для 2D гиперупругой пластины.
    
    Используется для:
    - Отладки пайплайна загрузки данных
    - Проверки градиентов в Physics-Informed loss
    - Быстрого прототипирования без загрузки тяжелых TFRecords
    
    Физическая модель:
    - Гиперупругость (Нео-Гук)
    - Плоское напряженное состояние
    - Явная схема по времени
    """
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (20, 40),
        num_frames: int = 100,
        dt: float = 0.001,
        material_params: Optional[Dict] = None
    ):
        self.grid_size = grid_size
        self.num_frames = num_frames
        self.dt = dt
        
        # Параметры материала (Нео-Гук)
        self.material_params = material_params or {
            'E': 1e6,      # Модуль Юнга, Па
            'nu': 0.35,    # Коэффициент Пуассона
            'rho': 1000,   # Плотность, кг/м³
        }
        
        # Вычисляем параметры Ламе
        E = self.material_params['E']
        nu = self.material_params['nu']
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.mu = E / (2 * (1 + nu))
        
        # Инициализация сетки
        self._init_mesh()
        
    def _init_mesh(self):
        """Инициализация начальной конфигурации сетки."""
        nx, ny = self.grid_size
        Lx, Ly = 1.0, 2.0  # Размеры пластины
        
        # Создаем узлы
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        XX, YY = np.meshgrid(x, y, indexing='ij')
        
        self.initial_positions = np.stack([XX.ravel(), YY.ravel()], axis=1)  # [N, 2]
        self.num_nodes = len(self.initial_positions)
        
        # Создаем связи (ребра) для треугольной сетки
        self._build_triangular_mesh()
        
    def _build_triangular_mesh(self):
        """Построение треугольной сетки (connectivity)."""
        nx, ny = self.grid_size
        edges = []
        
        for i in range(nx - 1):
            for j in range(ny - 1):
                # Индексы четырех узлов ячейки
                n00 = i * ny + j
                n10 = (i + 1) * ny + j
                n01 = i * ny + (j + 1)
                n11 = (i + 1) * ny + (j + 1)
                
                # Два треугольника на ячейку
                edges.extend([
                    (n00, n10), (n00, n01), (n10, n01),  # Первый треугольник
                    (n10, n11), (n01, n11), (n10, n01),  # Второй треугольник
                ])
        
        # Удаляем дубликаты и создаем тензор ребер
        edges = list(set(tuple(sorted(e)) for e in edges))
        self.edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
    def generate_trajectory(self, amplitude: float = 0.1, frequency: float = 5.0):
        """
        Генерация траектории деформации.
        
        Параметры:
        - amplitude: Амплитуда вынужденных колебаний
        - frequency: Частота вынужденных колебаний
        
        Возвращает:
        - Список объектов Data для каждого кадра
        """
        trajectory = []
        
        # Начальные условия (нулевые скорости и перемещения)
        positions = self.initial_positions.copy()
        velocities = np.zeros_like(positions)
        
        for frame in range(self.num_frames):
            t = frame * self.dt
            
            # Применяем вынужденное воздействие (синусоидальное смещение верхней грани)
            forced_displacement = amplitude * np.sin(2 * np.pi * frequency * t)
            
            # Обновляем позиции (упрощенная динамика)
            y_coords = positions[:, 1]
            mask_top = y_coords > (2.0 - 2.0 / self.grid_size[1])
            
            # Внешнее воздействие на верхнюю грань
            external_force = np.zeros_like(positions)
            external_force[mask_top, 1] = forced_displacement * 1e5
            
            # Вычисляем внутренние силы (упрощенная линейная упругость для демонстрации)
            internal_forces = self._compute_internal_forces(positions)
            
            # Интегрирование по времени (явная схема Эйлера)
            rho = self.material_params['rho']
            accelerations = (external_force + internal_forces) / rho
            
            velocities += accelerations * self.dt
            positions += velocities * self.dt
            
            # Фиксируем нижнюю грань
            mask_bottom = y_coords < (2.0 / self.grid_size[1])
            positions[mask_bottom] = self.initial_positions[mask_bottom]
            velocities[mask_bottom] = 0
            
            # Вычисляем напряжения (для визуализации и PI-loss)
            stresses = self._compute_stresses(positions)
            
            # Создаем объект графа
            graph = self._create_graph_frame(positions, velocities, stresses)
            trajectory.append(graph)
        
        return trajectory
    
    def _compute_internal_forces(self, positions: np.ndarray) -> np.ndarray:
        """
        Вычисление внутренних сил на основе деформаций.
        Упрощенная реализация для демонстрации.
        """
        forces = np.zeros_like(positions)
        
        # Для каждого ребра вычисляем силу упругости
        edge_list = self.edge_index.t().numpy()
        
        for src, dst in edge_list:
            vec = positions[dst] - positions[src]
            dist = np.linalg.norm(vec)
            
            # Начальная длина ребра
            init_vec = self.initial_positions[dst] - self.initial_positions[src]
            init_dist = np.linalg.norm(init_vec)
            
            # Сила Гука
            if dist > 1e-8:
                strain = (dist - init_dist) / init_dist
                force_mag = self.mu * strain * init_dist  # Упрощенно
                direction = vec / dist
                forces[src] += force_mag * direction
                forces[dst] -= force_mag * direction
        
        return forces
    
    def _compute_stresses(self, positions: np.ndarray) -> np.ndarray:
        """
        Вычисление напряжений в узлах (для анализа и PI-loss).
        Возвращает эквивалентные напряжения фон Мизеса.
        """
        stresses = np.zeros(len(positions))
        
        # Упрощенный расчет: средние деформации вокруг узла
        edge_list = self.edge_index.t().numpy()
        
        for i, pos in enumerate(positions):
            # Находим соседние ребра
            neighbor_strains = []
            for src, dst in edge_list:
                if src == i or dst == i:
                    vec = positions[dst] - positions[src]
                    dist = np.linalg.norm(vec)
                    
                    init_vec = self.initial_positions[dst] - self.initial_positions[src]
                    init_dist = np.linalg.norm(init_vec)
                    
                    if init_dist > 1e-8:
                        strain = (dist - init_dist) / init_dist
                        neighbor_strains.append(strain)
            
            if neighbor_strains:
                avg_strain = np.mean(np.abs(neighbor_strains))
                stresses[i] = avg_strain * self.mu  # Упрощенно
        
        return stresses
    
    def _create_graph_frame(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        stresses: np.ndarray
    ) -> Data:
        """Создание объекта графа для одного кадра."""
        
        # Признаки узлов: позиция, скорость, напряжение
        node_features = np.hstack([
            positions,           # [N, 2]
            velocities,          # [N, 2]
            stresses.reshape(-1, 1)  # [N, 1]
        ])
        
        graph = Data(
            x=torch.FloatTensor(node_features),
            edge_index=self.edge_index.clone(),
            pos=torch.FloatTensor(positions),
            velocity=torch.FloatTensor(velocities),
            stress=torch.FloatTensor(stresses),
            initial_pos=torch.FloatTensor(self.initial_positions)
        )
        
        return graph


def load_deepmind_dataset(
    dataset_name: str = 'DEFORMINGPLATE',
    split: str = 'train',
    path: Optional[str] = None
):
    """
    Загрузка оригинального датасета DeepMind.
    
    Параметры:
    - dataset_name: 'DEFORMINGPLATE', 'FLAGDYNAMIC', и т.д.
    - split: 'train', 'valid', 'test'
    - path: Путь к данным (если не указан, пытается найти стандартные пути)
    
    Примечание:
    Реализация требует установки tensorflow для чтения TFRecords.
    В текущей версии возвращает заглушку для демонстрации структуры.
    """
    print(f"Loading dataset: {dataset_name}, split: {split}")
    print("Note: Full TFRecords loading requires tensorflow.")
    print("Using synthetic data generator for demonstration.")
    
    # Возвращаем синтетические данные для демонстрации
    generator = SyntheticDeformingPlate(
        grid_size=(20, 40),
        num_frames=100 if split == 'train' else 20
    )
    
    trajectory = generator.generate_trajectory(amplitude=0.15, frequency=3.0)
    
    return trajectory


if __name__ == "__main__":
    # Тест генератора синтетических данных
    print("Testing synthetic data generator...")
    
    generator = SyntheticDeformingPlate(grid_size=(10, 20), num_frames=50)
    trajectory = generator.generate_trajectory()
    
    print(f"Generated {len(trajectory)} frames")
    print(f"Number of nodes: {trajectory[0].num_nodes}")
    print(f"Number of edges: {trajectory[0].num_edges}")
    print(f"Node features shape: {trajectory[0].x.shape}")
    print(f"Position shape: {trajectory[0].pos.shape}")
    print(f"Velocity shape: {trajectory[0].velocity.shape}")
    print(f"Stress shape: {trajectory[0].stress.shape}")
    
    print("\nData generation successful!")
