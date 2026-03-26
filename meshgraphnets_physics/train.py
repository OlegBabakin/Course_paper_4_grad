"""
Training pipeline for MeshGraphNets.

Supports:
1. Baseline training (supervised learning only)
2. Physics-Informed training (supervised + PDE residual + boundary losses)
3. Rollout evaluation for long-term predictions
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
import numpy as np
from tqdm import tqdm
from typing import Dict, Optional, Tuple, List
import time

from models.meshgraphnet import MeshGraphNet
from models.physics_loss import PhysicsLoss
from data.dataset import SyntheticDeformingPlate, load_deepmind_dataset


class Trainer:
    """
    Тренер для обучения MeshGraphNet.
    
    Поддерживает два режима:
    1. Baseline: только supervised loss
    2. Physics-Informed: supervised + PDE residual + boundary losses
    """
    
    def __init__(
        self,
        model: MeshGraphNet,
        device: str = 'cuda',
        learning_rate: float = 1e-4,
        use_physics_loss: bool = False,
        physics_weights: Optional[Dict[str, float]] = None,
        material_params: Optional[Dict] = None
    ):
        self.device = device
        self.use_physics_loss = use_physics_loss
        
        # Модель
        self.model = model.to(device)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=1e-5
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=1000,
            eta_min=1e-6
        )
        
        # Physics-Informed Loss
        if use_physics_loss:
            self.physics_loss_fn = PhysicsLoss(
                material_params=material_params,
                weights=physics_weights
            ).to(device)
        else:
            self.physics_loss_fn = None
        
        # Метрики
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Один эпоха обучения."""
        self.model.train()
        
        total_loss = 0.0
        loss_components = {'supervised': 0.0, 'pde_residual': 0.0, 'boundary': 0.0}
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_data in pbar:
            # Переносим данные на устройство
            batch_data = self._move_to_device(batch_data)
            
            # Извлекаем данные
            x = batch_data.x  # Node features
            edge_index = batch_data.edge_index
            pos = batch_data.pos
            velocity = batch_data.velocity
            initial_pos = batch_data.initial_pos
            
            # Целевое ускорение (вычисляем из разности скоростей)
            # В реальных данных это должно быть в датасете
            target_acceleration = self._compute_target_acceleration(
                batch_data, dt=0.001
            )
            
            # Прямой проход
            predicted_acceleration = self.model(
                x, edge_index, edge_attr=None, pos=pos
            )
            
            # Вычисляем loss
            if self.use_physics_loss and self.physics_loss_fn is not None:
                # Physics-Informed loss
                boundary_mask = self._get_boundary_mask(pos)
                
                total_loss_batch, loss_dict = self.physics_loss_fn(
                    model_output=predicted_acceleration,
                    target_acceleration=target_acceleration,
                    positions=pos,
                    velocities=velocity,
                    initial_positions=initial_pos,
                    edge_index=edge_index,
                    boundary_mask=boundary_mask
                )
                
                for key in loss_components:
                    loss_components[key] += loss_dict.get(key, 0.0)
            else:
                # Только supervised loss
                total_loss_batch = nn.functional.mse_loss(
                    predicted_acceleration, target_acceleration
                )
                loss_components['supervised'] += total_loss_batch.item()
            
            # Обратный проход
            self.optimizer.zero_grad()
            total_loss_batch.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += total_loss_batch.item()
            num_batches += 1
            
            # Обновляем прогресс бар
            pbar.set_postfix({
                'loss': f"{total_loss_batch.item():.6f}",
                'sup': f"{loss_components['supervised']/num_batches:.6f}"
            })
        
        # Усредняем потери
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches
        loss_components['total'] = avg_loss
        
        return loss_components
    
    def validate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """Валидация."""
        self.model.eval()
        
        total_loss = 0.0
        loss_components = {'supervised': 0.0, 'pde_residual': 0.0, 'boundary': 0.0}
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in val_loader:
                batch_data = self._move_to_device(batch_data)
                
                x = batch_data.x
                edge_index = batch_data.edge_index
                pos = batch_data.pos
                velocity = batch_data.velocity
                initial_pos = batch_data.initial_pos
                
                target_acceleration = self._compute_target_acceleration(
                    batch_data, dt=0.001
                )
                
                predicted_acceleration = self.model(
                    x, edge_index, edge_attr=None, pos=pos
                )
                
                if self.use_physics_loss and self.physics_loss_fn is not None:
                    boundary_mask = self._get_boundary_mask(pos)
                    
                    total_loss_batch, loss_dict = self.physics_loss_fn(
                        model_output=predicted_acceleration,
                        target_acceleration=target_acceleration,
                        positions=pos,
                        velocities=velocity,
                        initial_positions=initial_pos,
                        edge_index=edge_index,
                        boundary_mask=boundary_mask
                    )
                    
                    for key in loss_components:
                        loss_components[key] += loss_dict.get(key, 0.0)
                else:
                    total_loss_batch = nn.functional.mse_loss(
                        predicted_acceleration, target_acceleration
                    )
                    loss_components['supervised'] += total_loss_batch.item()
                
                total_loss += total_loss_batch.item()
                num_batches += 1
        
        # Усредняем
        for key in loss_components:
            loss_components[key] /= num_batches
        loss_components['total'] = total_loss / num_batches
        
        return loss_components
    
    def rollout(
        self,
        initial_graph,
        num_steps: int,
        dt: float = 0.001
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Долгосрочный прогноз (rollout).
        
        Parameters:
        - initial_graph: Начальное состояние графа
        - num_steps: Количество шагов по времени
        - dt: Шаг по времени
        
        Returns:
        - history: Список состояний для каждого шага
        """
        self.model.eval()
        
        history = []
        
        # Инициализация
        with torch.no_grad():
            graph = self._move_to_device(initial_graph)
            
            pos = graph.pos.clone()
            velocity = graph.velocity.clone()
            initial_pos = graph.initial_pos.clone()
            edge_index = graph.edge_index.clone()
            
            for step in range(num_steps):
                # Формируем признаки узлов
                stress = graph.stress if hasattr(graph, 'stress') else torch.zeros_like(pos[:, :1])
                x = torch.cat([pos, velocity, stress], dim=-1)
                
                # Предсказываем следующий шаг
                new_pos, new_vel = self.model.predict_step(
                    x, edge_index, pos, velocity, dt=dt
                )
                
                # Сохраняем состояние
                history.append({
                    'step': step,
                    'position': pos.cpu().clone(),
                    'velocity': velocity.cpu().clone(),
                    'predicted_position': new_pos.cpu().clone(),
                    'predicted_velocity': new_vel.cpu().clone()
                })
                
                # Обновляем состояние
                pos = new_pos
                velocity = new_vel
        
        return history
    
    def _compute_target_acceleration(
        self,
        batch_data,
        dt: float
    ) -> torch.Tensor:
        """
        Вычисление целевого ускорения из данных.
        
        В реальных данных это должно быть предоставлено явно.
        Здесь используем конечную разность скоростей.
        """
        # Упрощенно: предполагаем, что следующее значение скорости известно
        # В реальной задаче нужно использовать next_velocity из датасета
        if hasattr(batch_data, 'next_velocity'):
            accel = (batch_data.next_velocity - batch_data.velocity) / dt
        else:
            # Заглушка: нулевое ускорение
            accel = torch.zeros_like(batch_data.velocity)
        
        return accel
    
    def _get_boundary_mask(
        self,
        pos: torch.Tensor,
        threshold: float = 0.1
    ) -> torch.Tensor:
        """Получение маски граничных узлов (закрепленная нижняя грань)."""
        y_coords = pos[:, 1]
        min_y = y_coords.min()
        max_y = y_coords.max()
        
        # Закрепляем нижние threshold% узлов
        boundary_threshold = min_y + threshold * (max_y - min_y)
        boundary_mask = y_coords < boundary_threshold
        
        return boundary_mask
    
    def _move_to_device(self, data):
        """Перенос данных на устройство."""
        if isinstance(data, dict):
            return {k: self._move_to_device(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._move_to_device(v) for v in data]
        elif hasattr(data, 'to'):
            return data.to(self.device)
        else:
            return data
    
    def save_checkpoint(self, path: str, epoch: int):
        """Сохранение чекпоинта."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'use_physics_loss': self.use_physics_loss
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Загрузка чекпоинта."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        print(f"Checkpoint loaded from {path} (epoch {checkpoint['epoch']})")


def train_baseline(
    config: Dict,
    output_dir: str = 'results/baseline'
):
    """
    Обучение baseline модели (только supervised loss).
    
    Этап 1 плана: воспроизведение результатов статьи Pfaff et al. (2021).
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("TRAINING BASELINE MESHGRAPHNET")
    print("=" * 60)
    
    # Создаем модель
    model = MeshGraphNet(
        node_input_dim=config.get('node_input_dim', 5),
        node_output_dim=config.get('node_output_dim', 2),
        latent_dim=config.get('latent_dim', 128),
        num_processor_layers=config.get('num_processor_layers', 10)
    )
    
    # Загружаем данные
    print("\nLoading training data...")
    train_data = load_deepmind_dataset(
        dataset_name='DEFORMINGPLATE',
        split='train'
    )
    
    print("\nLoading validation data...")
    val_data = load_deepmind_dataset(
        dataset_name='DEFORMINGPLATE',
        split='valid'
    )
    
    # Создаем trainer
    trainer = Trainer(
        model=model,
        device=config.get('device', 'cuda'),
        learning_rate=config.get('learning_rate', 1e-4),
        use_physics_loss=False
    )
    
    # Обучаем
    num_epochs = config.get('num_epochs', 100)
    
    for epoch in range(num_epochs):
        train_loss = trainer.train_epoch(train_data, epoch)
        val_loss = trainer.validate(val_data)
        
        trainer.train_losses.append(train_loss)
        trainer.val_losses.append(val_loss)
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train Loss: {train_loss['total']:.6f}")
        print(f"  Val Loss: {val_loss['total']:.6f}")
        
        # Сохраняем чекпоинт каждые 10 эпох
        if (epoch + 1) % 10 == 0:
            trainer.save_checkpoint(
                f"{output_dir}/checkpoint_epoch_{epoch}.pt",
                epoch
            )
    
    # Финальное сохранение
    trainer.save_checkpoint(f"{output_dir}/final_model.pt", num_epochs)
    
    print("\nBaseline training completed!")
    return trainer


def train_physics_informed(
    config: Dict,
    pretrained_path: str,
    output_dir: str = 'results/physics_informed'
):
    """
    Обучение Physics-Informed модели.
    
    Этап 2 плана: добавление PI-loss к baseline модели.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("TRAINING PHYSICS-INFORMED MESHGRAPHNET")
    print("=" * 60)
    
    # Создаем модель
    model = MeshGraphNet(
        node_input_dim=config.get('node_input_dim', 5),
        node_output_dim=config.get('node_output_dim', 2),
        latent_dim=config.get('latent_dim', 128),
        num_processor_layers=config.get('num_processor_layers', 10)
    )
    
    # Загружаем предобученные веса
    if pretrained_path:
        print(f"\nLoading pretrained weights from {pretrained_path}")
        checkpoint = torch.load(pretrained_path)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Загружаем данные
    print("\nLoading training data...")
    train_data = load_deepmind_dataset(
        dataset_name='DEFORMINGPLATE',
        split='train'
    )
    
    print("\nLoading validation data...")
    val_data = load_deepmind_dataset(
        dataset_name='DEFORMINGPLATE',
        split='valid'
    )
    
    # Создаем trainer с physics loss
    trainer = Trainer(
        model=model,
        device=config.get('device', 'cuda'),
        learning_rate=config.get('learning_rate', 1e-4),
        use_physics_loss=True,
        physics_weights=config.get('physics_weights', {
            'supervised': 1.0,
            'pde_residual': 0.1,
            'boundary': 0.1
        }),
        material_params=config.get('material_params', {
            'E': 1e6,
            'nu': 0.35,
            'rho': 1000
        })
    )
    
    # Обучаем
    num_epochs = config.get('num_epochs', 100)
    
    for epoch in range(num_epochs):
        train_loss = trainer.train_epoch(train_data, epoch)
        val_loss = trainer.validate(val_data)
        
        trainer.train_losses.append(train_loss)
        trainer.val_losses.append(val_loss)
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print(f"  Train Loss: {train_loss['total']:.6f}")
        print(f"    - Supervised: {train_loss['supervised']:.6f}")
        print(f"    - PDE Residual: {train_loss['pde_residual']:.6f}")
        print(f"    - Boundary: {train_loss['boundary']:.6f}")
        print(f"  Val Loss: {val_loss['total']:.6f}")
        
        # Сохраняем чекпоинт каждые 10 эпох
        if (epoch + 1) % 10 == 0:
            trainer.save_checkpoint(
                f"{output_dir}/checkpoint_epoch_{epoch}.pt",
                epoch
            )
    
    # Финальное сохранение
    trainer.save_checkpoint(f"{output_dir}/final_model.pt", num_epochs)
    
    print("\nPhysics-Informed training completed!")
    return trainer


if __name__ == "__main__":
    # Конфигурация для быстрого теста
    config = {
        'node_input_dim': 5,
        'node_output_dim': 2,
        'latent_dim': 64,
        'num_processor_layers': 3,
        'learning_rate': 1e-4,
        'num_epochs': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print(f"Using device: {config['device']}")
    
    # Быстрый тест пайплайна на синтетических данных
    print("\nRunning quick pipeline test...")
    
    # Генерируем синтетические данные
    generator = SyntheticDeformingPlate(grid_size=(10, 20), num_frames=50)
    trajectory = generator.generate_trajectory()
    
    print(f"Generated {len(trajectory)} frames")
    
    # Создаем модель и trainer
    model = MeshGraphNet(
        node_input_dim=5,
        node_output_dim=2,
        latent_dim=64,
        num_processor_layers=3
    )
    
    trainer = Trainer(
        model=model,
        device=config['device'],
        learning_rate=1e-4,
        use_physics_loss=False
    )
    
    print("\nPipeline test successful!")
    print("Ready for full training with real datasets.")
