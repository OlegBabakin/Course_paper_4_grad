"""
Visualization utilities for MeshGraphNets results.

Includes:
- Mesh visualization
- Stress/strain field plotting
- Rollout animation
- Loss curves
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.tri import Triangulation
from typing import List, Dict, Optional, Tuple
import os


def plot_mesh(
    positions: np.ndarray,
    edge_index: np.ndarray,
    values: Optional[np.ndarray] = None,
    title: str = "",
    cmap: str = 'viridis',
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Визуализация сетки с цветовым кодированием значений.
    
    Parameters:
    - positions: [N, 2] координаты узлов
    - edge_index: [2, E] ребра
    - values: [N] значения для раскраски (например, напряжения)
    - title: заголовок
    - cmap: цветовая схема
    - save_path: путь для сохранения
    - show: показывать ли график
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Триангуляция для заполнения
    tri = Triangulation(positions[:, 0], positions[:, 1])
    
    if values is not None:
        # Раскрашиваем по значениям
        mesh = ax.tripcolor(tri, values, cmap=cmap, shading='gouraud')
        plt.colorbar(mesh, ax=ax, label='Value')
    else:
        # Просто сетка
        ax.triplot(tri, 'b-', linewidth=0.5, alpha=0.5)
    
    # Рисуем ребра
    for i in range(edge_index.shape[1]):
        src, dst = edge_index[:, i]
        ax.plot(
            [positions[src, 0], positions[dst, 0]],
            [positions[src, 1], positions[dst, 1]],
            'k-',
            linewidth=0.3,
            alpha=0.3
        )
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_rollout_comparison(
    ground_truth: List[np.ndarray],
    prediction: List[np.ndarray],
    edge_index: np.ndarray,
    frame_indices: List[int] = [0, 10, 20, 30],
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Сравнение rollout прогноза с ground truth.
    
    Parameters:
    - ground_truth: список позиций [N, 2] для каждого кадра
    - prediction: список предсказанных позиций [N, 2]
    - edge_index: connectivity
    - frame_indices: какие кадры показать
    - save_path: путь для сохранения
    """
    n_frames = len(frame_indices)
    fig, axes = plt.subplots(2, n_frames, figsize=(4 * n_frames, 8))
    
    for i, frame_idx in enumerate(frame_indices):
        gt_pos = ground_truth[frame_idx]
        pred_pos = prediction[frame_idx]
        
        # Ground truth
        if n_frames == 1:
            ax_gt = axes[0]
            ax_pred = axes[1]
        else:
            ax_gt = axes[0, i]
            ax_pred = axes[1, i]
        
        # GT
        tri_gt = Triangulation(gt_pos[:, 0], gt_pos[:, 1])
        ax_gt.triplot(tri_gt, 'b-', linewidth=0.5, alpha=0.5)
        ax_gt.set_title(f'Ground Truth (t={frame_idx})')
        ax_gt.set_aspect('equal')
        ax_gt.grid(True, alpha=0.3)
        
        # Prediction
        tri_pred = Triangulation(pred_pos[:, 0], pred_pos[:, 1])
        ax_pred.triplot(tri_pred, 'r-', linewidth=0.5, alpha=0.5)
        ax_pred.set_title(f'Prediction (t={frame_idx})')
        ax_pred.set_aspect('equal')
        ax_pred.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def create_rollout_animation(
    positions_history: List[np.ndarray],
    edge_index: np.ndarray,
    values_history: Optional[List[np.ndarray]] = None,
    save_path: str = 'results/rollout.mp4',
    fps: int = 10,
    dpi: int = 100
):
    """
    Создание анимации rollout прогноза.
    
    Parameters:
    - positions_history: список позиций [N, 2] для каждого кадра
    - edge_index: connectivity
    - values_history: опционально, значения для раскраски
    - save_path: путь для сохранения видео
    - fps: кадров в секунду
    - dpi: разрешение
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    def init():
        ax.clear()
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        return []
    
    def animate(frame_idx):
        ax.clear()
        
        pos = positions_history[frame_idx]
        tri = Triangulation(pos[:, 0], pos[:, 1])
        
        # Заполнение цветом если есть значения
        if values_history is not None:
            values = values_history[frame_idx]
            mesh = ax.tripcolor(tri, values, cmap='viridis', shading='gouraud', vmin=0, vmax=0.1)
        else:
            ax.triplot(tri, 'b-', linewidth=0.5, alpha=0.5)
        
        # Ребра
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[:, i]
            ax.plot(
                [pos[src, 0], pos[dst, 0]],
                [pos[src, 1], pos[dst, 1]],
                'k-',
                linewidth=0.3,
                alpha=0.3
            )
        
        ax.set_title(f'Time step: {frame_idx}')
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.5, 2.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        return []
    
    anim = FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=len(positions_history),
        interval=1000/fps,
        blit=True
    )
    
    # Сохранение
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    try:
        writer = FFMpegWriter(fps=fps, metadata=dict(artist='MeshGraphNet'))
        anim.save(save_path, writer=writer, dpi=dpi)
        print(f"Animation saved to {save_path}")
    except Exception as e:
        print(f"Could not save animation with ffmpeg: {e}")
        # Сохраняем как gif
        gif_path = save_path.replace('.mp4', '.gif')
        anim.save(gif_path, writer='pillow', dpi=dpi)
        print(f"Animation saved to {gif_path}")
    
    plt.close()


def plot_loss_curves(
    train_losses: List[Dict[str, float]],
    val_losses: List[Dict[str, float]],
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Построение кривых обучения.
    
    Parameters:
    - train_losses: список словарей с потерями на обучении
    - val_losses: список словарей с потерями на валидации
    - save_path: путь для сохранения
    - show: показывать ли график
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    epochs = range(len(train_losses))
    
    # Total loss
    train_total = [loss['total'] for loss in train_losses]
    val_total = [loss['total'] for loss in val_losses]
    
    axes[0].plot(epochs, train_total, 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, val_total, 'r--', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Supervised loss
    if 'supervised' in train_losses[0]:
        train_sup = [loss.get('supervised', 0) for loss in train_losses]
        val_sup = [loss.get('supervised', 0) for loss in val_losses]
        
        axes[1].plot(epochs, train_sup, 'b-', label='Train', linewidth=2)
        axes[1].plot(epochs, val_sup, 'r--', label='Val', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Supervised Loss')
        axes[1].set_title('Supervised Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    # PDE Residual loss
    if 'pde_residual' in train_losses[0]:
        train_pde = [loss.get('pde_residual', 0) for loss in train_losses]
        val_pde = [loss.get('pde_residual', 0) for loss in val_losses]
        
        axes[2].plot(epochs, train_pde, 'b-', label='Train', linewidth=2)
        axes[2].plot(epochs, val_pde, 'r--', label='Val', linewidth=2)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('PDE Residual Loss')
        axes[2].set_title('Physics-Informed Loss')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_stress_field(
    positions: np.ndarray,
    stresses: np.ndarray,
    edge_index: np.ndarray,
    title: str = "Stress Field",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Визуализация поля напряжений.
    
    Parameters:
    - positions: [N, 2] координаты
    - stresses: [N] значения напряжений
    - edge_index: connectivity
    - title: заголовок
    - save_path: путь для сохранения
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    tri = Triangulation(positions[:, 0], positions[:, 1])
    
    # Раскраска по напряжениям
    mesh = ax.tripcolor(tri, stresses, cmap='plasma', shading='gouraud')
    cbar = plt.colorbar(mesh, ax=ax, label='Von Mises Stress')
    
    # Контуры
    contour = ax.tricontour(tri, stresses, levels=10, colors='white', linewidths=0.5, alpha=0.5)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    # Тест визуализации
    print("Testing visualization utilities...")
    
    import sys
    sys.path.insert(0, '..')
    from data.dataset import SyntheticDeformingPlate
    
    # Генерируем данные
    generator = SyntheticDeformingPlate(grid_size=(15, 30), num_frames=50)
    trajectory = generator.generate_trajectory()
    
    # Берем первый кадр
    frame = trajectory[0]
    positions = frame.pos.numpy()
    edge_index = frame.edge_index.numpy()
    stresses = frame.stress.numpy()
    
    # Тестируем визуализацию сетки
    print("Plotting mesh...")
    plot_mesh(
        positions,
        edge_index,
        values=stresses,
        title="Initial Stress Field",
        save_path="results/viz/test_mesh.png",
        show=False
    )
    
    # Тестируем поле напряжений
    print("Plotting stress field...")
    plot_stress_field(
        positions,
        stresses,
        edge_index,
        title="Von Mises Stress",
        save_path="results/viz/test_stress.png",
        show=False
    )
    
    # Тестируем rollout анимацию
    print("Creating rollout animation...")
    positions_history = [f.pos.numpy() for f in trajectory[:20]]
    stresses_history = [f.stress.numpy() for f in trajectory[:20]]
    
    create_rollout_animation(
        positions_history,
        edge_index,
        values_history=stresses_history,
        save_path="results/viz/test_rollout.mp4",
        fps=10
    )
    
    print("\nVisualization test completed!")
    print("Check results/viz/ for output files.")
