"""
Physics-Informed Loss for MeshGraphNets.

Реализует функцию потерь, включающую:
1. Data-driven loss (MSE между предсказанными и истинными ускорениями/позициями)
2. PDE residual loss (невязка уравнений механики сплошной среды)
3. Boundary condition loss (граничные условия)

Физическая модель:
- Гиперупругость (Нео-Гук)
- Уравнения движения: rho * a = div(P) + f_ext
- Граничные условия: Дирихле (закрепленные грани) и Нейман (внешние силы)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PhysicsLoss(nn.Module):
    """
    Physics-Informed Loss для задач механики деформируемого твердого тела.
    
    Компоненты loss:
    1. supervised_loss: MSE между предсказанным и истинным ускорением
    2. pde_residual_loss: Невязка уравнений равновесия
    3. boundary_loss: Нарушение граничных условий
    """
    
    def __init__(
        self,
        material_params: Optional[Dict] = None,
        weights: Optional[Dict[str, float]] = None,
        dimension: int = 2
    ):
        super().__init__()
        
        self.dimension = dimension
        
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
        self.rho = self.material_params['rho']
        
        # Веса компонентов loss
        self.weights = weights or {
            'supervised': 1.0,
            'pde_residual': 0.1,
            'boundary': 0.1
        }
    
    def forward(
        self,
        model_output: torch.Tensor,
        target_acceleration: torch.Tensor,
        positions: torch.Tensor,
        velocities: torch.Tensor,
        initial_positions: torch.Tensor,
        edge_index: torch.Tensor,
        boundary_mask: Optional[torch.Tensor] = None,
        external_forces: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Вычисление полной функции потерь.
        
        Parameters:
        - model_output: Предсказанные ускорения [N, 2]
        - target_acceleration: Истинные ускорения [N, 2]
        - positions: Текущие позиции [N, 2]
        - velocities: Текущие скорости [N, 2]
        - initial_positions: Начальные (несдеформированные) позиции [N, 2]
        - edge_index: Connectivity графа [2, E]
        - boundary_mask: Маска закрепленных узлов [N]
        - external_forces: Внешние силы [N, 2]
        
        Returns:
        - total_loss: Скалярная величина полной потери
        - loss_dict: Словарь с компонентами loss
        """
        loss_dict = {}
        
        # 1. Supervised loss (data-driven)
        supervised_loss = F.mse_loss(model_output, target_acceleration)
        loss_dict['supervised'] = supervised_loss.item()
        
        # 2. PDE residual loss
        pde_loss = self.compute_pde_residual(
            model_output,
            positions,
            initial_positions,
            edge_index,
            external_forces
        )
        loss_dict['pde_residual'] = pde_loss.item()
        
        # 3. Boundary condition loss
        if boundary_mask is not None:
            boundary_loss = self.compute_boundary_loss(
                model_output,
                velocities,
                boundary_mask
            )
            loss_dict['boundary'] = boundary_loss.item()
        else:
            boundary_loss = torch.tensor(0.0, device=model_output.device)
            loss_dict['boundary'] = 0.0
        
        # Взвешенная сумма
        total_loss = (
            self.weights['supervised'] * supervised_loss +
            self.weights['pde_residual'] * pde_loss +
            self.weights['boundary'] * boundary_loss
        )
        
        return total_loss, loss_dict
    
    def compute_pde_residual(
        self,
        acceleration: torch.Tensor,
        positions: torch.Tensor,
        initial_positions: torch.Tensor,
        edge_index: torch.Tensor,
        external_forces: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Вычисление невязки уравнений движения.
        
        Уравнение: rho * a - div(P) - f_ext = 0
        
        где:
        - rho: плотность
        - a: ускорение
        - P: первый тензор напряжений Пиолы-Кирхгофа
        - f_ext: внешние силы
        
        Для упрощения используем дискретную формулировку на графе:
        div(P) аппроксимируется через суммы по соседям в графе.
        """
        N = positions.size(0)
        
        # Инерционный член: rho * a
        inertial_term = self.rho * acceleration
        
        # Вычисляем деформации и напряжения
        deformation_gradient = self._compute_deformation_gradient(
            positions, initial_positions, edge_index
        )
        
        # Первый тензор Пиолы-Кирхгофа для модели Нео-Гука
        first_piola = self._neo_hookean_stress(deformation_gradient)
        
        # Дивергенция напряжений (аппроксимация через граф)
        div_stress = self._compute_divergence_on_graph(
            first_piola, positions, edge_index
        )
        
        # Внешние силы
        if external_forces is None:
            external_forces = torch.zeros_like(positions)
        
        # Невязка: rho * a - div(P) - f_ext
        residual = inertial_term - div_stress - external_forces
        
        # L2 норма невязки
        pde_loss = torch.mean(residual ** 2)
        
        return pde_loss
    
    def _compute_deformation_gradient(
        self,
        positions: torch.Tensor,
        initial_positions: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Вычисление градиента деформации F для каждого ребра.
        
        F = dx/dX, где x - текущая конфигурация, X - начальная
        
        Возвращает:
        - deformation_gradient: [E, 2, 2] для 2D
        """
        src, dst = edge_index[0], edge_index[1]
        
        # Векторы в текущей и начальной конфигурациях
        dx = positions[dst] - positions[src]  # [E, 2]
        dX = initial_positions[dst] - initial_positions[src]  # [E, 2]
        
        # Упрощенная оценка F (для малых деформаций)
        # F ≈ I + grad(u), где u = x - X
        displacement = positions - initial_positions
        
        # Аппроксимация градиента перемещений через конечные разности
        # Для каждого ребра: grad(u) ≈ (u_dst - u_src) ⊗ (dX / |dX|^2)
        dX_norm_sq = torch.sum(dX ** 2, dim=1, keepdim=True) + 1e-8
        grad_u = (displacement[dst] - displacement[src]) * dX / dX_norm_sq
        
        # F = I + grad_u (в 2D)
        I = torch.eye(2, device=positions.device).unsqueeze(0)  # [1, 2, 2]
        F = I + self._vector_to_tensor(grad_u, dX)
        
        return F
    
    def _vector_to_tensor(
        self,
        vec: torch.Tensor,
        direction: torch.Tensor
    ) -> torch.Tensor:
        """Преобразование вектора в тензор 2x2 для 2D."""
        # Упрощенная аппроксимация
        # В полной реализации нужно использовать proper finite differences
        batch_size = vec.size(0)
        tensor = torch.zeros(batch_size, 2, 2, device=vec.device)
        
        # Диагональные компоненты (нормальные деформации)
        tensor[:, 0, 0] = vec[:, 0] * direction[:, 0]
        tensor[:, 1, 1] = vec[:, 1] * direction[:, 1]
        
        # Внедиагональные компоненты (сдвиговые деформации)
        tensor[:, 0, 1] = 0.5 * (vec[:, 0] * direction[:, 1] + vec[:, 1] * direction[:, 0])
        tensor[:, 1, 0] = tensor[:, 0, 1]
        
        return tensor
    
    def _neo_hookean_stress(self, F: torch.Tensor) -> torch.Tensor:
        """
        Вычисление первого тензора Пиолы-Кирхгофа для модели Нео-Гука.
        
        P = mu * (F - F^{-T}) + lambda * ln(J) * F^{-T}
        
        где:
        - mu, lambda: параметры Ламе
        - J = det(F)
        """
        # Вычисляем определитель и обратный транспонированный тензор
        J = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]  # det(F)
        J = torch.clamp(J, min=0.1)  # Избегаем сингулярности
        
        # F^{-T}
        F_inv_T = torch.zeros_like(F)
        F_inv_T[:, 0, 0] = F[:, 1, 1] / J
        F_inv_T[:, 1, 1] = F[:, 0, 0] / J
        F_inv_T[:, 0, 1] = -F[:, 0, 1] / J
        F_inv_T[:, 1, 0] = -F[:, 1, 0] / J
        
        # P = mu * (F - F^{-T}) + lambda * ln(J) * F^{-T}
        P = self.mu * (F - F_inv_T) + self.lam * torch.log(J).unsqueeze(-1).unsqueeze(-1) * F_inv_T
        
        return P
    
    def _compute_divergence_on_graph(
        self,
        stress: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Аппроксимация дивергенции напряжений на графе.
        
        Использует схему конечных объемов:
        div(P)_i ≈ (1/V_i) * sum_{j in neighbors} P_ij * n_ij * A_ij
        """
        N = positions.size(0)
        src, dst = edge_index[0], edge_index[1]
        
        # Векторы между узлами
        vec = positions[dst] - positions[src]  # [E, 2]
        dist = torch.norm(vec, dim=1, keepdim=True) + 1e-8
        normal = vec / dist  # Единичные нормали
        
        # Проекция напряжений на нормали (P · n)
        # stress: [E, 2, 2], normal: [E, 2] -> result: [E, 2]
        traction = torch.bmm(stress, normal.unsqueeze(-1)).squeeze(-1)
        
        # Агрегация по узлам (суммирование вкладов от всех ребер)
        div_stress = torch.zeros(N, 2, device=positions.device)
        
        # Используем scatter_add для агрегации
        # Для каждого узла суммируем вклады от всех инцидентных ребер
        div_stress.index_add_(0, dst, traction)
        
        # Нормализация на характерный объем (площадь в 2D)
        # Упрощенно: делим на степень узла
        node_degree = torch.bincount(dst, minlength=N).float() + 1e-8
        div_stress = div_stress / node_degree.unsqueeze(-1)
        
        return div_stress
    
    def compute_boundary_loss(
        self,
        acceleration: torch.Tensor,
        velocities: torch.Tensor,
        boundary_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Вычисление нарушения граничных условий Дирихле.
        
        Для закрепленных узлов: v = 0, a = 0
        """
        if not torch.any(boundary_mask):
            return torch.tensor(0.0, device=acceleration.device)
        
        # Ускорение на границе должно быть нулевым
        accel_bc = acceleration[boundary_mask]
        bc_accel_loss = torch.mean(accel_bc ** 2)
        
        # Скорость на границе должна быть нулевой
        vel_bc = velocities[boundary_mask]
        bc_vel_loss = torch.mean(vel_bc ** 2)
        
        return (bc_accel_loss + bc_vel_loss) / 2


if __name__ == "__main__":
    # Тест Physics-Informed Loss
    print("Testing Physics-Informed Loss...")
    
    # Создаем тестовые данные
    N = 100
    num_edges = 300
    
    acceleration = torch.randn(N, 2, requires_grad=True)
    target_acceleration = torch.randn(N, 2)
    positions = torch.randn(N, 2)
    velocities = torch.randn(N, 2)
    initial_positions = torch.randn(N, 2)
    edge_index = torch.randint(0, N, (2, num_edges))
    
    # Маска границы (закрепляем нижние 10% узлов по Y)
    boundary_mask = positions[:, 1] < torch.quantile(positions[:, 1], 0.1)
    
    # Создаем loss
    loss_fn = PhysicsLoss(
        material_params={'E': 1e6, 'nu': 0.35, 'rho': 1000},
        weights={'supervised': 1.0, 'pde_residual': 0.1, 'boundary': 0.1}
    )
    
    # Вычисляем loss
    total_loss, loss_dict = loss_fn(
        model_output=acceleration,
        target_acceleration=target_acceleration,
        positions=positions,
        velocities=velocities,
        initial_positions=initial_positions,
        edge_index=edge_index,
        boundary_mask=boundary_mask
    )
    
    print(f"Total loss: {total_loss.item():.6f}")
    print(f"Supervised loss: {loss_dict['supervised']:.6f}")
    print(f"PDE residual loss: {loss_dict['pde_residual']:.6f}")
    print(f"Boundary loss: {loss_dict['boundary']:.6f}")
    
    # Проверяем градиенты
    total_loss.backward()
    print(f"\nGradient norm: {acceleration.grad.norm().item():.6f}")
    
    print("\nPhysics-Informed Loss test successful!")
