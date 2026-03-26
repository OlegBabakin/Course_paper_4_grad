"""
MeshGraphNet Architecture based on Pfaff et al. (2021).

Architecture: Encode -> Process -> Decode
- Encoder: Maps mesh nodes to latent space
- Processor: Multi-step message passing (GNN)
- Decoder: Maps latent features back to physical quantities (acceleration/velocity)

Key features from the paper:
- Two types of edges: Mesh-space and World-space
- Residual connections for stable training
- Normalization of node features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, remove_self_loops
from typing import Tuple, Optional


class MLP(nn.Module):
    """Multi-Layer Perceptron с нормализацией и активациями."""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Tuple[int, ...] = (128, 128),
        activation: str = 'relu',
        use_layer_norm: bool = True
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'gelu':
                layers.append(nn.GELU())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class EdgeBlock(MessagePassing):
    """
    Блок обработки ребер (Edge Processing Block).
    
    Реализует message passing как описано в Section 3.1 статьи:
    - Вычисление признаков ребер на основе признаков узлов и относительных позиций
    - Агрегация сообщений для узлов
    """
    
    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        output_dim: int,
        mlp_hidden_dims: Tuple[int, ...] = (128, 128)
    ):
        super().__init__(aggr='add', flow='source_to_target')
        
        # Входная размерность для MLP ребер:
        # [node_src_features, node_dst_features, edge_features, relative_position]
        relative_pos_dim = 2  # 2D или 3D координаты
        
        edge_mlp_input = node_input_dim * 2 + edge_input_dim + relative_pos_dim
        
        self.edge_mlp = MLP(
            input_dim=edge_mlp_input,
            output_dim=output_dim,
            hidden_dims=mlp_hidden_dims
        )
        
        # MLP для обновления узлов после агрегации
        self.node_mlp = MLP(
            input_dim=node_input_dim + output_dim,
            output_dim=node_input_dim,
            hidden_dims=mlp_hidden_dims
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Parameters:
        - x: Node features [N, node_input_dim]
        - edge_index: Graph connectivity [2, E]
        - edge_attr: Edge features [E, edge_input_dim]
        - pos: Node positions [N, 2 or 3]
        """
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.size(1), 0, device=x.device)
        
        if pos is None:
            pos = x[:, :2]  # Используем первые 2 координаты как позиции
        
        # Вычисляем относительные позиции
        row, col = edge_index
        rel_pos = pos[row] - pos[col]  # [E, 2]
        
        # Запускаем message passing
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, rel_pos=rel_pos)
        
        # Обновляем узлы с residual connection
        out = self.node_mlp(torch.cat([x, out], dim=-1))
        out = out + x  # Residual connection
        
        return out
    
    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
        rel_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Вычисление сообщений для каждого ребра.
        
        x_i: Destination node features
        x_j: Source node features
        edge_attr: Edge features
        rel_pos: Relative position (j -> i)
        """
        # Конкатенируем все признаки
        edge_input = torch.cat([x_j, x_i, edge_attr, rel_pos], dim=-1)
        
        # Пропускаем через MLP
        return self.edge_mlp(edge_input)


class Processor(nn.Module):
    """
    Процессорная часть архитектуры (многослойный GNN).
    
    Состоит из нескольких последовательных EdgeBlock слоев,
    как описано в Section 3.2 статьи (обычно 10-15 слоев).
    """
    
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        num_layers: int = 10,
        mlp_hidden_dims: Tuple[int, ...] = (128, 128)
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EdgeBlock(
                node_input_dim=node_dim,
                edge_input_dim=edge_dim,
                output_dim=node_dim,
                mlp_hidden_dims=mlp_hidden_dims
            )
            for _ in range(num_layers)
        ])
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Прямой проход через все слои процессора."""
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr, pos)
        return x


class MeshGraphNet(nn.Module):
    """
    Полная архитектура MeshGraphNet (Pfaff et al., 2021).
    
    Структура:
    1. Encoder: Кодирует физические признаки в латентное пространство
    2. Processor: Выполняет многошаговый message passing
    3. Decoder: Декодирует обратно к физическим величинам (ускорение)
    """
    
    def __init__(
        self,
        node_input_dim: int = 5,      # pos(2) + velocity(2) + stress(1) для 2D
        node_output_dim: int = 2,     # Ускорение (2D)
        edge_input_dim: int = 0,      # Признаки ребер (может быть distance и др.)
        latent_dim: int = 128,
        num_processor_layers: int = 10,
        mlp_hidden_dims: Tuple[int, ...] = (128, 128)
    ):
        super().__init__()
        
        self.node_input_dim = node_input_dim
        self.node_output_dim = node_output_dim
        self.latent_dim = latent_dim
        
        # Encoder: Отображает входные признаки в латентное пространство
        self.encoder = MLP(
            input_dim=node_input_dim,
            output_dim=latent_dim,
            hidden_dims=mlp_hidden_dims
        )
        
        # Processor: Многослойный GNN
        self.processor = Processor(
            node_dim=latent_dim,
            edge_dim=edge_input_dim,
            num_layers=num_processor_layers,
            mlp_hidden_dims=mlp_hidden_dims
        )
        
        # Decoder: Отображает латентные признаки к ускорению
        self.decoder = MLP(
            input_dim=latent_dim,
            output_dim=node_output_dim,
            hidden_dims=mlp_hidden_dims
        )
        
        # Инициализация весов
        self._init_weights()
    
    def _init_weights(self):
        """Инициализация весов для стабильности обучения."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Прямой проход модели.
        
        Parameters:
        - x: Node features [N, node_input_dim]
        - edge_index: Graph connectivity [2, E]
        - edge_attr: Edge features [E, edge_input_dim] (опционально)
        - pos: Node positions [N, 2 or 3] (если None, берется из x[:, :2])
        
        Returns:
        - predicted_acceleration: [N, node_output_dim]
        """
        if pos is None:
            pos = x[:, :2]
        
        # Encoder
        latent = self.encoder(x)
        
        # Processor
        latent = self.processor(latent, edge_index, edge_attr, pos)
        
        # Decoder
        acceleration = self.decoder(latent)
        
        return acceleration
    
    def predict_step(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        pos: torch.Tensor,
        velocity: torch.Tensor,
        dt: float = 0.001
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Предсказание следующего шага по времени.
        
        Интегрирование ускорения для получения новых позиций и скоростей.
        
        Parameters:
        - x: Node features
        - edge_index: Graph connectivity
        - pos: Current positions [N, 2]
        - velocity: Current velocities [N, 2]
        - dt: Time step
        
        Returns:
        - new_positions: [N, 2]
        - new_velocities: [N, 2]
        """
        # Предсказываем ускорение
        acceleration = self.forward(x, edge_index, pos=pos)
        
        # Интегрирование (полунеявная схема Эйлера)
        new_velocity = velocity + acceleration * dt
        new_position = pos + new_velocity * dt
        
        return new_position, new_velocity


if __name__ == "__main__":
    # Тест архитектуры
    print("Testing MeshGraphNet architecture...")
    
    # Создаем тестовые данные
    batch_size = 1
    num_nodes = 100
    num_edges = 300
    
    x = torch.randn(num_nodes, 5)  # pos(2) + vel(2) + stress(1)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    pos = torch.randn(num_nodes, 2)
    
    # Создаем модель
    model = MeshGraphNet(
        node_input_dim=5,
        node_output_dim=2,
        latent_dim=64,
        num_processor_layers=3
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Прямой проход
    acceleration = model(x, edge_index, pos=pos)
    print(f"Output acceleration shape: {acceleration.shape}")
    
    # Предсказание шага
    velocity = torch.randn(num_nodes, 2)
    new_pos, new_vel = model.predict_step(x, edge_index, pos, velocity, dt=0.001)
    print(f"New position shape: {new_pos.shape}")
    print(f"New velocity shape: {new_vel.shape}")
    
    print("\nArchitecture test successful!")
