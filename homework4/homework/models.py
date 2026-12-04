from pathlib import Path

import torch
import torch.nn as nn

HOMEWORK_DIR = Path(__file__).resolve().parent
INPUT_MEAN = [0.2788, 0.2657, 0.2629]
INPUT_STD = [0.2064, 0.1944, 0.2252]


class MLPPlanner(nn.Module):
    class Block(nn.Module):
        def __init__(self, in_channel: int, out_channel: int):
            super().__init__()
            self.linear = nn.Linear(in_channel, out_channel)
            self.norm = nn.BatchNorm1d(out_channel)
            self.relu = nn.ReLU()
            if in_channel != out_channel:
                self.skip = nn.Linear(in_channel, out_channel)
            else:
                self.skip = nn.Identity()

        def forward(self, x):
            y = self.relu(self.norm(self.linear(x)))
            return self.skip(x) + y
    def __init__(
        self,
        n_track: int = 10,
        n_waypoints: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ):
        """
        Args:
            n_track (int): number of points in each side of the track (B, n_track, 2)
            n_waypoints (int): number of waypoints to predict
        """
        super().__init__()

        self.n_track = n_track
        self.n_waypoints = n_waypoints
        layers=[]
        layers.append(nn.Flatten())
        c1 = n_track * 2 *2
        for _ in range(num_layers):
            layers.append(self.Block(c1, hidden_dim))
            c1 = hidden_dim
        layers.append(nn.Linear(hidden_dim, n_waypoints * 2))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        track_left: torch.Tensor,
        track_right: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Predicts waypoints from the left and right boundaries of the track.

        During test time, your model will be called with
        model(track_left=..., track_right=...), so keep the function signature as is.

        Args:
            track_left (torch.Tensor): shape (b, n_track, 2)
            track_right (torch.Tensor): shape (b, n_track, 2)

        Returns:
            torch.Tensor: future waypoints with shape (b, n_waypoints, 2)
        """
        x = torch.cat([track_left, track_right], dim=-1)
        out = self.net(x)
        return out.view(-1, self.n_waypoints, 2)

class TransformerPlanner(nn.Module):
    class TransformerLayer(nn.Module):
        def __init__(self, d_model: int, nhead: int = 8):
            super().__init__()
            self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
            self.linear1 = nn.Linear(d_model, d_model * 4)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(d_model * 4, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x):
            x=self.norm1(x)
            attn_output, _ = self.self_attn(x, x, x)
            x = self.norm2(x + attn_output)
            x = x + self.linear2(self.relu(self.linear1(x)))
            return x
    def __init__(
        self,
        n_track: int = 10,
        n_waypoints: int = 3,
        d_model: int = 64, # embedding dimension
        nhead: int = 8,
        num_layers: int = 3,
    ):
        super().__init__()

        self.n_track = n_track
        self.n_waypoints = n_waypoints
        self.track_proj = nn.Linear(2,d_model)
        self.waypoint_head = nn.Linear(d_model,2)

        self.query_embed = nn.Embedding(n_waypoints, d_model)
        self.pos_embed = nn.Embedding(n_track*2, d_model)
        self.network = torch.nn.Sequential(*[self.TransformerLayer(d_model, nhead) for _ in range(num_layers)])

    def forward(
        self,
        track_left: torch.Tensor,
        track_right: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Predicts waypoints from the left and right boundaries of the track.

        During test time, your model will be called with
        model(track_left=..., track_right=...), so keep the function signature as is.

        Args:
            track_left (torch.Tensor): shape (b, n_track, 2)
            track_right (torch.Tensor): shape (b, n_track, 2)

        Returns:
            torch.Tensor: future waypoints with shape (b, n_waypoints, 2)
        """
        x = torch.cat([track_left, track_right], dim=1)
        track_tokens=self.track_proj(x)
        positions= torch.arange(track_tokens.size(1), device =x.device)
        track_tokens=track_tokens + self.pos_embed(positions)

        queries = self.query_embed.weight.unsqueeze(0).expand(x.size(0),-1,-1)
        tokens= self.network(torch.cat([queries, track_tokens], dim=1))
        waypoint_tokens=tokens[:,:self.n_waypoints]
        return self.waypoint_head(waypoint_tokens)  # [B, 3, 2]
  



class CNNPlanner(torch.nn.Module):
    def __init__(
        self,
        n_waypoints: int = 3,
    ):
        super().__init__()

        self.n_waypoints = n_waypoints

        self.register_buffer("input_mean", torch.as_tensor(INPUT_MEAN), persistent=False)
        self.register_buffer("input_std", torch.as_tensor(INPUT_STD), persistent=False)

    def forward(self, image: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            image (torch.FloatTensor): shape (b, 3, h, w) and vals in [0, 1]

        Returns:
            torch.FloatTensor: future waypoints with shape (b, n, 2)
        """
        x = image
        x = (x - self.input_mean[None, :, None, None]) / self.input_std[None, :, None, None]

        raise NotImplementedError


MODEL_FACTORY = {
    "mlp_planner": MLPPlanner,
    "transformer_planner": TransformerPlanner,
    "cnn_planner": CNNPlanner,
}


def load_model(
    model_name: str,
    with_weights: bool = False,
    **model_kwargs,
) -> torch.nn.Module:
    """
    Called by the grader to load a pre-trained model by name
    """
    m = MODEL_FACTORY[model_name](**model_kwargs)

    if with_weights:
        model_path = HOMEWORK_DIR / f"{model_name}.th"
        assert model_path.exists(), f"{model_path.name} not found"

        try:
            m.load_state_dict(torch.load(model_path, map_location="cpu"))
        except RuntimeError as e:
            raise AssertionError(
                f"Failed to load {model_path.name}, make sure the default model arguments are set correctly"
            ) from e

    # limit model sizes since they will be zipped and submitted
    model_size_mb = calculate_model_size_mb(m)

    if model_size_mb > 20:
        raise AssertionError(f"{model_name} is too large: {model_size_mb:.2f} MB")

    return m


def save_model(model: torch.nn.Module) -> str:
    """
    Use this function to save your model in train.py
    """
    model_name = None

    for n, m in MODEL_FACTORY.items():
        if type(model) is m:
            model_name = n

    if model_name is None:
        raise ValueError(f"Model type '{str(type(model))}' not supported")

    output_path = HOMEWORK_DIR / f"{model_name}.th"
    torch.save(model.state_dict(), output_path)

    return output_path


def calculate_model_size_mb(model: torch.nn.Module) -> float:
    """
    Naive way to estimate model size
    """
    return sum(p.numel() for p in model.parameters()) * 4 / 1024 / 1024
