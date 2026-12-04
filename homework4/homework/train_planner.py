"""
Usage:
    python3 -m homework.train_planner --your_args here
"""


import argparse
from datetime import datetime
from pathlib import Path


import numpy as np
import torch
import torch.utils.tensorboard as tb

from .models import load_model, save_model
from .datasets.road_dataset import load_data
from .metrics import PlannerMetric

class Loss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_func = torch.nn.L1Loss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (N, C) tensor of unnormalized class scores
            labels: (N,) tensor of ground truth class indices

        Returns:
            loss: scalar tensor
        """
        return self.loss_func(logits, labels)


def train(
        stride: int = 1,
        kernel_size: int = 1,
        model_name: str ="mlp_planner",
        exp_dir: str = "logs",
        num_epoch: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
        seed: int = 2024,
        num_workers: int = 2,
        **kwargs,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        print("CUDA not available, using CPU")
        device = torch.device("cpu")

    # set random seed so each run is deterministic
    torch.manual_seed(seed)
    np.random.seed(seed)

    # directory with timestamp to save tensorboard logs and model checkpoints
    log_dir = Path(exp_dir) / f"{model_name}_{datetime.now().strftime('%m%d_%H%M%S')}"
    logger = tb.SummaryWriter(log_dir)

    # note: the grader uses default kwargs, you'll have to bake them in for the final submission
    model = load_model(model_name, **kwargs)

    # checkpoint = Path("homework") / f"{model_name}.th"
    # if checkpoint.exists():
    #     model.load_state_dict(
    #         torch.load(checkpoint, map_location="cpu", weights_only=True)
    #     )
    #     print (f"Loaded model weights from checkpoint: {checkpoint.name}")
    # else:
    #     print(f"No checkpoint found at {checkpoint.name}, training from scratch")

    model = model.to(device)
    model.train()
    train_metrics =  PlannerMetric()
    val_metrics = PlannerMetric()
    train_data = load_data("drive_data/train",transform_pipeline="aug", shuffle=True, batch_size=batch_size, num_workers=num_workers)
    val_data = load_data("drive_data/val",transform_pipeline="default", shuffle=False, batch_size=batch_size, num_workers=num_workers)

    # create loss function and optimizer
    loss_func = Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    global_step = 0
    best_val_L1 = float('inf')

    le=[]
    lae=[]
    #training loop
    for epoch in range(num_epoch):
        model.train()
        train_metrics.reset()  # reset metrics at the beginning of each epoch

        for batch in train_data:
            left = batch["track_left"].to(device)
            right = batch["track_right"].to(device)
            waypoints= batch["waypoints"].to(device)
            mask = batch ["waypoints_mask"].to(device)
            pred_waypoints= model(track_left = left, track_right = right)
            loss= loss_func(pred_waypoints, waypoints)
            #backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # compute training accuracy

            train_metrics.add(pred_waypoints, waypoints, mask)
            logger.add_scalar("train_loss", loss.item(), global_step)
            global_step += 1

        with torch.inference_mode():
            model.eval()
            val_metrics.reset()  # reset metrics for validation

            for batch in val_data:
                left = batch["track_left"].to(device)
                right = batch["track_right"].to(device)
                waypoints = batch["waypoints"].to(device)
                mask = batch["waypoints_mask"].to(device)

                # compute validation accuracy
                pred_waypoints = model(track_left = left, track_right = right)
                val_metrics.add(pred_waypoints, waypoints, mask)

        # log average train and val accuracy to tensorboard
        epoch_train_le = train_metrics.compute()["longitudinal_error"]
        epoch_val_le = val_metrics.compute()["longitudinal_error"]
        le.append(epoch_val_le)
        epoch_train_lae = train_metrics.compute()["lateral_error"]
        epoch_val_lae = val_metrics.compute()["lateral_error"]
        lae.append(epoch_val_lae)
        epoch_train_L1 = train_metrics.compute()["l1_error"]
        epoch_val_L1 = val_metrics.compute()["l1_error"]


        if epoch_val_L1 < best_val_L1:
            best_val_L1 = epoch_val_L1
            save_model(model)
            torch.save(model.state_dict(), log_dir / f"{model_name}_{lr}.th")

        logger.add_scalar("train_L1", epoch_train_L1, epoch)
        logger.add_scalar("val_L1", epoch_val_L1, epoch)
        logger.add_scalar("train_le", epoch_train_le, epoch)
        logger.add_scalar("val_le", epoch_val_le, epoch)
        logger.add_scalar("train_lae", epoch_train_lae, epoch)
        logger.add_scalar("val_lae", epoch_val_lae, epoch)

        if epoch == 0 or epoch == num_epoch - 1 or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:2d} / {num_epoch:2d}: "
                f"train_le={epoch_train_le:.4f} "
                f"train_lae={epoch_train_lae:.4f} "
                f"val_le={epoch_val_le:.4f} "
                f"val_lae={epoch_val_lae:.4f} "
                f"Best val_le={min(le):.4f} "
                f"Best val_lae={min(lae):.4f} "           
                
            )

    # save and overwrite the model in the root directory for grading
    # save_model(model)

    # save a copy of model weights in the log directory
    #torch.save(model.state_dict(), log_dir / f"{model_name}.th")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--kernel_size", type=int, default=1)
    parser.add_argument("--exp_dir", type=str, default="logs")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2024)

    train(**vars(parser.parse_args()))

