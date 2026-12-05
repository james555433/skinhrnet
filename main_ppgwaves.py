import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from aggregate import MobileNetv3PredictHR, PredictHR
from dataloader import VideoDataset
from utils import indices


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 0.0001
BATCH_SIZE = 3
NUMBER_OF_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_MIN_DELTA = 0.0001


class EarlyStopping:
    def __init__(self, patience, min_delta, checkpoint_path):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = Path(checkpoint_path)
        self.best_loss = None
        self.counter = 0

    def __call__(self, validation_loss, model):
        if self.best_loss is None or validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)
        else:
            self.counter += 1
        if self.counter >= self.patience:
            state = torch.load(
                self.checkpoint_path,
                map_location=DEVICE,
                weights_only=True,
            )
            model.load_state_dict(state)
            return True
        return False


def train(model, optimizer, train_loader, validation_loader, fold, scheduler, writer, save_prefix):
    best_checkpoint = Path(f"{save_prefix}_{fold + 1}_bestval.pth")
    best_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        checkpoint_path=best_checkpoint,
    )
    least_loss = float("inf")

    for epoch in range(NUMBER_OF_EPOCHS):
        print(f"{epoch + 1}/{NUMBER_OF_EPOCHS} Elapsed")
        model.train()
        progress = tqdm(train_loader)
        for index, batch in enumerate(progress):
            x = batch["video"].to(DEVICE)
            target = batch["wavelength"].to(DEVICE)
            prediction = model(x)
            if index == 0 and epoch == 0:
                print(prediction.shape)
            optimizer.zero_grad()
            loss = nn.functional.l1_loss(prediction, target)
            writer.add_scalar("Loss/train", loss.item(), epoch)
            progress.set_postfix(loss=loss.item())
            loss.backward()
            optimizer.step()

        model.eval()
        progress = tqdm(validation_loader)
        total_validation_loss = 0.0
        with torch.no_grad():
            for batch in progress:
                x = batch["video"].to(DEVICE)
                target = batch["wavelength"].to(DEVICE)
                loss = nn.functional.l1_loss(model(x), target)
                total_validation_loss += loss.item() * x.size(0)

        validation_loss = total_validation_loss / len(validation_loader)
        progress.set_postfix(loss=validation_loss)
        scheduler.step(validation_loss)
        if early_stopping(validation_loss, model):
            print(f"Early stopping at epoch {epoch + 1}")
            print(f"Best validation loss: {early_stopping.best_loss:.6f}")
            break
        if validation_loss < least_loss:
            torch.save(
                model.state_dict(),
                f"{save_prefix}_{fold + 1}_leastloss.pth",
            )
            least_loss = validation_loss

    torch.save(
        model.state_dict(),
        f"{save_prefix}_{epoch}_{fold + 1}_final.pth",
    )


def build_model(name):
    if name == "SkinHRNet":
        return PredictHR()
    if name == "SkinHRNet-lite":
        return MobileNetv3PredictHR()
    raise ValueError(f"Unsupported model: {name}")


def main():
    parser = argparse.ArgumentParser(description="Train a wavelength model.")
    parser.add_argument(
        "--model",
        choices=("SkinHRNet", "SkinHRNet-lite"),
        default="SkinHRNet",
    )
    parser.add_argument("--csv", default="../index_npy_cfirst.csv")
    parser.add_argument("--random-wl-path", default="peridogram_dataset/train")
    parser.add_argument("--mock-wavelength-path", default="mock_wavelength_norm")
    parser.add_argument("--save-prefix", default=None)
    args = parser.parse_args()

    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    save_prefix = args.save_prefix or f"./{args.model}"
    writer = SummaryWriter()
    dataset = VideoDataset(
        csv_file=args.csv,
        random_wl_path=args.random_wl_path,
        diff_input=True,
        mock_wavelength_path=args.mock_wavelength_path,
    )
    validation_dataset = VideoDataset(
        csv_file=args.csv,
        diff_input=True,
        mock_wavelength_path=args.mock_wavelength_path,
    )
    folds = indices(args.csv)

    for fold, (train_indices, validation_indices) in enumerate(folds):
        print(f"Fold {fold + 1}")
        model = build_model(args.model).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = ReduceLROnPlateau(optimizer, "min", patience=5)
        train_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=SubsetRandomSampler(train_indices),
            num_workers=1,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            sampler=SubsetRandomSampler(validation_indices),
            num_workers=1,
        )
        train(
            model,
            optimizer,
            train_loader,
            validation_loader,
            fold,
            scheduler,
            writer,
            save_prefix,
        )
        del model
    writer.close()


if __name__ == "__main__":
    main()
