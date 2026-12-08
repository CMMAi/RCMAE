import matplotlib.pyplot as plt

# import seaborn as sns
import numpy as np
from .normalization import *
from .accuracy import *


def print_space():
    return "\n" * 3 + "=" * 100 + "\n" * 3


def plot_learningCurve(accuracy_record, ckpt_dir, title=None):
    train_acc, valid_acc, test_acc = accuracy_record
    epochs = list(range(1, len(train_acc) + 1))
    plt.figure(figsize=(8, 6))
    plt.rcParams["font.size"] = "14"
    plt.plot(epochs, train_acc, label=f"train: {np.max(train_acc):.4f}")
    plt.plot(epochs, valid_acc, label=f"valid: {np.max(valid_acc):.4f}")
    plt.plot(epochs, test_acc, label=f"test: {np.max(test_acc):.4f}")
    plt.legend()
    plt.grid(alpha=0.7)
    plt.xlabel("Epochs")
    plt.ylabel("R2 Score")
    plt.ylim([-0.1, 1.05])
    plt.title(title)
    plt.savefig(ckpt_dir / "learningCurve.png")
    plt.close()


def plot_lossCurve(loss_record, ckpt_dir, title=None):
    train_loss, valid_loss, test_loss = loss_record
    epochs = list(range(1, len(train_loss) + 1))
    plt.figure(figsize=(8, 6))
    plt.rcParams["font.size"] = "14"
    plt.plot(epochs, train_loss, label=f"train: {np.min(train_loss):.4f}")
    plt.plot(epochs, valid_loss, label=f"valid: {np.min(valid_loss):.4f}")
    plt.plot(epochs, test_loss, label=f"test: {np.min(test_loss):.4f}")
    plt.legend()
    plt.grid()
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title(title)
    plt.savefig(ckpt_dir / "lossCurve.png")
    plt.close()


def plot_target_accuracy(target_accuracy_record, epoch_num, ckpt_dir, evaluation):
    epochs = list(range(1, epoch_num + 1))

    for i, name in enumerate(["Training", "Validation", "Testing"]):
        plt.figure(figsize=(8, 6))
        plt.rcParams["font.size"] = "14"
        for target in target_accuracy_record.keys():
            acc = target_accuracy_record[target][i]
            plt.plot(epochs, acc, label=f"{target}: {np.max(acc):.4f}")
        plt.legend()
        plt.grid()
        plt.xlabel("Epochs")
        plt.ylabel(evaluation)
        plt.ylim([-0.1, 1.05])
        plt.title(f"{name} {evaluation}")
        plt.savefig(ckpt_dir / f"{name}_Target_{evaluation}.png")
        plt.close()
