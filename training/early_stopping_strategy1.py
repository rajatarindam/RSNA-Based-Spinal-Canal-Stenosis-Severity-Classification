"""
Early stopping with full checkpoint support for Strategy 1.

Features
--------
• Best model saving
• Latest checkpoint saving
• True resume support
"""

import torch


class EarlyStoppingStrategy1:

    def __init__(

        self,

        patience,

        checkpoint_path,

        best_model_path,

    ):

        self.patience = patience

        self.counter = 0

        self.best_score = float("-inf")

        self.best_epoch = -1

        self.checkpoint_path = checkpoint_path

        self.best_model_path = best_model_path

        self.should_stop = False

    def __call__(

        self,

        epoch,

        score,

        model,

        optimizer,

    ):

        improved = score > self.best_score

        if improved:

            self.best_score = score

            self.best_epoch = epoch

            self.counter = 0

            torch.save(

                model.state_dict(),

                self.best_model_path,

            )

            print(

                f"\n✓ Best model updated "

                f"(Epoch {epoch + 1}) "

                f"Macro F1 = {score:.4f}"

            )

        else:

            self.counter += 1

            print(

                f"\nNo improvement "

                f"({self.counter}/{self.patience})"

            )

            if self.counter >= self.patience:

                self.should_stop = True

        torch.save(

            {

                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "optimizer_state_dict": optimizer.state_dict(),

                "best_score": self.best_score,

                "best_epoch": self.best_epoch,

                "early_stop_counter": self.counter,

                "learning_rate": optimizer.param_groups[0]["lr"],

            },

            self.checkpoint_path,

        )