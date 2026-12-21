import torch.nn as nn
import torch.nn.functional as F

from .decoders import TaskDecoder
from .encoder import SharedEncoder


TASK_OUTPUT_CHANNELS = {"segmentation": None, "depth": 1, "normals": 3}


class MultiTaskModel(nn.Module):
    def __init__(
        self,
        num_classes=40,
        tasks=("segmentation", "depth", "normals"),
        pretrained=False,
        decoder_channels=128,
    ):
        super().__init__()
        self.tasks = tuple(tasks)
        unknown = set(self.tasks) - set(TASK_OUTPUT_CHANNELS)
        if not self.tasks or unknown:
            raise ValueError(f"Invalid task selection: {self.tasks}")
        self.encoder = SharedEncoder(pretrained=pretrained)
        self.decoders = nn.ModuleDict(
            {
                task: TaskDecoder(
                    num_classes if task == "segmentation" else TASK_OUTPUT_CHANNELS[task],
                    decoder_channels=decoder_channels,
                )
                for task in self.tasks
            }
        )

    def forward(self, image):
        features = self.encoder(image)
        predictions = {
            task: decoder(features, image.shape[-2:])
            for task, decoder in self.decoders.items()
        }
        if "depth" in predictions:
            predictions["depth"] = F.softplus(predictions["depth"])
        return predictions
