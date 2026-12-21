from .multitask_model import MultiTaskModel


class IndependentTaskModel(MultiTaskModel):
    def __init__(self, task, num_classes=40, pretrained=False, decoder_channels=128):
        super().__init__(
            num_classes=num_classes,
            tasks=(task,),
            pretrained=pretrained,
            decoder_channels=decoder_channels,
        )
        self.task = task
