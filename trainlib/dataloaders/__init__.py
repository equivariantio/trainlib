from trainlib.dataloader import EstimatorDataLoader
from trainlib.utils.text import camel_to_snake
from trainlib.dataloaders.memory import SupervisedDataLoader

_dataloaders = [
    SupervisedDataLoader,
]
dataloader_map: dict[str, type[EstimatorDataLoader]] = {
    camel_to_snake(_dataloader.__name__): _dataloader
    for _dataloader in _dataloaders
}

