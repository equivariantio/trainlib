from torch.optim import SGD, Adam, AdamW, Optimizer

from trainlib.utils.text import camel_to_snake

_optimizer_comps: list[type[Optimizer]] = [Adam, AdamW, SGD]
optimizer_comp_map: dict[str, type[Optimizer]] = {
    camel_to_snake(_optimizer_comp.__name__): _optimizer_comp
    for _optimizer_comp in _optimizer_comps
}
