from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FILE = Path(__file__).parent.absolute()


class use_style:
    def __init__(
        self,
        style: list[str] | None = None,
        **kwargs: str,
    ) -> None:
        super().__init__()

        if style is None:
            style = [str(Path(FILE, "custom.mplstyle"))]
        self.style = style + [kwargs]
        self.previous_style = {}

    def __enter__(self) -> None:
        self.previous_style = mpl.rcParams.copy()
        if self.style is not None:
            plt.style.use(self.style)

    def __exit__(self, *args: str, **kwargs: str) -> None:
        mpl.rcParams.update(self.previous_style)


def set_style(
    style: list[str] | None = None,
    **kwargs: str,
) -> None:
    if style is None:
        style = [str(Path(FILE, "custom.mplstyle"))]

    plt.style.use(style + [kwargs])
