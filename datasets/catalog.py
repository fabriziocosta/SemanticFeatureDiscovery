"""A generic catalog of demo archives; the app consumes only these descriptors."""
from dataclasses import asdict, dataclass
from typing import Callable

from .aesop.source import aesop_zip
from .news20.source import news20_zip


@dataclass(frozen=True)
class Demo:
    id: str
    name: str
    labeled: bool
    source: str
    _build: Callable[[bool],bytes]

    def describe(self):
        return {k:v for k,v in asdict(self).items() if k!="_build"}

    def archive(self, labels=True):
        return self._build(labels and self.labeled)


DEMOS = {
    d.id:d for d in (
        Demo("news20","20 Newsgroups",True,"https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset",
             lambda labeled:news20_zip(labeled=labeled)),
        Demo("aesop","Aesop’s Fables",False,"https://www.gutenberg.org/ebooks/21",lambda _:aesop_zip()),
    )
}
