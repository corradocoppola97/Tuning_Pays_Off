"""A `Run` is the smallest unit of work: one training of one network with one optimizer."""
import json
from dataclasses import asdict, dataclass, field
from .config import BATCH_SIZE, MAIN_INIT, MAIN_SEED


@dataclass(frozen=True)
class Run:
    dataset: str            # ucmerced | cifar10 | cifar100
    arch: str               # baseline | wide | deep | deepwide | resnet50 | mobilenetv2
    optimizer: str          # Keras optimizer name, or 'LBFGS'
    hp: str                 # 'default' | 'tuned' | 'grid-<hash>'
    hparams_json: str       # resolved hyperparameters (JSON, sorted keys); '{}' for LBFGS
    augmentation: bool
    epochs: int             # epochs (L-BFGS: maximum number of iterations)
    seed: int = MAIN_SEED
    init: str = MAIN_INIT
    batch_size: int = BATCH_SIZE
    lbfgs_mode: str = ""    # LBFGS only: 'standard' | 'differentiable', optionally + '-legacyloss'
    section: str = field(default="", compare=False)  # provenance only, not part of the key

    @property
    def hparams(self) -> dict:
        return json.loads(self.hparams_json)

    @property
    def key(self) -> str:
        opt = self.optimizer + (f"-{self.lbfgs_mode}" if self.lbfgs_mode else "")
        return (f"{self.dataset}__{self.arch}__{opt}__{self.hp}__aug{int(self.augmentation)}"
                f"__{self.init}__seed{self.seed}__ep{self.epochs}__bs{self.batch_size}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hparams"] = self.hparams
        d["key"] = self.key
        return d

    @staticmethod
    def from_dict(d: dict) -> "Run":
        names = Run.__dataclass_fields__.keys()
        return Run(**{k: v for k, v in d.items() if k in names})


def make_run(dataset, arch, optimizer, hp, hparams: dict, augmentation, epochs, seed=MAIN_SEED,
             init=MAIN_INIT, batch_size=BATCH_SIZE, lbfgs_mode="", section="") -> Run:
    return Run(dataset=dataset, arch=arch, optimizer=optimizer, hp=hp,
               hparams_json=json.dumps(hparams, sort_keys=True), augmentation=bool(augmentation),
               epochs=int(epochs), seed=int(seed), init=init, batch_size=int(batch_size),
               lbfgs_mode=lbfgs_mode, section=section)
