import math

from .choices.activations import Tanh
from .choices.clips import HardClip
from .choices.initializers import Constant, LecunNormal, Zeros
from .choices.norms import NoNorm
from .choices.reductions import PerExample
from .choices.starters import Fresh, Stored
from .library.layers import bias, linear, rnn, source
from .library.learning_rules import rtrl
from .library.losses import cross_entropy_with_integer_labels, masked_mean
from .library.optimizers import adam, projected, sgd
from .library.reparametrizations import gradient_clip
from .library.validation import validation
from .library.wiring import drop, last, log, seed

ROWS = 28
COLUMNS = 28
CLASSES = 10
HIDDEN = 32
BATCH = 100
LABEL_MASK = -1.0
WEIGHTS = frozenset({"W", "U", "b", "V", "c"})

cell = rnn(COLUMNS, HIDDEN, Tanh(), "W", "U", "b", ("ln", NoNorm()), ("alpha", Constant(1.0)), ("h", Zeros(), Stored()))
readout = linear(HIDDEN, CLASSES, ("V", LecunNormal())) >> bias((CLASSES,), ("c", Zeros()))
logits = (source("x") >> cell).scan(frozenset({"x"}), ROWS) >> last() >> readout
per_example = logits >> cross_entropy_with_integer_labels("tgt", LABEL_MASK, PerExample())
classify = per_example.batch(frozenset({"x", "tgt", "h"}), BATCH) >> masked_mean() >> log("loss")

on_training = classify.rename((("loss", "train_loss"),))
inner = sgd((WEIGHTS, Fresh()), ("lr", Constant(0.001)), ("wd", Constant(0.00001)), ("mom", Constant(0.0)), "opt")
train_step = (on_training.reparam(gradient_clip(WEIGHTS, HardClip(1.0), "clip")) >> seed()).learn(inner)
tracked = train_step.gradient(rtrl(frozenset({"lr"}), inner.state, "influence_of_lr")).reset(frozenset({"h"}), "resets")
on_validation = classify.rename((("x", "val_x"), ("tgt", "val_tgt"), ("loss", "val_loss")))
held_out = validation(
    on_validation.reparam(gradient_clip(WEIGHTS, HardClip(1.0), "val_clip")),
    (WEIGHTS, Fresh()),
    frozenset({"h"}),
    "val_resets",
)
tested = validation(
    classify.rename((("x", "test_x"), ("tgt", "test_tgt"), ("loss", "test_loss"))),
    (WEIGHTS, Fresh()),
    frozenset({"h"}),
    "test_resets",
)
meta = projected(
    adam(
        (frozenset({"lr"}), Fresh()),
        ("meta_lr", Constant(0.0001)),
        ("meta_wd", Constant(0.0)),
        ("meta_mom", Constant(0.95)),
        0.9999,
        1e-8,
        0.0,
        "meta_opt",
    ),
    0.0,
    math.inf,
)
oho_rnn32 = (tracked >> tested >> drop() >> held_out >> seed()).learn(meta)
