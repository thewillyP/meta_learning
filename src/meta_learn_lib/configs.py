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
TRAIN_BATCH = 100
VALIDATION_BATCH = 100
TEST_BATCH = 100
LABEL_MASK = -1.0
WEIGHTS = frozenset({"W", "U", "b", "V", "c"})

cell = rnn(COLUMNS, HIDDEN, Tanh(), "W", "U", "b", ("ln", NoNorm()), ("alpha", Constant(1.0)), ("h", Zeros(), Stored()))
readout = linear(HIDDEN, CLASSES, ("V", LecunNormal())) >> bias((CLASSES,), ("c", Zeros()))
logits = (source("x") >> cell).scan(frozenset({"x"}), ROWS) >> last() >> readout
per_example = logits >> cross_entropy_with_integer_labels("tgt", LABEL_MASK, PerExample())
on_training = per_example.batch(frozenset({"x", "tgt", "h"}), TRAIN_BATCH) >> masked_mean() >> log("train_loss")
validation_example = per_example.rename((("x", "val_x"), ("tgt", "val_tgt"), ("h", "val_h")))
validation_batch = validation_example.batch(frozenset({"val_x", "val_tgt", "val_h"}), VALIDATION_BATCH)
on_validation = validation_batch >> masked_mean() >> log("val_loss")
test_example = per_example.rename((("x", "test_x"), ("tgt", "test_tgt"), ("h", "test_h")))
test_batch = test_example.batch(frozenset({"test_x", "test_tgt", "test_h"}), TEST_BATCH)
on_test = test_batch >> masked_mean() >> log("test_loss")

inner = sgd((WEIGHTS, Fresh()), ("lr", Constant(0.001)), ("wd", Constant(0.00001)), ("mom", Constant(0.0)), "opt")
train_step = (on_training.reparam(gradient_clip(WEIGHTS, HardClip(1.0), "clip")) >> seed()).learn(inner)
tracked = train_step.gradient(rtrl(frozenset({"lr"}), inner.state, "influence_of_lr")).reset(frozenset({"h"}), "resets")
held_out = validation(
    on_validation.reparam(gradient_clip(WEIGHTS, HardClip(1.0), "val_clip")),
    (WEIGHTS, Fresh()),
    frozenset({"val_h"}),
    "val_resets",
)
tested = validation(
    on_test,
    (WEIGHTS, Fresh()),
    frozenset({"test_h"}),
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
oho_rnn32 = (tested >> drop() >> tracked >> held_out >> seed()).learn(meta)
