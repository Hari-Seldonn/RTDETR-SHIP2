
from .presnet import *
from .presnet_ship import *
from .test_resnet import *

# RegNet is an optional backbone that depends on Hugging Face transformers.
# RT-DETR-Ship uses PResNetShip/ResNet18 and must not require that unrelated
# package merely while importing the backbone registry.
try:
    from .regnet import *
except ModuleNotFoundError as exc:
    if exc.name != 'transformers':
        raise

from .common import *
from .dla import *
