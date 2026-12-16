"""Audio models. Encoders (sound -> responses) are also importable from
:mod:`deepSTRF.models.audio.encoding`, decoders (responses -> sound) from
:mod:`deepSTRF.models.audio.decoding`; this flat namespace exports both."""
from .audio_model import AudioEncodingModel
from .audio_zoo import Linear, LinearNonlinear, NetworkReceptiveField, DNet, ConvNet2D, Transformer, StateNet, WingertCNN
from .icnet import ICNet
from .decoding import AudioDecodingModel, WienerFilter, MeanTargetBaseline

__all__ = ['AudioEncodingModel',
           'Linear',
           'LinearNonlinear',
           'NetworkReceptiveField',
           'DNet',
           'ConvNet2D',
           'Transformer',
           'StateNet',
           'WingertCNN',
           'ICNet',
           'AudioDecodingModel',
           'WienerFilter',
           'MeanTargetBaseline']