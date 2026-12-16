"""Encoding models: audio → neural responses.

The models that predict a population's responses from the sound, gathered in one
namespace, mirroring :mod:`deepSTRF.models.audio.decoding` (neural activity → sound).
The classes are the same objects as in :mod:`deepSTRF.models.audio`; either import
path works::

    from deepSTRF.models.audio.encoding import StateNet
    from deepSTRF.models.audio.decoding import WienerFilter

Datasets serve both directions and stay in :mod:`deepSTRF.datasets.audio`.
"""
from .audio_model import AudioEncodingModel
from .audio_zoo import Linear, LinearNonlinear, NetworkReceptiveField, DNet, ConvNet2D, Transformer, StateNet, WingertCNN
from .icnet import ICNet

__all__ = ['AudioEncodingModel',
           'Linear',
           'LinearNonlinear',
           'NetworkReceptiveField',
           'DNet',
           'ConvNet2D',
           'WingertCNN',
           'Transformer',
           'StateNet',
           'ICNet']
