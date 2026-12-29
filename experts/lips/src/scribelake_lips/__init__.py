"""ScribeLake lips expert: lip reading (visual speech recognition).

Our own PyTorch rebuild of the Auto-AVSR visual-only model
(https://github.com/mpc001/auto_avsr). It reads the words a person says
from the movement of their mouth in a video, with no sound.

    preprocess/  find the face, cut out the mouth, make the frames the model eats
    model/       the network itself (front-end, encoder, decoder) and the loader
"""

__version__ = "0.1.0"
