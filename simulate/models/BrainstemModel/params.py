# Alias of models/lif/params.py (see __init__.py): same module object, so pickled classes resolve.
import sys
from ..lif import params as _module

sys.modules[__name__] = _module
