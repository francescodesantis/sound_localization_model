"""
Compatibility alias: the LIF network moved to models/lif/ (2026-12-02).

Results pickled with dill before the move (results/*.pic) store classes under
models.BrainstemModel.<module>; each module here only re-exports the module of models/lif/ so those
files still load. New code imports from models.lif.
"""
