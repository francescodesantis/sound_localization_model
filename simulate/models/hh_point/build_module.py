"""
Compile the NESTML neuron models in this directory into the NEST extension module `hhmodule`.

    cd simulate && python models/hh_point/build_module.py

Then call load_module(nest) after every nest.ResetKernel() (ResetKernel unloads extension
modules in NEST 3.8). Build files go to models/hh_point/build/ (not versioned).

macOS: the conda clang 14 cannot parse the libc++ headers of recent macOS SDKs. Build with an
older SDK: SDKROOT=CONDA_BUILD_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX13.3.sdk
(both exported). On Leonardo the cluster toolchain is used as is.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = "hhmodule"


def build():
    from pynestml.frontend.pynestml_frontend import generate_nest_target
    generate_nest_target(input_path=sorted(str(p) for p in HERE.glob("*.nestml")),
                         target_path=str(HERE / "build"), module_name=MODULE, logging_level="WARNING")


def load_module(nest):
    """Install the module; call it after every ResetKernel."""
    try:
        nest.Install(MODULE)
    except Exception as e:  # already installed
        if "already" not in str(e).lower():
            raise


if __name__ == "__main__":
    build()
