"""
Parameters of the LIF point network.

The wiring and synaptic-kinetics groups (POP_NUM, POP_CONV, SYN_DELAYS, EXC_REV, INH_REV,
TAUS_{EX,IN}_{RISE,DECAY}) are defined once in models/shared_params.py, shared with the point-HH
and multicompartment networks; Parameters embeds them under the same names, so p.POP_CONV,
per-instance overrides and pickled results work as before. Defined here: the LIF-specific groups
(SYN_WEIGHTS, membrane constants, CONFIG) and the cochlea settings.
"""
from dataclasses import dataclass, field
from utils.cochlea_utils import ITD_REMOVAL_STRAT
from .. import shared_params as shared

@dataclass
class Parameters:
    key: str = "default_params"

    cochlea: dict[str, dict[str, float]] = field(
        default_factory=lambda: (
            {
                "gammatone": {
                    "hrtf_params": {
                        "subj_number": 0,
                        "ild_only": False,
                        "itd_remove_strategy": ITD_REMOVAL_STRAT.COMPUTED,
                        "apply_gating": True,
                        "ramp_ms": 10,
                    },
                    "noise_factor": 0.3,
                    "refractory_period": 1,  # ms
                    "amplif_factor": 7,
                },
                "TanCarney": {
                    "hrtf_params": {
                        "subj_number": 0,
                        "itd_remove_strategy": ITD_REMOVAL_STRAT.ESTIMATE_FROM_HRTF,
                        "apply_gating": True,
                        "ramp_ms": 10,
                    },
                    "cochlea_params": None,
                    "rng_seed": 42,
                    "omni_noise_level": 0,
                },
                "Zilany": {
                    "hrtf_params": {
                        "subj_number": 0,
                        "simulation_mode": "angle", #  "angle", "artificial_itd", "artificial_ild"
                        "artificial_itd": 0.0,      # in seconds (e.g. 0.0005 for 500us)
                        "artificial_ild": 0.0,      # in dB
                        "artificial_ild_exp": 0.0, 
                        "cue_to_apply": "HRTF", #if mode = angle, possibility to apply "HRTF", "itd_only", "ild_only"
                    },
                    "cochlea_params": {
                        "anf_num": (6, 2, 2),            # Example fiber counts (HSR, MSR, LSR)
                        "species": "human",
                        "cohc": 1.0,
                        "cihc": 1.0,
                        "powerlaw": "approximate",
                        "ffGn": False
                    },
                    "rng_seed": 42,
                    # True = both ears share the spike-generator noise (pre-2026-11-30 behaviour,
                    # used for the LIF paper results); False = independent noise per ear
                    "shared_ear_noise": False,
                    "omni_noise_level": 0,
                },
                "CI": {
                    "hrtf_params": {
                        "subj_number": 0,
                        "cue_to_apply": "HRTF",
                    },
                    "rng_seed": 42,
                    "omni_noise_level": 0,
                }  
            }
        )
    )


    # 1. --- Network Parameters  -----------------

    # Wiring: shared with the other networks (models/shared_params.py)
    n_ANFs: int = shared.N_ANFS  # Total ANFs in model
    POP_NUM = shared.POP_NUM
    POP_CONV = shared.POP_CONV
    SYN_DELAYS = shared.SYN_DELAYS

    # 2. --- Synaptic Parameters  -----------------
    # ------------------------------------------------------------

    @dataclass
    class SYN_WEIGHTS:
        ANFs2SBCs: float = 12.0  # known LIF limitation (smoke test 2026-12-01): one ANF EPSP ~9 mV vs 21 mV to threshold,
        # so the SBC needs ~3 coincident inputs: spont ~0 sp/s (target 30-70). No weight meets spont, driven rate and VS
        # together (20-25 nS: spont 14-24, sust ~170 at 500 Hz/60 dB, no VS gain; 28 nS: spont 32, sust 248). Kept at 12
        # (LSO/MSO tuned on it); the SBC targets are a criterion for choosing LIF vs HH point (KLT) network.
        ANFs2GBCs: float = 5.0#3#7.0 #high
        #      
        GBCs2LNTBCs: float = 80.0  # tuned: single GBC input must relay 1:1 (POP_CONV = 1), EPSP ~23 mV vs 19 mV threshold; 60-70 nS is the transmission edge. Roberts 2014 evoked EPSPs are only 6 mV (~20 nS here), i.e. 1 input is weaker in slice (was 5.0)
        GBCs2MNTBCs: float = 30.0 #high
        #
        SBCs2LSO: float = 5.0 #0.5 #tuned for a single spike   
        MNTBCs2LSO: float = -80.0 #tuned for a single spike
        #
        SBCs2MSO: float = 6.0 #12.0 
        MNTBCs2MSO: float = -8.0
        LNTBCs2MSO: float = 0.0 
        #
        MNTBCs2SPN: float = -40.0 

    # 3. --- Neuronal Parameters  -----------------
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # --- Membrane capacitances (pF) ------------------------------
    # ------------------------------------------------------------
    @dataclass
    class MEMB_CAPS:
        SBC: float = 26.0 
        GBC: float = 13.0
        LNTBC: float = 71.5  # = tau_m x g_L = 4.04 ms x 17.7 nS (Roberts et al. 2014, gerbil LNTB slice P18-22, 35 degC) (was 12.0)
        MNTBC: float = 18.9
        LSO: float = 12.0
        MSO: float = 70.0
        SPN: float = 75.0

    # ------------------------------------------------------------
    # --- Leak conductances (nS) ---------------------------------
    # ------------------------------------------------------------
    @dataclass
    class G_LEAK:
        SBC: float = 43.3   # tau = 0.6 ms    or. 20.0   # tau = 1.3 ms
        GBC: float = 86.6   # tau = 0.15 ms
        LNTBC: float = 17.7  # tau = 4.04 ms; 1/Rin_ss = 1/56.5 MOhm (Roberts et al. 2014, gerbil LNTB slice P18-22, 35 degC) (was 3)
        MNTBC: float = 9 # tau = 4 ms 
        LSO: float = 18.75 # tau = 0.64 ms (#24 # tau = 0.5 ms)
        MSO: float = 70 # tau = 1 ms   
        SPN: float = 75 # tau = 1 ms  

    # ------------------------------------------------------------
    # --- Leak reversal potentials (mV) ------------------------------
    # ------------------------------------------------------------
    @dataclass
    class E_L:
        SBC: float = -66.0 
        GBC: float = -61.0
        LNTBC: float = -60.0  # Vrest -60.0 +- 5.2 mV (Roberts et al. 2014, gerbil LNTB slice P18-22, 35 degC); in vivo -54.6 mV (Franken 2016, gerbil)
        MNTBC: float = -70.0
        LSO: float = -63.0
        # MSO -60 (was -51, Couchman et al. 2010 without the liquid junction potential correction:
        # "-50.93 +- 1.16 mV" and "In general, no liquid junction potential correction was made";
        # their K-gluconate pipette has an LJP of ~10-15 mV, so ~-61 to -66 mV corrected).
        # "The average V rest was -60 +- 7 mV (mean +- s.d., range -46 mV-77 mV; n = 71)", LJP
        # corrected (gerbil P12-21, 32 degC; Magnusson et al. 2005, J Physiol 568:497,
        # doi:10.1113/jphysiol.2005.094763). Other LJP-corrected in vitro values: ~-58 mV (gerbil
        # P21-32, 37 degC; Roberts et al. 2013), -61.04 +- 0.62 mV (mouse, n = 80, 36 degC; Fischl
        # et al. 2016), median -65 mV (gerbil P60-90, 35 degC; Myoga et al. 2014). In vivo,
        # -53.0 +- 1.1 mV (Franken et al. 2015), with ongoing synaptic input, which the model
        # adds itself. Same value as the reconstruction's MSO (recon_core MSO_V_INIT).
        MSO: float = -60.0
        SPN: float = -65.0
    
    # ------------------------------------------------------------
    # --- Reset potentials (mV) ------------------------------
    # ------------------------------------------------------------
    @dataclass 
    class V_RESET:
        SBC: float = -68.0   
        GBC: float = -63.0   
        LNTBC: float = -62.0  # = V_TH - 21 mV: AHP trough ~21 mV below threshold (Roberts 2014 Fig. 2G, median)
        MNTBC: float = -72.0
        LSO: float = -65.0
        MSO: float = -62.0  # = E_L - 2 mV as the other populations (was -53.0, with E_L -51)
        SPN: float = -67.0

    # ------------------------------------------------------------
    # --- POPULATION-SPECIFIC THRESHOLDS ---------------------
    # ------------------------------------------------------------
    @dataclass
    class V_TH:
        SBC: float = -45.0     
        GBC: float = -45.0     
        LNTBC: float = -41.0  # = E_L + 19 mV: threshold ~19 mV above baseline (Roberts 2014 Fig. 2C, median) (was -45.0)
        MNTBC: float = -45.0     
        MSO: float = -45.0     
        LSO: float = -45.0 
        SPN: float = -45.0    

    # ------------------------------------------------------------
    # --- POPULATION-SPECIFIC REFRACTORY PERIODS (ms) -------
    # ------------------------------------------------------------
    @dataclass
    class T_REF:
        SBC: float = 0.6       
        GBC: float = 0.6       
        LNTBC: float = 0.6  # assumed; < 1 ms, LNTB follows 1 kHz pulse trains (Roberts 2014 Fig. 3I)
        MNTBC: float = 0.6     
        MSO: float = 0.6        
        LSO: float = 0.6 
        SPN: float = 0.6   

    # --- Synaptic kinetics: shared with the other networks (models/shared_params.py) ---
    EXC_REV = shared.EXC_REV
    INH_REV = shared.INH_REV
    TAUS_EX_RISE = shared.TAUS_EX_RISE
    TAUS_EX_DECAY = shared.TAUS_EX_DECAY
    TAUS_IN_RISE = shared.TAUS_IN_RISE
    TAUS_IN_DECAY = shared.TAUS_IN_DECAY
    # ------------------------------------------------------------   


    # ------------------------------------------------------------
    # --- System / kernel configuration ---------------------------
    # ------------------------------------------------------------
    @dataclass
    class CONFIG:
        STORE_POPS: set = field(default_factory=lambda: set([]))
        NEST_KERNEL_PARAMS: dict = field(
            default_factory=lambda: {
                "resolution": 0.01,
                "rng_seed": 42,
                "total_num_virtual_procs": 14,
                "local_num_threads": 14
            }
        )

    # ------------------------------------------------------------
    # --- Post-init to instantiate nested dataclasses -------------
    # ------------------------------------------------------------
    def __post_init__(self):
        self.CONFIG = self.CONFIG()
        self.SYN_DELAYS = self.SYN_DELAYS()
        self.SYN_WEIGHTS = self.SYN_WEIGHTS()
        self.POP_CONV = self.POP_CONV()
        self.TAUS_EX_RISE = self.TAUS_EX_RISE()
        self.TAUS_EX_DECAY = self.TAUS_EX_DECAY()
        self.TAUS_IN_RISE = self.TAUS_IN_RISE()
        self.TAUS_IN_DECAY = self.TAUS_IN_DECAY()
        self.MEMB_CAPS = self.MEMB_CAPS()
        self.G_LEAK = self.G_LEAK()
        self.POP_NUM = self.POP_NUM()
        self.E_L = self.E_L()
        self.V_RESET = self.V_RESET()
        self.V_TH = self.V_TH()
        self.T_REF = self.T_REF()
        self.EXC_REV = self.EXC_REV()
        # If INH_REV was also missing from your expected output, add it here too:
        self.INH_REV = self.INH_REV()

"""
iaf_cond_alpha default params
{'C_m': 250.0, -> always too big. try with a sensible 10pF
 'Ca': 0.0,
 'E_L': -70.0,
 'E_ex': 0.0,
 'E_in': -85.0,
 'I_e': 0.0,
 'V_m': -70.0,
 'V_reset': -60.0,
 'V_th': -55.0, -> maybe we can try -57... 'might help maintain selectivity for coincident inputs in MSO while still allowing LSO to respond to intensity differences'???
 'archiver_length': 0,
 'available': (0,),
 'beta_Ca': 0.001,
 'capacity': (0,),
 'dg_ex': 0.0,
 'dg_in': 0.0,
 'element_type': 'neuron',
 'elementsize': 688,
 'frozen': False,
 'g_L': 16.6667, -> try 166.67 to compensate for higher C_m
 'g_ex': 0.0,
 'g_in': 0.0,
 'global_id': 0,
 'instantiations': (0,),
 'local': True,
 'model': 'iaf_cond_alpha',
 'model_id': 33,
 'node_uses_wfr': False,
 'post_trace': 0.0,
 'recordables': ('g_ex', 'g_in', 't_ref_remaining', 'V_m'),
 'synaptic_elements': {},
 't_ref': 2.0,
 't_spike': -1.0,
 'tau_Ca': 10000.0,
 'tau_minus': 20.0,
 'tau_minus_triplet': 110.0,
 'tau_syn_ex': 0.2,
 'tau_syn_in': 2.0,
 'thread': -1,
 'thread_local_id': -1,
 'type_id': 'iaf_cond_alpha',
 'vp': -1}
"""
