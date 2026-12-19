#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
               assign.py

Library to assign force field parameters to a molsys mol object, either from the MOFplus FF
database (via molsys.util.napi) or offline from cached refsystem files (mfpx + refpar).

This is the non-interactive core of the assign_FF script. All decisions that the script asks
the user for (which FFs, refsystems, fits, how to fix unassigned terms ...) are arguments here,
so it can be used programmatically:

    from molsys.util.assign import assign_FF
    a = assign_FF(m, ff=["MOF-FF1"], fixup="MOF-FF", topoqeq=True, write="cupwph4")

or step by step (this is what the assign_FF script does):

    a = assigner(m, online_source.connect())
    refs = a.find_refsystems(["MOF-FF1"])  # candidates with fits in these FFs (by priority)
    a.select_refsystems([...])               # optional
    a.select_fits({"CuPW": 0})               # optional, default is the first fit
    a.load_refsystems()                      # graphs of the refsystems
    a.detect_refsystems()                    # subgraph search, drops refsystems not in the system
    a.load_params()                          # params of the selected fits
    a.assign()
    unassigned, idx_ua = a.unassigned()
    a.fixup_MOFFF()                          # or fixup_pot/drop_terms/change_potential
    a.add_topoqeq()
    a.write("cupwph4")

(C) RS RUB 2024-2026 (refactored from the assign_FF script)
"""

import itertools
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ruamel.yaml as ryaml

import molsys
from molsys.util.timer import Timer
from molsys.util.aftypes import aftype, aftuple, afdict
from molsys.util import elems
from molsys.util.ffparameter import varpar

RICS = ["bnd", "ang", "dih", "oop", "cha", "vdw"]
NBODY = {"bnd": 2, "ang": 3, "dih": 4, "oop": 4, "cha": 1, "vdw": 1}

# aromatic fragments that are assigned as if they were phenyl (for fits with arom_frag set)
PHENYL_LIKE = ["naph", "carbazol"]  # TODO load from MOFplus

# hardcoded what is currently in the DB (special atypes for offline mode)
OFFLINE_SPECIAL_ATYPES = {
    "linear": [aftype("c2_c2", "ety"), aftype("c2_c1n1", "cya")],
    "sqp": [aftype("pd4_n4", "pd4")],
}

# load and init the lmpspots module (lazy) in order to have access to the reverse masks and fit info
_lpots = None


def get_lpots():
    global _lpots
    if _lpots is None:
        from pylmps import lammps_pots

        _lpots = lammps_pots.lpots()
        lammps_pots.register_defaults(_lpots)
    return _lpots


# from https://docs.python.org/3/library/itertools.html#itertools.combinations
def subslices(seq):
    "Return all contiguous non-empty subslices of a sequence."
    # subslices('ABCD') -> A AB ABC ABCD B BC BCD C CD D
    slices = itertools.starmap(slice, itertools.combinations(range(len(seq) + 1), 2))
    return map(lambda s: seq[s], slices)


def split_aftype(aft):
    """split an aftype into element and coordination number (e.g. c3_c2h1 -> ("c", 3))"""
    ec = aft.atype
    ec = ec.split("_")[0]
    num = re.search(r"\d+", ec)
    if num:
        num = num.group(0)
        ec = ec.replace(num, "")
        num = int(num)
    else:
        num = -1
    return ec, num


### a helper function to preprocess the raw param data comming from MOFplus
# on this side (MOFplus) params can be wildcarded or truncated or both
# therefore we use the aftypes objects which can be used for comparison. Note, that on the molecule side params are always complete
def curate_params(ric, raw_par, atypes, frags):
    """
    convert the raw params of one ric from MOFplus into an afdict

    Args:
        ric (str): ric type
        raw_par (list): list of param entries as returned by api.get_params
        atypes (dict): atype id -> name (api.get_atypes)
        frags (dict): frag id -> frag entry (api.get_FFfrags_all)

    Returns:
        afdict: aftuple -> list of (pot, parval)
    """
    params = afdict(ric=ric)  # this is a dictionary of aftuple objects (knows its ric to do permutations)
    params.unset_retrieve_mode()
    for pentry in raw_par:
        parval = pentry["params"]
        pot = pentry["pot"]
        pname = [
            aftype(atypes[pentry["atype%1d" % (i + 1)]], frags[pentry["frag%1d" % (i + 1)]]["name"])
            for i in range(NBODY[ric])
        ]  # this is just a list of the aftypes (cold be truncated or wildcarded)
        pname = aftuple(pname, ric=ric)
        if pname not in params:
            params[pname] = [(pot, parval)]
        else:
            params[pname].append((pot, parval))
    return params


def write_refpar(ref, path, lpots=None):
    """
    write the mfpx and refpar file of a refsystem to path (cache for offline assignement)

    this needs not to be identical to a par file written by the ff addon (no hash, no version, no settings),
    since only the necessary things for assignement need to be cached. This also indicates which parts of a
    par file are needed for the assignement
    """
    if lpots is None:
        lpots = get_lpots()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ref.mol.write(str(path / f"{ref.name}.mfpx"))
    par_yaml = {}
    for ric in RICS:
        par_yaml[ric] = {}
        for p in ref.params[ric]:
            for pot, parval in ref.params[ric][p]:
                if pot == "equiv":
                    # this is a hack to remove the equiv stuff which is in the DB ... hope not to need this in the future anymore.
                    continue
                lpts = lpots.rics[ric][pot]
                potname = f"{pot}->{p}|{ref.name}"
                parval_dict = ryaml.CommentedMap()
                for i, v in enumerate(parval):
                    parval_dict[lpts.params[i]] = v
                    parval_dict.yaml_add_eol_comment("# " + lpts.units[i], key=lpts.params[i])
                par_yaml[ric][potname] = {"pot": pot, "par": parval_dict}
    # we need to store if arom_frag is set .. this is important for the assignement later
    par_yaml["MOFplus_settings"] = {
        "generic_atypes": ref.fit["generic_atypes"],
        "arom_frag": ref.fit["arom_frag"],
        "prio": ref.priority,
    }
    yaml = ryaml.YAML()
    yaml.indent(mapping=4, sequence=6, offset=2)
    yaml.default_flow_style = False
    yaml.prefix_colon = " "
    with open(path / f"{ref.name}.refpar", "w") as f:
        yaml.dump(par_yaml, f)
    return


def read_refpar(par_yaml, lpots=None, verbose=False):
    """convert the ric sections of a loaded refpar yaml into a dict ric -> afdict (like curate_params)"""
    if lpots is None:
        lpots = get_lpots()
    ric_pars = {}
    for ric in RICS:
        rpar = afdict(ric=ric)
        rpar.unset_retrieve_mode()
        for p, pentry in par_yaml[ric].items():
            if pentry.get("assign", True) == False:
                # this is a special case where the parameter is not assignable .. we just skip it
                if verbose:
                    print(f" -- Skipping non-assignable parameter {p} in {ric}")
                continue
            # need to split the p string into the atype@frag parts and generate an aftuple
            proot = (p.split("|")[0].split("->")[1])[1:-1]  # remove the parantheses around the string
            pname = aftuple([aftype(*a.split("@")) for a in proot.split(",")], ric=ric)
            pot = pentry["pot"]
            pard = pentry["par"]
            parl = [pard[nm] for nm in lpots.rics[ric][pot].params]
            if pname not in rpar:
                rpar[pname] = []
            rpar[pname].append((pot, parl))
        ric_pars[ric] = rpar
    return ric_pars


class refsys:
    """container for a reference system used during the assignement"""

    def __init__(self, name, priority=0, comment="", info=None):
        self.name = name
        self.priority = priority
        self.comment = comment
        self.info = info if info is not None else {}  # FFrefs entry of the DB (online mode)
        self.fits = []  # available fits for the selected FFs
        self.fit = None  # selected fit (dict with at least generic_atypes and arom_frag)
        self.mol = None  # mol object of the refsystem (with fragment graph)
        self.params = None  # dict ric -> afdict of [(pot, parval), ...]
        self.frag_idx = []  # fragment indices of all subgraph matches in the system
        self.atom_idx = []  # atom indices of all subgraph matches in the system
        self.refpar = None  # loaded refpar yaml (offline mode)
        return

    @property
    def arom_frag(self):
        return bool(self.fit["arom_frag"])

    def __repr__(self):
        return f"refsys({self.name}, prio={self.priority}, nfits={len(self.fits)})"


################################# parameter sources ##############################################


class online_source:
    """get refsystems and params from the MOFplus FF database via the napi"""

    mode = "online"

    def __init__(self, api):
        self.api = api
        self._atypes = None
        self._frags = None
        self._FFs = None
        return

    @classmethod
    def connect(cls, server=None, username=None, pw=None, **api_kwargs):
        """
        open a napi connection to server (alias in ~/.mofplus.ini or url, default see molsys.util.napi.server_settings)
        credentials are taken from ~/.mofplus.ini or MFPUSER/MFPPW if not given (without: guest, public FFs)
        api_kwargs (e.g. verify, loglevel) are passed to molsys.util.napi.api.open
        """
        from molsys.util import napi

        return cls(napi.api.open(server, username=username, pw=pw, **api_kwargs))

    @property
    def atypes(self):
        if self._atypes is None:
            self._atypes = self.api.get_atypes()
        return self._atypes

    @property
    def frags(self):
        if self._frags is None:
            self._frags = self.api.get_FFfrags_all()
        return self._frags

    def get_special_atypes(self):
        return self.api.get_special_atypes()

    def get_FFs(self):
        if self._FFs is None:
            self._FFs = self.api.get_FF()  # we get a dicitionary keyed by the name
        return self._FFs

    def find_refsystems(self, fragnames, ffs):
        """
        find all refsystems where all fragments are present in fragnames and which have a fit in one of the FFs

        Returns:
            list of refsys objects sorted by priority
        """
        allffs = self.get_FFs()
        unknown = [f for f in ffs if f not in allffs]
        if len(unknown) > 0:
            raise ValueError(f"Unknown FFs {unknown} (available: {list(allffs.keys())})")
        ffids = [allffs[f]["id"] for f in ffs]
        ref_dict = self.api.get_refs_from_frags(fragnames) or {}
        all_refs = list(set(r for rl in ref_dict.values() for r in rl))
        if len(all_refs) == 0:
            return []
        frag_dict = self.api.get_frags_from_refs(all_refs) or {}
        fragnames = set(fragnames)
        refs = []
        for name, fs in frag_dict.items():
            if len(set(fs) - fragnames) > 0:
                continue  # not all fragments of the refsystem are present in the system
            info = self.api.get_FFrefs(name=name)[name]
            r = refsys(name, priority=info["priority"], comment=info["comment"], info=info)
            for ffid in ffids:
                # filter also on client side (an old ffdb server version ignored the FFID query)
                r.fits.extend(
                    [f for f in self.api.get_FFfits(refID1=info["id"], FFID=ffid) if f["FFID"] == ffid]
                )
            # if there is no fit for the refsys in the chosen FFs we do not need it
            if len(r.fits) > 0:
                refs.append(r)
        refs.sort(key=lambda x: x.priority, reverse=True)
        return refs

    def load_graph(self, ref):
        ref.mol = self.api.get_mol_from_db(ref.info["graph"])
        if ref.mol is None:
            raise IOError(f"Could not download graph of refsystem {ref.name}")
        return

    def load_params(self, ref):
        ref.params = {}
        for ric in RICS:
            raw = self.api.get_params(ric, str(ref.fit["id"]))  # fitid needs to be a string
            if raw is None:
                raise IOError(f"Could not download {ric} params of refsystem {ref.name}")
            ref.params[ric] = curate_params(ric, raw, self.atypes, self.frags)
        return

    def get_topoqeq_par(self, fitname, atypes):
        tqf = self.api.get_topoqeq_fits()
        return self.api.get_topoqeq_par(tqf[fitname]["id"], atypes)


class offline_source:
    """
    get refsystems and params from cached files (pairs of <refsys>.mfpx and <refsys>.refpar in path,
    as written by write_refpar or the --cache option of assign_FF)

    path can be None (no refsystems at all, e.g. to only set up a fit)
    """

    mode = "offline"

    def __init__(self, path, FFname="LOCAL-FF"):
        self.path = None if path is None else Path(path)
        if self.path is not None and not self.path.exists():
            raise IOError(f"Offline path {self.path} does not exist")
        self.FFname = FFname  # TODO keep FF in cache and load from there
        return

    def get_special_atypes(self):
        return OFFLINE_SPECIAL_ATYPES

    def get_FFs(self):
        return {self.FFname: {"id": None, "name": self.FFname, "private": False, "comment": f"cached refsystems in {self.path}"}}

    def find_refsystems(self, fragnames=None, ffs=None):
        """all refsystems in path with mfpx and refpar file sorted by priority (natoms if not in the file)"""
        refs = []
        if self.path is None:
            return refs
        for f in self.path.glob("*.mfpx"):
            refpar = self.path / f"{f.stem}.refpar"
            if not refpar.exists():
                print(f" -- WARNING: No refpar file found for {f.stem} in {self.path}")
                continue
            with open(refpar, "r") as yamlf:
                par_yaml = ryaml.YAML(typ="safe").load(yamlf)
            r = refsys(f.stem)
            r.mol = molsys.mol.from_file(str(f))  # molsys.mol does not like Path obejcts :-(
            r.refpar = par_yaml
            settings = par_yaml["MOFplus_settings"]
            r.fit = {"generic_atypes": settings["generic_atypes"], "arom_frag": settings["arom_frag"]}
            r.fits = [r.fit]
            # fallback to the number of atoms in the refsystem
            r.priority = settings.get("prio", r.mol.get_natoms())
            refs.append(r)
        refs.sort(key=lambda x: x.priority, reverse=True)
        return refs

    def load_graph(self, ref):
        if ref.mol is None:
            ref.mol = molsys.mol.from_file(str(self.path / f"{ref.name}.mfpx"))
        return

    def load_params(self, ref):
        ref.params = read_refpar(ref.refpar)
        return

    def get_topoqeq_par(self, fitname, atypes):
        raise NotImplementedError("topoqeq params are not available in offline mode")


################################# the assigner ##############################################


class assigner:
    """
    assign FF params to a mol object

    Args:
        mol: mol object (with atypes and fragments)
        source: online_source or offline_source
        smallring (bool): detect small rings (3,4,5) in the ff addon
        phenyl_like (list): aromatic fragments cast to ph for fits with arom_frag set
        verbose (bool): print what is going on
        progress (callable): optional wrapper progress(iterable, total, label) -> iterable (e.g. a progress bar)
    """

    def __init__(self, mol, source, smallring=False, phenyl_like=PHENYL_LIKE, verbose=True, progress=None):
        self.m = mol
        self.source = source
        self.verbose = verbose
        self.progress = progress
        self.lpots = get_lpots()
        self.timer = Timer("ASSIGN_FF")
        self.ffs = []  # names of the FFs used
        self.refs = {}  # name -> refsys (in order of priority)
        self.fit_setup = False
        self.param_substitutions = {}
        self.m.addon("ff", special_atypes=source.get_special_atypes(), smallring=smallring)
        # first we need to get all the aftypes from the mfp file
        self.aftypes = [aftype(aft.atype, aft.fragtype) for aft in self.m.ff.aftypes]
        # in order to assign aromatic fragments as if they were phenyl we need a second set of aftypes with the aromatic fragments replaced by phenyl
        self.aftypes2 = [
            aftype(aft.atype, "ph" if aft.fragtype in phenyl_like else aft.fragtype) for aft in self.aftypes
        ]
        self._make_rnames()
        return

    def log(self, *args):
        if self.verbose:
            print(*args)
        return

    def _make_rnames(self):
        # a list of rnames for each ric (needs to be redone if rics are deleted)
        self.rnames = {}
        self.rnames2 = {}  # alternative name if aromatic frags are cast to ph
        for ric in RICS:
            rics = self.m.ff.ric_type[ric]
            self.rnames[ric] = [aftuple([self.aftypes[i] for i in r], ric=ric) for r in rics]
            self.rnames2[ric] = [aftuple([self.aftypes2[i] for i in r], ric=ric) for r in rics]
        return

    def load_ric_par(self, fname):
        """load existing ric/par files (assign() only touches unassigned terms)"""
        self.m.ff.read(fname)
        self._make_rnames()
        return

    ######## refsystems ##########

    def get_FFs(self):
        return self.source.get_FFs()

    def find_refsystems(self, ffs):
        """
        find candidate refsystems that have fits in one of the FFs (list of names)

        Returns:
            dict: name -> refsys in order of priority
        """
        # in offline mode all cached refsystems are used and the FF is the local one
        self.ffs = [self.source.FFname] if self.source.mode == "offline" else list(ffs)
        with self.timer("get refsystems"):
            refs = self.source.find_refsystems(self.m.fragments.get_fragnames(), self.ffs)
        self.refs = {r.name: r for r in refs}
        return self.refs

    def select_refsystems(self, names):
        """keep only the refsystems in names (order of priority is kept)"""
        unknown = [n for n in names if n not in self.refs]
        if len(unknown) > 0:
            raise ValueError(f"Unknown refsystems {unknown} (available: {list(self.refs.keys())})")
        self.refs = {n: r for n, r in self.refs.items() if n in names}
        return self.refs

    def select_fits(self, choices=None):
        """choices: dict refsys name -> index into refsys.fits (default is the first fit)"""
        if choices is None:
            choices = {}
        for r in self.refs.values():
            r.fit = r.fits[choices.get(r.name, 0)]
        return

    def load_refsystems(self):
        """get the refsystem graphs and make the fragment graphs"""
        with self.timer("get frag graphs"):
            for r in self.refs.values():
                if r.fit is None:
                    r.fit = r.fits[0]
                self.source.load_graph(r)
                r.mol.addon("fragments")
                r.mol.fragments.make_frag_graph()
        return

    def detect_refsystems(self):
        """
        detect the refsystems by subgraph search on the fragment graph of the system
        refsystems not occuring in the system are discarded

        Returns:
            list: names of the refsystems found
        """
        fg = self.m.fragments.frag_graph
        with self.timer("detect refsystems"):
            for name in list(self.refs.keys()):
                r = self.refs[name]
                self.log(" -- Searching for refsys %s" % name)
                if r.arom_frag:
                    self.log(" --    Searching on fragment graph with aromatic fragments replaced by ph")
                    rfidx = self.m.graph.find_subgraph(fg, r.mol.fragments.frag_graph, graph_property=fg.vp.type2)
                else:
                    rfidx = self.m.graph.find_subgraph(fg, r.mol.fragments.frag_graph)
                if len(rfidx) > 0:
                    r.frag_idx = rfidx
                    r.atom_idx = [list(itertools.chain.from_iterable(fg.vp.atom_map[f] for f in rf)) for rf in rfidx]
                    self.log("       Found %d subgraphs" % len(rfidx))
                else:
                    self.log("       seems not to occur -> deleting %s" % name)
                    del self.refs[name]
        return list(self.refs.keys())

    def load_params(self, cache=None):
        """get the params of the selected fits of all refsystems (optional: write them to the cache path)"""
        with self.timer("download and curate all params"):
            for r in self.refs.values():
                self.log(f" -- Get params for refsystem {r.name}")
                self.source.load_params(r)
                if cache is not None:
                    self.log(f" -- Writing params to {cache}/{r.name}.refpar")
                    write_refpar(r, cache, self.lpots)
        return

    ######## assignement ##########

    def assign(self):
        """
        main loop of assignement: for each unassigned ric the first refsystem (by priority) that contains
        all atoms of the ric and has a param for it is used

        things tested and found to work:
        - instead of testing ric against each of the refsystem subsys make a flat set for each refsys (2 orders of mag faster)

        Returns:
            dict: ric -> list of (rname, potname) of aromatic fragment substitutions
        """
        lpots = self.lpots
        with self.timer("identify rics in refsystems and assign params"):
            ref_atomsets = {name: set(itertools.chain.from_iterable(r.atom_idx)) for name, r in self.refs.items()}
            for ric in RICS:
                for r in self.refs.values():
                    r.params[ric].set_retrieve_mode()
                self.log(" -- Assigning %s terms" % ric)
                parind = self.m.ff.parind[ric]
                par = self.m.ff.par[ric]
                param_substitutions = []
                rics = enumerate(self.m.ff.ric_type[ric])
                if self.progress is not None:
                    rics = self.progress(rics, total=len(self.m.ff.ric_type[ric]), label=ric)
                for i, rc in rics:  # rc is the atom index list of the specific ric
                    if parind[i] is not None:
                        continue
                    rname = self.rnames[ric][i]
                    rname2 = self.rnames2[ric][i]
                    sr = set(rc)
                    # loop over all relevant refsystems and check if we have a match
                    for name, r in self.refs.items():
                        par_dict = r.params[ric]
                        rn = rname2 if r.arom_frag else rname
                        if not sr.issubset(ref_atomsets[name]):
                            continue
                        if rn not in par_dict:
                            continue
                        pnames = []  # if there are more than one potential acting on this ric we append
                        for pot, parval in par_dict[rn]:
                            if pot == "equiv":
                                # this is a hack to remove the equiv stuff which is in the DB ... hope not to need this in the future anymore.
                                continue
                            # Note: flags found_full, reversed, replaced_key are valid until next lookup in par_dict
                            if par_dict.found_full:
                                pn = f"{pot}->{rn!s}|{name}"  # with "!s" we force the string representation of the aftuple
                            else:
                                pn = f"{pot}->{par_dict.replaced_key!s}|{name}"  # wildcarded or truncated param: use the replaced key
                            if pn not in par:
                                if not par_dict.found_full and par_dict.reversed and ric in ["ang", "dih"]:
                                    # need to reverse the params with the help of lammps_pots reverse masks
                                    parval = lpots.rics[ric][pot].revert_params(parval)
                                par[pn] = (pot, parval)  # add tuple from pot and values to par dictionary if not there yet
                                if r.arom_frag and rname != rname2:
                                    param_substitutions.append((rname, pn))
                            pnames.append(pn)
                        parind[i] = pnames
                        # we have found a matching parameter for the ref system (no need to check further refsystems)
                        break
                if len(param_substitutions) > 0:
                    self.log(f" -- Substituting {len(param_substitutions)} aromatic fragment params")
                    for rname, pn in param_substitutions:
                        self.log(f"      {rname} -> {pn}")
                self.param_substitutions[ric] = param_substitutions
        return self.param_substitutions

    def unassigned(self):
        """
        Returns:
            (unassigned, idx_ua): dicts ric -> list of unassigned terms (aftuple) and
                                  ric -> list of lists of ric indices where each term occurs
        """
        unassigned = {}
        idx_ua = {}
        for ric in RICS:
            parind = self.m.ff.parind[ric]
            ua_terms = []
            ua_idx = []
            for i in range(len(self.m.ff.ric_type[ric])):
                if parind[i] is None:
                    rname = self.rnames[ric][i]
                    if rname not in ua_terms:
                        ua_terms.append(rname)
                        ua_idx.append([i])
                    else:
                        ua_idx[ua_terms.index(rname)].append(i)
            unassigned[ric] = ua_terms
            idx_ua[ric] = ua_idx
        return unassigned, idx_ua

    def is_assigned(self):
        return all(len(t) == 0 for t in self.unassigned()[0].values())

    ######## fixup of unassigned terms and changes (fit setup) ##########

    def setup_fit(self, refsysname=None):
        """set the refsysname for new terms and set up the fit stuff (attach variables and compute rics)"""
        if self.fit_setup:
            return
        self.m.ff.refsysname = refsysname if refsysname is not None else self.m.name
        self.m.ff.ric.compute_rics()
        self.m.ff.par.attach_variables()
        self.fit_setup = True
        return

    def drop_terms(self, ric, idx):
        """delete the rics with indices idx (ric itself and parind)"""
        for i in sorted(set(idx), reverse=True):
            del self.m.ff.parind[ric][i]
            del self.m.ff.ric_type[ric][i]
        self._make_rnames()
        return

    def generate_params(self, ric, ilist, pot, term, pvn_count=None):
        """
        Generate a list of default parameters for a given potential type from lammps_pots defaults
        and add variables for the fittable ones.

        Args:
            ric (str): The type of interaction (e.g., "bnd", "ang", "dih", "oop", "cha", "vdw").
            ilist (list): List of ric indices for which to generate parameters.
            pot (str): The potential type (e.g., "mm3", "morse", "fourier", etc.).
            term (str): The term name in the format "pot->(atom1, atom2, ...)|refsys".
            pvn_count (int, optional): A counter to create unique variable names for parameters.
        """
        m = self.m
        lpt = self.lpots.rics[ric][pot]
        if pvn_count is None:
            # find the first number that is unused for all params of this term (keeps the variable names of a term together)
            nparams = len(lpt.fit_type)
            n = 0
            while any(f"${ric[0]}{n}_{j}" in m.ff.par.variables for j in range(nparams)):
                n += 1
        params = []
        for j, ft in enumerate(lpt.fit_type):
            if ft == "geom":
                # geom type means get values from actual structure NOTE all values should be similar within a tolerance
                vals = np.array([float(m.ff.ric_type[ric][r].value) for r in ilist])
                val = float(vals.mean())
                delta_val = vals.std()
                if delta_val > 0.1:
                    print(
                        f" -- WARNING: For {ric} term {term} a deviation of {delta_val:.3f} for the individual geoms in the refstructure was found."
                    )
                    print(f" -- Values: {vals}")
                    print(f" -- Mean:   {vals.mean()} +- {vals.std()}")
                frng = [val * (1.0 - lpt.fit_range[j] / 100.0), val * (1.0 + lpt.fit_range[j] / 100.0)]
            elif ft == "val":
                val = 0.0
                frng = lpt.fit_range[j]
            elif ft == "expl":
                val = lpt.fit_range[j]
                frng = None
            else:
                raise ValueError(f"Unknown fit type {ft} in potential {pot} for {ric}")
            params.append(val)
            # only fit for geom or val type params
            if ft not in ("geom", "val"):
                continue
            if pvn_count is not None:
                pvn_name = f"${ric[0]}{pvn_count}_{j}"
                if pvn_name in m.ff.par.variables:
                    # if the variabel is used already just append to pos!!
                    print(f" -- WARNING: Variable {pvn_name} already exists in par.variables, using existing one")
                    continue
            else:
                pvn_name = f"${ric[0]}{n}_{j}"
            m.ff.par.variables[pvn_name] = varpar(m.ff.par, name=pvn_name, val=val, range=frng)
            m.ff.par.variables[pvn_name].pos = [(ric, term, j)]
            self.log(f" -- Adding variable {pvn_name} for {ric} term with value {val} and range {frng}")
        return params

    def del_params(self, ric, pot, term):
        """delete params from par dict and all variables that are associated with this term."""
        m = self.m
        if term in m.ff.par[ric]:
            del m.ff.par[ric][term]
            # now search for all variables that are associated with this term (for each potential param)
            for i in range(len(self.lpots.rics[ric][pot].params)):
                found, j = m.ff.par.variables.finditem(ric, term, i)
                if found:
                    del m.ff.par.variables[found].pos[j]
                    if len(m.ff.par.variables[found].pos) == 0:
                        # if there are no positions left, we can delete the variable
                        del m.ff.par.variables[found]
                        self.log(f" -- Deleted variable {found} for {ric} term {term}")
        return

    @staticmethod
    def mofff_pot(ric, ats):
        """MOF-FF rules for the potential of a term (ats is a list of (element, coordination))"""
        met = [(e[0] in elems.metals) for e in ats]
        if ric == "bnd":
            return "morse" if (met[0] or met[1]) else "mm3"
        elif ric == "ang":
            return "fourier" if (met[1] and ats[1][1] > 4) else "mm3"
        return {"dih": "cos3", "oop": "harm", "cha": "gaussian", "vdw": "buck6d"}[ric]

    def _fixup_term(self, ric, ua, ilist, pot, pvn_count):
        """add a new term for the unassigned term ua (occuring at ric indices ilist) with initial params"""
        par = self.m.ff.par[ric]  # dict of params (key is the potname, value is a tuple of (pot, parval))
        parind = self.m.ff.parind[ric]  # list of lists of potnames for each ric
        ats = [split_aftype(a) for a in ua]
        potname = f"{pot}->{ua!s}|{self.m.ff.refsysname}"  # with "!s" we force the string representation of the aftuple
        assert potname not in par, f" -- ERROR: Potential {potname} already in par dictionary for {ric}!"
        # put it into the parind at all locations of the unassigned term
        for j in ilist:
            parind[j] = [potname]  # no crossterms at this point
        if ric == "cha":
            # get sigma from elems tables
            sig = elems.sigmas[ats[0][0]] if ats[0][0] in elems.sigmas else 0.01
            if sig == 0.01:
                print(f" -- WARNING: No sigma found for {ats[0][0]} in elems table, using 0.01")
            params = [0.0, sig]
        elif ric == "vdw":
            # get vdw params from elems tables
            epluscoord = "%s%d" % tuple(ats[0])
            if epluscoord in elems.vdw_prm:
                params = elems.vdw_prm[epluscoord]
            elif ats[0][0] in elems.vdw_prm:
                params = elems.vdw_prm[ats[0][0]]
            else:
                print(f" -- WARNING: No vdw parameters found for {ats[0][0]} in elems table, using default values (zero vdW)!  ")
                params = [1.0, 0.0]
        else:
            params = self.generate_params(ric, ilist, pot, potname, pvn_count)
        par[potname] = (pot, params)
        self.log(f" -- Adding {ric} term {ua} with potential {potname} and parameters {params}")
        return

    def fitting_pots(self, ric):
        """names of the potentials for ric that can be used for fixup (have fit info in lammps_pots)"""
        lpts = self.lpots.rics[ric]
        return [p for p in lpts if lpts[p].fit_type is not None]

    def fixup_pot(self, ric, pot, refsysname=None):
        """fixup all unassigned terms of ric with potential pot (made fittable)"""
        self.setup_fit(refsysname)
        unassigned, idx_ua = self.unassigned()
        self.log(f" -- Fixing up unassigned {ric} terms")
        for i, ua in enumerate(unassigned[ric]):
            self._fixup_term(ric, ua, idx_ua[ric][i], pot, i)
        print(" -- WARNING: This is just an initial guess using MOF-FF rules! Please check the parameters and adjust them if necessary!")
        return

    def fixup_MOFFF(self, refsysname=None):
        """fixup all unassigned terms with potentials following MOF-FF rules (made fittable)"""
        self.setup_fit(refsysname)
        unassigned, idx_ua = self.unassigned()
        for ric in RICS:
            if len(unassigned[ric]) == 0:
                continue
            self.log(f" -- Fixing up unassigned {ric} terms")
            for i, ua in enumerate(unassigned[ric]):
                pot = self.mofff_pot(ric, [split_aftype(a) for a in ua])
                self._fixup_term(ric, ua, idx_ua[ric][i], pot, i)
        print(" -- WARNING: This is just an initial guess using MOF-FF rules! Please check the parameters and adjust them if necessary!")
        return

    def changeable_terms(self, ric):
        """
        all non-cross terms of ric with info on where they occur and which cross terms they have

        Returns:
            dict: aftypes string -> SimpleNamespace(fullname, refsys, prim_pot, has_cross, cross, idx)
        """
        lpts = self.lpots.rics[ric]
        term_list = {}
        for t in self.m.ff.par[ric].keys():
            prim_pot, remain = t.split("->")
            aftypes, refsys = remain.split("|")
            if lpts[prim_pot].is_cross:
                continue
            entry = SimpleNamespace(fullname=t, refsys=refsys, prim_pot=prim_pot, has_cross=False, cross=[], idx=[])
            term_list[aftypes] = entry
            # find were it occurs and if it has a cross term (all occurences should have the cross term)
            for i, pi in enumerate(self.m.ff.parind[ric]):
                if pi is None or t not in pi:
                    continue
                entry.idx.append(i)
                if len(pi) > 1:
                    assert pi[0] == t, f" -- ERROR: Non-cross term {t} should be the first in parind {pi} for {ric}"
                    entry.has_cross = True
                    for p in pi[1:]:
                        cross = p.split("->")[0]
                        assert cross in lpts[prim_pot].is_cross_parent, (
                            f" -- ERROR: Cross term {cross} not in cross terms of {prim_pot} for {ric}"
                        )
                        if cross not in entry.cross:
                            entry.cross.append(cross)
        return term_list

    def potential_choices(self, ric):
        """
        allowed new potentials for change_potential: all non-cross pots of ric

        Returns:
            list of (pot, cross_terms) with all contiguous combinations of allowed cross terms
        """
        lpts = self.lpots.rics[ric]
        choices = []
        for p in lpts:
            if lpts[p].is_cross == False:
                choices.append((p, []))
                if lpts[p].is_cross_parent != False:
                    for cp in subslices(lpts[p].is_cross_parent):
                        choices.append((p, list(cp)))
        return choices

    def change_potential(self, ric, term, new_pot, cross_terms=(), keep_params=True, refsysname=None):
        """
        change the potential of a term (key of changeable_terms) and make it fittable

        Args:
            ric (str): ric type
            term (str): aftypes string of the term (key of changeable_terms)
            new_pot (str): new potential
            cross_terms (list): cross terms to be added
            keep_params (bool): keep the old params if new_pot is the same as the old potential
        """
        self.setup_fit(refsysname)
        par = self.m.ff.par[ric]
        t = self.changeable_terms(ric)[term]
        refsysname = self.m.ff.refsysname
        new_term = f"{new_pot}->{term}|{refsysname}"
        # TODO maybe variables should match the parents ??? how to do this??
        keep = keep_params and new_pot == t.prim_pot
        if keep:
            params = par[t.fullname][1]
        # delete the old term and its cross terms first (new_term can have the same name as the old one)
        self.del_params(ric, t.prim_pot, t.fullname)
        for ct in t.cross:
            self.del_params(ric, ct, f"{ct}->{term}|{t.refsys}")
        if not keep:
            params = self.generate_params(ric, t.idx, new_pot, new_term)
        par[new_term] = (new_pot, params)
        new_cross_terms = [f"{ct}->{term}|{refsysname}" for ct in cross_terms]
        for ct, ctname in zip(cross_terms, new_cross_terms):
            par[ctname] = (ct, self.generate_params(ric, t.idx, ct, ctname))
        # now we need to set the parind for all rics with this term
        for i in t.idx:
            self.m.ff.parind[ric][i] = [new_term] + new_cross_terms
        return new_term

    ######## topoqeq and output ##########

    def add_topoqeq(self, fitname="split2to1"):
        # TODO currently a fixed topoqeq fit split2to1 is used: in the future we need to make sure that
        #      all refsys are fitted with the same topoqeq fit and choose a proper one
        at = list(set(self.m.atypes))
        self.m.ff.topoqeq_par = {"fit": fitname, "par": self.source.get_topoqeq_par(fitname, at)}
        return

    def write(self, fname):
        self.m.ff.par.FF = self.ffs
        self.m.ff.write(fname)
        return


def assign_FF(
    mol,
    ff=("MOF-FF1",),
    source=None,
    refs=None,
    fits=None,
    cache=None,
    fixup=None,
    refsysname=None,
    topoqeq=False,
    write=None,
    smallring=False,
    verbose=False,
):
    """
    non-interactive assignement of a mol object

    Args:
        mol: mol object
        ff (list): FF names to be considered
        source: online_source or offline_source (default: online_source.connect())
        refs (list): restrict to these refsystems (default: all)
        fits (dict): refsys name -> index of the fit to use (default: first fit)
        cache (str): path to write the refsystems to (for later offline use)
        fixup (str): None (leave unassigned terms, a warning is printed), "MOF-FF" (fixup with MOF-FF rules)
                     or "drop" (delete unassigned rics)
        refsysname (str): refsysname for fixed up terms (default: mol.name)
        topoqeq (bool): add topoqeq params
        write (str): if given write ric/par to this file name
        smallring (bool): detect small rings

    Returns:
        assigner: the assigner object (mol is in assigner.m)
    """
    if source is None:
        source = online_source.connect()
    a = assigner(mol, source, smallring=smallring, verbose=verbose)
    a.find_refsystems(ff)  # ff is ignored for an offline source
    if refs is not None:
        a.select_refsystems(refs)
    a.select_fits(fits)
    a.load_refsystems()
    a.detect_refsystems()
    a.load_params(cache=cache)
    a.assign()
    unassigned, idx_ua = a.unassigned()
    n_ua = sum(len(t) for t in unassigned.values())
    if n_ua > 0:
        if fixup == "MOF-FF":
            a.fixup_MOFFF(refsysname)
        elif fixup == "drop":
            for ric in RICS:
                a.drop_terms(ric, itertools.chain.from_iterable(idx_ua[ric]))
        elif fixup is None:
            print(f" -- WARNING: {n_ua} unassigned terms: {({r: [str(t) for t in u] for r, u in unassigned.items() if u})}")
        else:
            raise ValueError(f"Unknown fixup mode {fixup}")
    if topoqeq:
        a.add_topoqeq()
    if write is not None:
        a.write(write)
    return a
